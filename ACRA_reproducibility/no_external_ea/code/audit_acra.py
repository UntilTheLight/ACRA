"""Verify no-EA ACRA public runs and export participant-level results."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import t
from sklearn.metrics import f1_score
import torch


SEEDS = (71, 172, 273)
MODELS = {"archived_lag": "Our (retained temporal-weighted N3)",
          "weighted_ridge": "Ordinary weighted-fit prior ridge (control)"}
BUNDLE_NAMES = {"archived_lag": "ACRA", "weighted_ridge": "ACRA-CF"}
GRID = {k: [(strength, mix) for strength in ((None, .01, .1, 1., 10.) if k else (None,))
            for mix in (0., .5, 1.)] for k in range(4)}


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_text())


def table(file, rows):
    with file.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics(truth, pred, classes, seconds):
    accuracy = float(np.mean(truth == pred))
    # IEEE stimulus-only ITR with zero at or below chance.
    bits = 0.0
    if accuracy > 1 / classes:
        bits = math.log2(classes)
        if accuracy < 1:
            bits += accuracy * math.log2(accuracy) + (1 - accuracy) * math.log2((1 - accuracy) / (classes - 1))
    return np.array((100 * accuracy, 100 * f1_score(truth, pred, labels=np.arange(classes), average="macro", zero_division=0), 60 / seconds * bits))


def main(root):
    public = root / "acra_public"
    parity = root / "acra_ea_parity"
    plan = root / "code/frozen_acra.json"
    archived = Path("/home/cn/chenneng/cvep_n3_weighted_source_training_20261105")
    participant, summary, settings, folds = [], [], [], []
    parity_checks = {}
    for dataset, size, classes, seconds in (("thielen", 30, 20, 4.2), ("cv100", 12, 4, 2.2)):
        assert len(list((public / dataset).glob("t*.json"))) == 0
        p = read(parity / f"results/{dataset}/t01.json")
        assert p["exact_ea_parity"]["all_choices_and_predictions_equal"]
        parity_checks[dataset] = p["exact_ea_parity"]
        results = list((public / f"results/{dataset}").glob("t*.json"))
        assert len(results) == size, (dataset, len(results), size)
        grouped = {(model, k): [] for model in MODELS for k in range(4)}
        for target in range(1, size + 1):
            stem = f"t{target:02d}"
            rp, cp, sp = [public / f"{subdir}/{dataset}/{stem}.{suffix}"
                          for subdir, suffix in (("results", "json"), ("checkpoints", "pt"), ("scores", "npz"))]
            old = archived / f"results/{dataset}/{stem}.json"
            f, old_result = read(rp), read(old)
            expected_sources = [s for s in range(1, size + 1) if s != target]
            assert (f["status"], f["dataset"], f["target"], f["alignment"], tuple(f["seeds"])) == ("complete", dataset, target, "none", SEEDS)
            assert f["train_steps"] == 160 and f["query_batch_isolation"] and f["query_fit"] is False
            assert f["source_ids"] == expected_sources and len(f["inner_roles"]) == 5
            assert f["archived_ea_receipt_sha256"] == digest(old) and f["source_plan_sha256"] == digest(plan)
            assert f["inner_roles"] == old_result["inner_roles"]
            for split in f["inner_roles"]:
                assert sorted(split["train"] + split["held"]) == expected_sources and not (set(split["train"]) & set(split["held"]))
            assert sorted(s for split in f["inner_roles"] for s in split["held"]) == expected_sources
            assert (f["data_sha256"], f["codes_sha256"]) == (old_result["data_sha256"], old_result["codes_sha256"])
            assert (f["checkpoint_sha256"], f["scores_sha256"]) == (digest(cp), digest(sp))
            checkpoint = torch.load(cp, weights_only=False, map_location="cpu")
            records = {(x["method"], x["k"], x["seed"]): x for x in f["rows"]}
            archived_rows = {(x["method"], x["k"], x["seed"]): x for x in old_result["rows"] if x["arm"] == "selected"}
            assert len(f["rows"]) == len(records) == 24
            with np.load(sp) as scores:
                assert len(scores.files) == 24
                for model in MODELS:
                    bundle = checkpoint["bundles"][BUNDLE_NAMES[model]]
                    assert bundle["source_ids"] == expected_sources and bundle["alignment"] == "none"
                    np.testing.assert_array_equal(bundle["source_ea"], np.eye(8))
                    if model == "weighted_ridge":
                        assert all(state["logp"].count_nonzero() == state["logw"].count_nonzero() == 0 for state in bundle["states"].values())
                    for k in range(4):
                        ch = bundle["choices"][str(k)]
                        assert ch == f["choices"][f"{model}_k{k}"]
                        grid = checkpoint["grids"][model, k]
                        assert grid.shape == (size-1, 3, len(GRID[k])) and np.issubdtype(grid.dtype, np.integer)
                        assert ((0 <= grid) & (grid <= 20)).all()
                        aggregate = grid.sum((0, 1))
                        winner = int(aggregate.argmax())
                        assert ch["index"] == winner and ch["correct"] == aggregate[winner]
                        assert (ch["strength"], ch["mix"]) == GRID[k][winner]
                        settings.append(dict(dataset=dataset, subject=target, model=MODELS[model], alignment="none", k=k, **ch))
                        seed_metrics = []
                        for seed in SEEDS:
                            row, exact = records[model, k, seed], archived_rows[model, k, seed]
                            z = scores[row["key"]]
                            assert z.shape == (20, classes) and np.isfinite(z).all()
                            for field in ("support_ids", "query_ids", "y_true"):
                                assert row[field] == exact[field], (dataset, target, model, k, field)
                            assert len(row["support_ids"]) == classes * k and not set(row["support_ids"]) & set(row["query_ids"])
                            truth, pred = np.asarray(row["y_true"]), z.argmax(-1)
                            np.testing.assert_array_equal(pred, row["y_pred"])
                            seed_metrics.append(metrics(truth, pred, classes, seconds))
                        means = np.mean(seed_metrics, axis=0)
                        grouped[model, k].append(means)
                        participant.append(dict(dataset=dataset, subject=target, model=MODELS[model], alignment="none", k=k,
                                                accuracy=means[0], macro_f1=means[1], itr=means[2], support_trials=classes*k, support_seconds=classes*k*seconds))
            folds.append(dict(dataset=dataset, subject=target, checkpoint_sha256=f["checkpoint_sha256"],
                              scores_sha256=f["scores_sha256"], receipt_sha256=digest(rp), seconds=f["seconds"]))
        for (model, k), values in grouped.items():
            m, s = np.mean(values, axis=0), np.std(values, axis=0, ddof=1)
            half = t.ppf(.975, size - 1) * s / math.sqrt(size)
            row = dict(dataset=dataset, model=MODELS[model], alignment="none", k=k, subjects=size,
                       origin="acra_public_no_external_ea_20261214", seeds=3, support_trials=classes*k, support_seconds=classes*k*seconds)
            for i, metric in enumerate(("accuracy", "macro_f1", "itr")):
                row.update({f"{metric}_mean": m[i], f"{metric}_sd": s[i],
                            f"{metric}_ci_low": m[i] - half[i], f"{metric}_ci_high": m[i] + half[i]})
            summary.append(row)
            print(dataset, BUNDLE_NAMES[model], k, f"{m[0]:.2f}±{s[0]:.2f}", flush=True)
    out = public / "analysis"
    out.mkdir(exist_ok=True)
    for name, rows in (("summary", summary), ("participant_metrics", participant), ("source_settings", settings), ("fold_receipts", folds)):
        table(out / f"{name}.csv", rows)
    (out / "verification.json").write_text(json.dumps(dict(status="passed", complete_folds=42, models=2,
        participant_metric_groups=len(participant), predictions=len(participant)*3*20, ea_cpu_parity=parity_checks,
        plan_sha256=digest(plan), hash_bound_outputs=True, outer_query_ids_match_ea=True, query_fit=False,
        no_external_ea_in_source_and_target=True, runtime_device="cpu"), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    main(parser.parse_args().run_root)
