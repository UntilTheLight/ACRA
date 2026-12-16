"""Cross-check archived public no-EA predictions and local summaries."""
import csv
from hashlib import file_digest
import json
import math
from pathlib import Path
import statistics

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "no_external_ea"
DATASETS = {"thielen": (30, 20, 4.2), "cv100": (12, 4, 2.2)}
ACRA = {"archived_lag": "Our (retained temporal-weighted N3)",
        "weighted_ridge": "Ordinary weighted-fit prior ridge (control)"}
BEAM = "Public third-party TransferLCMV"
MIAO = "Miao TTCA (SOS numeric wrapper)"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path, keys):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    index = {tuple(row[key] for key in keys): row for row in rows}
    assert len(index) == len(rows), path
    return index


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def metrics(row, score, classes, seconds):
    truth = np.asarray(row["y_true"])
    pred = np.asarray(row["y_pred"])
    assert score.shape == (20, classes) and np.isfinite(score).all()
    assert len(truth) == len(pred) == 20 and ((truth >= 0) & (truth < classes)).all()
    np.testing.assert_array_equal(score.argmax(-1), pred)
    confusion = np.zeros((classes, classes), dtype=int)
    np.add.at(confusion, (truth, pred), 1)
    total = confusion.sum(0) + confusion.sum(1)
    f1 = np.divide(2 * confusion.diagonal(), total, where=total != 0,
                   out=np.zeros(classes)).mean()
    q = float(np.mean(truth == pred))
    bits = 0.
    if q > 1 / classes:
        bits = math.log2(classes)
        if q < 1:
            bits += q * math.log2(q) + (1 - q) * math.log2((1 - q) / (classes - 1))
    return [100 * q, 100 * f1, 60 / seconds * bits]


def check_roles(document, dataset, target, size, old):
    assert (document["status"], document["dataset"], document["target"]) == ("complete", dataset, target)
    assert (document["data_sha256"], document["codes_sha256"]) == (old["data_sha256"], old["codes_sha256"])
    sources = list(range(1, size + 1))
    sources.remove(target)
    if "source_ids" in document:
        assert document["source_ids"] == sources
    else:
        assert document["role"]["train"] == sources and document["role"]["held"] == [target]


def compare_public():
    participants = read_csv(ROOT / "current/data/participants.csv",
                            ("dataset", "model", "alignment", "k", "subject"))
    root_acra = HERE / "acra_public"
    selected = read_csv(root_acra / "analysis/source_settings.csv", ("dataset", "subject", "model", "alignment", "k"))
    manifests = read_csv(root_acra / "analysis/fold_receipts.csv", ("dataset", "subject"))
    archive = HERE / "server_reference/cvep_n3_weighted_source_training_20261105"
    miao = HERE / "server_reference/cvep_n3_miao_sos_20261105"
    plan = HERE / "code/frozen_acra.json"
    assert digest(HERE / "code/run_acra.py") == read(plan)["files"]["run_acra.py"]
    assert len(manifests) == 42 and len(selected) == 336
    arm_summary = dict()
    for dataset, (size, classes, seconds) in DATASETS.items():
        seen = 0
        for target in range(1, size + 1):
            relative = Path(dataset) / f"t{target:02d}"
            old_path = archive / "results" / relative.with_suffix(".json")
            old = read(old_path)
            source_rows = {(row["method"], row["k"], row["seed"]): row
                           for row in old["rows"] if row["arm"] == "selected"}
            a = read(root_acra / "results" / relative.with_suffix(".json"))
            fold = manifests[(dataset, str(target))]
            assert fold["receipt_sha256"] == digest(root_acra / "results" / relative.with_suffix(".json"))
            assert fold["checkpoint_sha256"] == a["checkpoint_sha256"] == digest(root_acra / "checkpoints" / relative.with_suffix(".pt"))
            assert fold["scores_sha256"] == a["scores_sha256"]
            assert a["archived_ea_receipt_sha256"] == digest(old_path)
            assert a["source_plan_sha256"] == digest(plan)
            assert a["inner_roles"] == old["inner_roles"] and len(a["inner_roles"]) == 5
            sources = set(a["source_ids"])
            assert sorted(s for role in a["inner_roles"] for s in role["held"]) == sorted(sources)
            assert all(set(role["train"]) == sources.difference(role["held"]) for role in a["inner_roles"])
            assert a["alignment"] == "none" and a["query_fit"] is False and a["query_batch_isolation"]
            assert a["seeds"] == [71, 172, 273] and a["train_steps"] == 160
            for location, document, kind in ((root_acra, a, "acra"),
                    (HERE / "transfer", read(HERE / "transfer/results" / relative.with_suffix(".json")), "beam"),
                    (miao, read(miao / "results" / relative.with_suffix(".json")), "miao")):
                check_roles(document, dataset, target, size, old)
                if kind == "beam":
                    assert document["alignment"] == "none" and document["no_query_fit"] and document["tau"] == 4
                grouped = {}
                score_path = location / "scores" / relative.with_suffix(".npz")
                if kind == "beam":
                    score_path = location / "results" / relative.with_suffix(".npz")
                assert digest(score_path) == document["scores_sha256"], score_path
                with np.load(score_path, allow_pickle=False) as scores:
                    for row in document["rows"]:
                        k = row["k"]
                        if kind == "miao" and (row["method"], row["alignment"]) != ("TTCA", "none"):
                            continue
                        model = ACRA[row["method"]] if kind == "acra" else BEAM if kind == "beam" else MIAO
                        seed = row["seed"] if kind == "acra" else 71
                        archived = source_rows[(row["method"] if kind == "acra" else "archived_lag", k, seed)]
                        for key in ("support_ids", "query_ids", "y_true"):
                            assert row[key] == archived[key], (kind, dataset, target, k, key)
                        assert len(set(row["support_ids"])) == k * classes
                        assert not set(row["support_ids"]) & set(row["query_ids"])
                        if kind == "acra":
                            setting = selected[(dataset, str(target), model, "none", str(k))]
                            expected = document["choices"][f"{row['method']}_k{k}"]
                            strength = float(setting["strength"]) if setting["strength"] else None
                            assert (int(setting["index"]), strength, float(setting["mix"]), int(setting["correct"])) == (
                                expected["index"], expected["strength"], expected["mix"], expected["correct"])
                            assert all(row[key] == expected[key] for key in ("index", "strength", "mix", "correct"))
                        by_seed = grouped.setdefault((model, k), {})
                        assert seed not in by_seed
                        by_seed[seed] = metrics(row, scores[row["key"]], classes, seconds)
                assert len(grouped) == (8 if kind == "acra" else 4)
                for (model, k), values in grouped.items():
                    assert set(values) == ({71, 172, 273} if kind == "acra" else {71})
                    current = participants[(dataset, model, "none", str(k), str(target))]
                    np.testing.assert_allclose(np.mean(list(values.values()), axis=0),
                                               [float(current[x]) for x in ("accuracy", "macro_f1", "itr")],
                                               atol=1e-10, rtol=1e-12, err_msg=str((kind, dataset, target, k)))
                    seen += 1
        assert seen == 16 * size
        arm_summary[dataset] = {"outer_folds": size, "participant_metric_groups": seen}
    return arm_summary


def compare_local():
    data = ROOT / "current/data"
    current = read_csv(data / "external_sessions_individual.csv", ("model", "alignment", "k", "session"))
    summaries = read_csv(data / "external_sessions_summary.csv", ("model", "alignment", "k"))
    receipts = {"ACRA": "acra", "Weighted_prior_ridge": "acra",
                "Public_TransferLCMV": "beam", "Miao_TTCA": "miao"}
    count = 0
    for model, name in receipts.items():
        archive = read(HERE / f"code/local_{name}_summary.json")
        for k in range(4):
            rows = [r for r in archive["per_session"] if r.get("model", model) == model and r["k"] == k]
            assert {r["session"] for r in rows} == {f"s{i}" for i in range(1, 11)} and len(rows) == 10
            for r in rows:
                saved = current[(model, "none", str(k), r["session"])]
                assert r["query_trials"] == int(saved["query_trials"]) == 60
                assert int(saved["blocks"]) == 15 and int(saved["support_trials_per_query_block"]) == 4 * k
                for metric in ("accuracy", "macro_f1"):
                    assert math.isclose(r[metric], float(saved[metric]), rel_tol=0, abs_tol=1e-10)
                count += 1
            summary = summaries[(model, "none", str(k))]
            for metric, sd in (("accuracy", "session_sd"), ("macro_f1", "macro_f1_session_sd")):
                distribution = [r[metric] for r in rows]
                assert math.isclose(statistics.mean(distribution), float(summary[metric]), rel_tol=0, abs_tol=1e-10)
                assert math.isclose(statistics.stdev(distribution), float(summary[sd]), rel_tol=0, abs_tol=1e-10)
    return count


if __name__ == "__main__":
    print(json.dumps({"status": "passed", "public": compare_public(),
                      "local_session_metric_groups": compare_local(),
                      "retrained": False, "local_raw_replay": False}, indent=2))
