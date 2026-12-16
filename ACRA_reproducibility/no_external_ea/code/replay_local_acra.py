"""Replay ACRA and ACRA-CF without external EA for the ten-session study."""

import os

for variable in ("ACRA_BEAM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import importlib.util
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
import torch

from replay_local_beam import FOLDS, ROOT, digest, load_json, load_local_roles, save


MODELS = {"ACRA": ("ACRA", "archived_lag"), "ACRA-CF": ("Weighted_prior_ridge", "weighted_ridge")}
SEEDS = (71, 172, 273)
RUN = Path("/data/cn/acra_no_external_ea_20261214")
PUBLIC = RUN / "acra_public"
DEPLOYMENT = ROOT / "cvep_tnsre_completion_20261111"


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_public(fold, data, decoder, lock):
    stem = f"t{fold:02d}"
    receipt = load_json(PUBLIC / f"results/cv100/{stem}.json")
    state_path = PUBLIC / f"checkpoints/cv100/{stem}.pt"
    score_path = PUBLIC / f"scores/cv100/{stem}.npz"
    assert receipt["status"] == "complete" and receipt["alignment"] == "none"
    assert tuple(receipt["seeds"]) == SEEDS and receipt["target"] == fold
    assert receipt["query_fit"] is False and receipt["query_batch_isolation"]
    assert receipt["source_plan_sha256"] == lock
    assert (receipt["data_sha256"], receipt["codes_sha256"]) == (data.manifest_sha, data.codes_sha)
    assert (digest(state_path), digest(score_path)) == (receipt["checkpoint_sha256"], receipt["scores_sha256"])
    bundle = torch.load(state_path, weights_only=False, map_location="cpu")["bundles"]
    assert set(bundle) == set(MODELS)
    ids = [subject for subject in FOLDS if subject != fold]
    assert receipt["source_ids"] == ids
    pack = data.raw[fold]
    records = {r["key"]: r for r in receipt["rows"]}
    error = 0.
    with np.load(score_path, allow_pickle=False) as expected:
        for model_name, (_, internal_name) in MODELS.items():
            state = bundle[model_name]
            assert state["source_ids"] == ids and state["alignment"] == "none"
            np.testing.assert_array_equal(state["source_ea"], np.eye(8))
            for k in range(4):
                assert state["choices"][str(k)] == receipt["choices"][f"{internal_name}_k{k}"]
                support, query = data.indices(pack, k)
                for seed in SEEDS:
                    key = f"{seed}_{internal_name}_selected_k{k}"
                    saved = records[key]
                    np.testing.assert_array_equal(saved["support_ids"], pack["trial_ids"][support])
                    np.testing.assert_array_equal(saved["query_ids"], pack["trial_ids"][query])
                    fitted = decoder.Decoder(state, seed, k).fit(
                        pack["X"][support] if k else None, pack["y"][support] if k else None,
                    )
                    scores = checked_scores(fitted, pack["X"][query])
                    np.testing.assert_allclose(scores, expected[key], atol=3e-4, rtol=3e-4)
                    np.testing.assert_array_equal(scores.argmax(1), saved["y_pred"])
                    error = max(error, float(np.max(np.abs(scores - expected[key]))))
    return bundle, dict(checkpoint=str(state_path), checkpoint_sha256=receipt["checkpoint_sha256"],
                        source_ids=ids, public_max_score_error=error)


def checked_scores(model, query):
    scores = model.score(query)
    assert scores.shape == (len(query), 4) and np.isfinite(scores).all()
    np.testing.assert_allclose(model.score(query[:1]), scores[:1], atol=2e-5, rtol=2e-5)
    return scores


def replay(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    noea_lock = digest(RUN / "code/frozen_acra.json")
    audit_path = PUBLIC / "analysis/verification.json"
    public_audit = load_json(audit_path)
    assert public_audit["status"] == "passed" and public_audit["complete_folds"] == 42
    assert public_audit["plan_sha256"] == noea_lock
    dataset = load_module(ROOT / "cvep_cv100_strict_20261029/dataset.py", "retained_acra_cv100_protocol")
    data = dataset.N3Data(alignment="EA")
    # Reuse role/identity audit; allocate from the original unchanged local epochs.
    _, plans = load_local_roles(data)
    local_data = {}
    for study in plans:
        path = ROOT / study
        plan = load_json(path / "frozen_plan.json")
        for session, item in plan["sessions"].items():
            epoch_path = path / f"{session}.npz"
            assert digest(epoch_path) == item["processed_sha256"]
            with np.load(epoch_path, allow_pickle=False) as archive:
                x, y, ids = archive["X"], archive["y"], archive["trial_ids"]
            contexts = [(name, role) for name, role in plan["protocols"].items() if role["query_session"] == session]
            local_data[session] = x, y, ids, contexts, plans[study]
    decoder_path = DEPLOYMENT / "decoder.py"
    validation = load_json(DEPLOYMENT / "inference/cv100/t01_validation.json")
    decoder_hash = digest(decoder_path)
    assert validation["status"] == "passed" and decoder_hash == validation["decoder_sha256"]
    decoder = load_module(decoder_path, "archived_decoder_local_noea")
    decoder.whitening = lambda cov: np.eye(len(cov), dtype=cov.dtype)
    predictions = []
    errors = {}
    for fold in FOLDS:
        bundle, provenance = load_public(fold, data, decoder, noea_lock)
        errors[fold] = provenance["public_max_score_error"]
        for session, (x, y, ids, contexts, plan_hash) in local_data.items():
            for model_name, (name, _) in MODELS.items():
                state = bundle[model_name]
                for seed in SEEDS:
                    pred = np.full((4, 60), -1)
                    for context, role in contexts:
                        qi = np.flatnonzero(np.isin(ids, role["query_ids"]))
                        rows = []
                        for k in range(4):
                            si = np.flatnonzero(np.isin(ids, role["support_ids"][str(k)]))
                            assert len(si) == 4 * k and not np.intersect1d(si, qi).size
                            clf = decoder.Decoder(state, seed, k).fit(x[si] if k else None, y[si] if k else None)
                            np.testing.assert_array_equal(clf.ea, np.eye(8))
                            scores = checked_scores(clf, x[qi])
                            predicted = scores.argmax(1)
                            assert np.all(pred[k, qi] == -1)
                            pred[k, qi] = predicted
                            rows.append({
                                "k": k, "scores": scores.tolist(), "y_pred": predicted.tolist(), "y_true": y[qi].tolist(),
                                "support_ids": ids[si].tolist(), "query_ids": ids[qi].tolist(),
                                "query_session": session, "support_session": session, "protocol": context,
                            })
                        save(args.output / f"results/{context}/{name}/none/seed{seed}/t{fold:02d}.json", {
                            "status": "complete", "model": name, "alignment": "none", "seed": seed, "source_fold": fold,
                            "rows": rows, "query_fit": False, "query_batch_isolation": True, "choices": state["choices"],
                            "decoder_sha256": decoder_hash, "plan_sha256": plan_hash, **provenance,
                        })
                    assert np.all(pred >= 0)
                    for k, predicted in enumerate(pred):
                        predictions.append({
                            "session": session, "model": name, "fold": fold, "k": k, "seed": seed,
                            "accuracy": float((y == predicted).mean() * 100),
                            "macro_f1": float(f1_score(y, predicted, labels=np.arange(4), average="macro") * 100),
                        })
        print("FOLD_COMPLETE", fold, errors[fold], flush=True)
    summaries = []
    per_session = []
    sessions = sorted(local_data, key=lambda v: int(v[1:]))
    for name, _ in MODELS.values():
        for k in range(4):
            rows = []
            for session in sessions:
                pairs = [r for r in predictions if (r["session"], r["model"], r["k"]) == (session, name, k)]
                assert {(r["fold"], r["seed"]) for r in pairs} == {(f, s) for f in FOLDS for s in SEEDS}
                rows.append({"session": session, "model": name, "k": k, "query_trials": 60, "source_folds": 12, **{
                    metric: float(np.mean([np.mean([r[metric] for r in pairs if r["fold"] == f]) for f in FOLDS]))
                    for metric in ("accuracy", "macro_f1")
                }})
            per_session.extend(rows)
            accuracy, f1 = [r["accuracy"] for r in rows], [r["macro_f1"] for r in rows]
            summaries.append({
                "model": name, "alignment": "none", "k": k,
                "accuracy": float(np.mean(accuracy)), "session_sd": float(np.std(accuracy, ddof=1)),
                "macro_f1": float(np.mean(f1)), "macro_f1_session_sd": float(np.std(f1, ddof=1)),
            })
    assert len(list((args.output / "results").rglob("*.json"))) == 2880
    save(args.output / "local_acra_summary.json", {
        "status": "complete", "sessions": list(range(1, 11)), "local_plan_sha256": plans,
        "contexts": 40, "predictions_files": 2880, "unique_trials": 600,
        "frozen_public_none_groups_replayed": 288, "parity_max_error": max(errors.values()),
        "frozen_public_noea_audit_sha256": digest(audit_path), "source_plan_sha256": noea_lock,
        "summary": summaries, "per_session": per_session, "runner_sha256": digest(Path(__file__)),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        replay(args)
