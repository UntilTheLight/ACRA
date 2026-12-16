"""Replay no-external-EA TTCA with the frozen public and local support roles."""

import os

for thread_variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[thread_variable] = "1"

import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import pickle
import sys

import numpy as np
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits


ROOT = Path("/home/cn/chenneng")
MIAO = ROOT / "cvep_n3_miao_sos_20261105"
SOURCE_FOLDS = range(1, 13)
LOCAL_STUDIES = {
    "cv100_external_cn_leaveblock_20261204": range(1, 5),
    "cv100_external_cn_new_20261204": range(5, 8),
    "cv100_external_cn_new_20261205": range(8, 11),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def open_api():
    spec = importlib.util.spec_from_file_location("retained_miao_runner", MIAO / "run.py")
    api = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = api
    spec.loader.exec_module(api)
    return api


def load_frozen_public_models(api, data, plan_hash):
    verification = read_json(MIAO / "compact_verification.json")
    assert verification["status"] == "passed" and verification["folds"] == 42
    compact_hashes = {item["path"]: item["sha256"] for item in verification["files"]}
    models = {}
    for fold in SOURCE_FOLDS:
        relative_path = f"compact_models/cv100/t{fold:02d}.pickle"
        path = MIAO / relative_path
        path_hash = digest(path)
        assert path_hash == compact_hashes[relative_path]
        with path.open("rb") as stream:
            model = pickle.load(stream)["TTCA_none_k0"]
        receipt_path = MIAO / f"results/cv100/t{fold:02d}.json"
        receipt = read_json(receipt_path)
        source_ids = [s for s in SOURCE_FOLDS if s != fold]
        assert receipt["status"] == "complete" and receipt["smoke"] is False
        assert receipt["role"] == {"train": source_ids, "held": [fold]}
        assert receipt["plan_sha256"] == plan_hash and receipt["data_sha256"] == data.manifest_sha
        saved_row, = (row for row in receipt["rows"] if row["key"] == "TTCA_none_k0")
        assert saved_row["status"] == "complete" and saved_row["query_batch_isolation"]
        query_indices = data.indices(data.raw[fold], 0)[1]
        query = normalized(data, data.raw[fold]["X"][query_indices])
        score_path = MIAO / f"scores/cv100/t{fold:02d}.npz"
        assert digest(score_path) == receipt["scores_sha256"]
        with np.load(score_path, allow_pickle=False) as archived:
            actual = model.predict(query.copy())
            np.testing.assert_allclose(model.corrmatrix, archived[saved_row["key"]], atol=1e-10, rtol=1e-10)
        np.testing.assert_array_equal(actual, saved_row["y_pred"])
        models[fold] = model, path, path_hash, source_ids
    return models


def normalized(data, epochs):
    return np.einsum("dc,nct->ndt", np.eye(8), data.C.norm(epochs)).astype("float32").astype("float64")


def metrics(y, prediction):
    assert y.shape == prediction.shape == (60,)
    return {
        "accuracy": float((y == prediction).mean() * 100),
        "macro_f1": float(f1_score(y, prediction, labels=np.arange(4), average="macro") * 100),
    }


def main(args):
    api = open_api()
    public_plan_hash = api.verify()
    upstream = api.official()
    data = api.dataset("cv100")
    stimulus, sample_rate, samples = api.stimulus(data)
    models = load_frozen_public_models(api, data, public_plan_hash)
    records = []
    original_plans = {}
    for study, session_numbers in LOCAL_STUDIES.items():
        path = ROOT / study
        plan_file = path / "frozen_plan.json"
        plan = read_json(plan_file)
        plan_hash = digest(plan_file)
        audit = read_json(path / "source_and_block_audit.json")
        assert audit["status"] == "passed" and audit["plan_sha256"] == plan_hash
        original_plans[study] = plan_hash
        for session_number in session_numbers:
            session = f"s{session_number}"
            epoch_file = path / f"{session}.npz"
            assert digest(epoch_file) == plan["sessions"][session]["processed_sha256"]
            with np.load(epoch_file, allow_pickle=False) as archive:
                local = {key: archive[key] for key in ("X", "y", "trial_ids", "block", "codes", "channels")}
            np.testing.assert_array_equal(local["codes"], np.load(data.C.ROOT / "data/processed/codes.npy"))
            np.testing.assert_array_equal(local["trial_ids"], np.arange(1, 61))
            np.testing.assert_array_equal(local["block"], np.repeat(np.arange(1, 16), 4))
            assert local["X"].shape == (60, 8, 1100)
            contexts = [(name, role) for name, role in plan["protocols"].items() if role["query_session"] == session]
            assert len(contexts) == 4
            assert sorted(i for _, role in contexts for i in role["query_ids"]) == list(range(1, 61))
            per_fold = {fold: {k: np.full(60, -1) for k in range(4)} for fold in SOURCE_FOLDS}
            for context, role in contexts:
                assert role["support_session"] == session
                query_indices = np.flatnonzero(np.isin(local["trial_ids"], role["query_ids"]))
                query = normalized(data, local["X"][query_indices])
                assert local["trial_ids"][query_indices].tolist() == role["query_ids"]
                # For positive budgets, this comparator refits from that context's
                # local support alone, so the result is identical in all source folds.
                positive = {}
                for k in (1, 2, 3):
                    support_indices = np.flatnonzero(np.isin(local["trial_ids"], role["support_ids"][str(k)]))
                    assert len(support_indices) == 4 * k
                    assert len(np.intersect1d(support_indices, query_indices)) == 0
                    assert local["trial_ids"][support_indices].tolist() == role["support_ids"][str(k)]
                    np.testing.assert_array_equal(np.bincount(local["y"][support_indices], minlength=4), np.full(4, k))
                    model = upstream.TTCA(
                        stimulus, stimulus, srate=sample_rate, winLEN=(samples - round(.14 * sample_rate)) / sample_rate,
                        labels_test=np.arange(4), tmax=.16, n_band=2, bandmethod=3, jitter=1, filterlearn=False,
                    )
                    model.fit(normalized(data, local["X"][support_indices]), local["y"][support_indices].copy())
                    positive[k] = query_scores(model, query)
                for fold, (model, checkpoint, checkpoint_hash, source_ids) in models.items():
                    scores = {0: query_scores(model, query), **positive}
                    rows = []
                    for k, score in scores.items():
                        prediction = score.argmax(1)
                        assert np.all(per_fold[fold][k][query_indices] == -1)
                        per_fold[fold][k][query_indices] = prediction
                        rows.append({
                            "k": k, "scores": score.tolist(), "y_pred": prediction.tolist(),
                            "y_true": local["y"][query_indices].tolist(), "support_ids": role["support_ids"][str(k)],
                            "query_ids": role["query_ids"], "support_session": session, "query_session": session,
                            "protocol": context,
                        })
                    save(args.output / f"results/{context}/Miao_TTCA/none/seed71/t{fold:02d}.json", {
                        "status": "complete", "model": "Miao_TTCA", "alignment": "none",
                        "source_fold": fold, "source_ids": source_ids, "seed": 71, "rows": rows,
                        "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_hash,
                        "source_only_k0": True, "support_only_positive_k": True, "query_fit": False,
                        "public_none_k0_replayed": True, "query_batch_isolation": True, "plan_sha256": plan_hash,
                    })
            for k in range(4):
                scores = [metrics(local["y"], per_fold[fold][k]) for fold in SOURCE_FOLDS]
                records.append({"session": session, "k": k, "query_trials": 60, "source_folds": 12, **{
                    key: float(np.mean([entry[key] for entry in scores])) for key in ("accuracy", "macro_f1")
                }})
            print("SESSION_COMPLETE", session, flush=True)
    summary = []
    for k in range(4):
        entries = [entry for entry in records if entry["k"] == k]
        assert len(entries) == 10
        accuracy = [entry["accuracy"] for entry in entries]
        f1 = [entry["macro_f1"] for entry in entries]
        summary.append({
            "model": "Miao_TTCA", "alignment": "none", "k": k,
            "accuracy": float(np.mean(accuracy)), "session_sd": float(np.std(accuracy, ddof=1)),
            "macro_f1": float(np.mean(f1)), "macro_f1_session_sd": float(np.std(f1, ddof=1)),
        })
    save(args.output / "local_miao_summary.json", {
        "status": "complete", "sessions": list(range(1, 11)), "public_plan_sha256": public_plan_hash,
        "local_plan_sha256": original_plans, "contexts": 40, "predictions_files": 480, "unique_trials": 600,
        "frozen_public_none_k0_folds_replayed": 12, "summary": summary, "per_session": records,
        "runner_sha256": digest(Path(__file__)),
    })


def query_scores(model, query):
    prediction = model.predict(query.copy())
    scores = model.corrmatrix.copy()
    assert scores.shape == (len(query), 4) and np.isfinite(scores).all()
    np.testing.assert_array_equal(scores.argmax(1), prediction)
    model.predict(query[:1].copy())
    np.testing.assert_allclose(scores[:1], model.corrmatrix, atol=1e-12, rtol=1e-12)
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    with threadpool_limits(limits=1):
        main(parser.parse_args())
