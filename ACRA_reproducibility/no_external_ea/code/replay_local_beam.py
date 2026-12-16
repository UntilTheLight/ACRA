"""Replay Public TransferLCMV with the validated no-EA Castillos covariance pools."""

import os

THREADS = int(os.environ.get("ACRA_BEAM_THREADS", "4"))
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = str(THREADS)

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits


ROOT = Path("/home/cn/chenneng")
ORIGINAL = ROOT / "cvep_n3_public_beamformer_20261105"
PUBLIC_RUN = ROOT / "tnsre_noea_completion_20261214/beam"
FOLDS = range(1, 13)
STUDIES = (
    "cv100_external_cn_leaveblock_20261204",
    "cv100_external_cn_new_20261204",
    "cv100_external_cn_new_20261205",
)


def load_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def save(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(document) + "\n", encoding="utf8")
    staging.replace(path)


def normalized(data, epochs):
    return data.C.norm(epochs).astype(np.float32).astype(np.float64)


def load_local_roles(data):
    sessions = {}
    plans = {}
    codes = np.load(data.C.ROOT / "data/processed/codes.npy")
    for study in STUDIES:
        location = ROOT / study
        plan_path = location / "frozen_plan.json"
        plan = load_json(plan_path)
        plan_hash = digest(plan_path)
        audit = load_json(location / "source_and_block_audit.json")
        assert audit["status"] == "passed" and audit["plan_sha256"] == plan_hash
        plans[study] = plan_hash
        for label, record in plan["sessions"].items():
            ep = location / f"{label}.npz"
            assert digest(ep) == record["processed_sha256"]
            with np.load(ep, allow_pickle=False) as z:
                ids, target, epoch = z["trial_ids"], z["y"], normalized(data, z["X"])
                np.testing.assert_array_equal(ids, np.arange(1, 61))
                np.testing.assert_array_equal(z["block"], np.repeat(np.arange(1, 16), 4))
                np.testing.assert_array_equal(z["codes"], codes)
            assert epoch.shape == (60, 8, 1100)
            contexts = []
            for name, role in plan["protocols"].items():
                if role["query_session"] != label:
                    continue
                assert role["support_session"] == label
                qi = np.flatnonzero(np.isin(ids, role["query_ids"]))
                assert ids[qi].tolist() == role["query_ids"]
                by_k = {}
                for k in range(4):
                    si = np.flatnonzero(np.isin(ids, role["support_ids"][str(k)]))
                    assert len(si) == 4 * k and not np.intersect1d(si, qi).size
                    assert ids[si].tolist() == role["support_ids"][str(k)]
                    np.testing.assert_array_equal(np.bincount(target[si], minlength=4), np.full(4, k))
                    by_k[k] = si
                contexts.append((name, qi, by_k))
            assert len(contexts) == 4 and sorted(q for _, qi, _ in contexts for q in qi) == list(range(60))
            sessions[label] = epoch, target, ids, contexts, plan_hash
    assert set(sessions) == {f"s{i}" for i in range(1, 11)}
    return sessions, plans


def query_scores(clf, query):
    scores = clf.decision_function(query)
    assert scores.shape == (len(query), 4) and np.isfinite(scores).all()
    np.testing.assert_allclose(clf.decision_function(query[:1]), scores[:1], atol=2e-10, rtol=2e-10)
    return scores


def run_fold(fold, data, upstream, public_hash, sessions, output):
    begin = time.monotonic()
    fold_path = PUBLIC_RUN / f"results/cv100/t{fold:02d}.json"
    pool_path = PUBLIC_RUN / f"pools/cv100/t{fold:02d}.npz"
    saved_metrics = output / f"fold_metrics/t{fold:02d}.json"
    prior = load_json(fold_path)
    source_ids = [source for source in FOLDS if source != fold]
    assert prior["status"] == "complete" and prior["source_ids"] == source_ids
    assert prior["alignment"] == "none" and prior["seed"] == 71 and prior["tau"] == 4.
    assert prior["data_sha256"] == data.manifest_sha and prior["upstream_freeze_sha256"] == public_hash
    assert prior["query_fit"] is False
    pool_hash = digest(pool_path)
    assert prior["pool_sha256"] == pool_hash
    if saved_metrics.is_file():
        old = load_json(saved_metrics)
        assert old["pool_sha256"] == pool_hash and old["runner_sha256"] == digest(Path(__file__))
        return old["per_session"]
    with np.load(pool_path, allow_pickle=False) as archive:
        covariance, mean = archive["cov"], archive["means"]
        np.testing.assert_array_equal(archive["source_ids"], source_ids)
    classes = np.arange(4)
    identity = np.eye(8)

    def fit(epochs, labels):
        return upstream.TransferLCMV(classes, mean, covariance, tau=4.).fit(epochs, labels, identity)

    public_pack = data.raw[fold]
    models = {}
    for saved in prior["rows"]:
        k = saved["k"]
        support, query = data.indices(public_pack, k)
        np.testing.assert_array_equal(public_pack["trial_ids"][support], saved["support_ids"])
        np.testing.assert_array_equal(public_pack["trial_ids"][query], saved["query_ids"])
        models[k] = fit(normalized(data, public_pack["X"][support]), public_pack["y"][support])
        checks = query_scores(models[k], normalized(data, public_pack["X"][query]))
        np.testing.assert_allclose(checks, saved["scores"], rtol=2e-9, atol=2e-9)
        np.testing.assert_array_equal(checks.argmax(1), saved["y_pred"])
    source_model = models[0]
    per_session = []
    for session, (x, y, ids, contexts, plan_hash) in sessions.items():
        # A repeated support set within this session produces the same weights.
        # Its fit is read-only at scoring and is never reused across sessions.
        fits = {(): source_model}
        predictions = np.full((4, 60), -1)
        for name, query, by_k in contexts:
            rows = []
            for k, support in by_k.items():
                support_key = tuple(support)
                if support_key not in fits:
                    fits[support_key] = fit(x[support], y[support])
                scores = query_scores(fits[support_key], x[query])
                predicted = scores.argmax(1)
                assert np.all(predictions[k, query] == -1)
                predictions[k, query] = predicted
                rows.append({
                    "k": k, "scores": scores.tolist(), "y_pred": predicted.tolist(), "y_true": y[query].tolist(),
                    "support_ids": ids[support].tolist(), "query_ids": ids[query].tolist(),
                    "query_session": session, "support_session": session, "protocol": name,
                })
            save(output / f"results/{name}/Public_TransferLCMV/none/seed71/t{fold:02d}.json", {
                "status": "complete", "model": "Public_TransferLCMV", "alignment": "none", "seed": 71,
                "source_fold": fold, "source_ids": source_ids, "rows": rows, "tau": 4.,
                "source_pool": str(pool_path), "pool_sha256": pool_hash,
                "query_fit": False, "query_batch_isolation": True, "plan_sha256": plan_hash,
                "public_none_predictions_replayed": True,
            })
        assert np.all(predictions >= 0)
        for k, predicted in enumerate(predictions):
            per_session.append({
                "source_fold": fold, "session": session, "k": k, "query_trials": 60,
                "accuracy": float((y == predicted).mean() * 100),
                "macro_f1": float(f1_score(y, predicted, labels=classes, average="macro") * 100),
            })
        print("SESSION_COMPLETE", fold, session, round(time.monotonic() - begin, 1), flush=True)
    save(saved_metrics, {
        "status": "complete", "pool_sha256": pool_hash, "runner_sha256": digest(Path(__file__)),
        "per_session": per_session,
    })
    print("FOLD_COMPLETE", fold, flush=True)
    return per_session


def main(args):
    sys.path.insert(0, str(ORIGINAL))
    spec = importlib.util.spec_from_file_location("retained_beam_api", ORIGINAL / "api.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    freeze_hash = module.verify()
    data = module.dataset("cv100")
    upstream = module.public()
    sessions, plan_hashes = load_local_roles(data)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        records = [entry for fold in pool.map(
            lambda fold: run_fold(fold, data, upstream, freeze_hash, sessions, args.output), FOLDS,
        ) for entry in fold]
    ordered = sorted(sessions, key=lambda s: int(s[1:]))
    per_session = []
    summary = []
    for k in range(4):
        rows = []
        for session in ordered:
            pairs = [r for r in records if r["session"] == session and r["k"] == k]
            assert len(pairs) == 12 and {r["source_fold"] for r in pairs} == set(FOLDS)
            rows.append({"session": session, "k": k, "query_trials": 60, "source_folds": 12, **{
                metric: float(np.mean([r[metric] for r in pairs])) for metric in ("accuracy", "macro_f1")
            }})
        per_session.extend(rows)
        accuracy = [r["accuracy"] for r in rows]
        f1 = [r["macro_f1"] for r in rows]
        summary.append({
            "model": "Public_TransferLCMV", "alignment": "none", "k": k,
            "accuracy": float(np.mean(accuracy)), "session_sd": float(np.std(accuracy, ddof=1)),
            "macro_f1": float(np.mean(f1)), "macro_f1_session_sd": float(np.std(f1, ddof=1)),
        })
    assert len(list((args.output / "results").rglob("*.json"))) == 480
    save(args.output / "local_beam_summary.json", {
        "status": "complete", "sessions": list(range(1, 11)), "public_plan_sha256": freeze_hash,
        "local_plan_sha256": plan_hashes, "contexts": 40, "predictions_files": 480, "unique_trials": 600,
        "frozen_public_none_folds_replayed": 12, "summary": summary, "per_session": per_session,
        "runner_sha256": digest(Path(__file__)),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    with threadpool_limits(limits=THREADS):
        main(parser.parse_args())
