"""Retained public TransferLCMV comparator with identity external alignment."""

import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = os.environ.get("ACRA_BEAM_THREADS", "4")

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
ARCHIVE = Path("/home/cn/chenneng/cvep_n3_public_beamformer_20261105")
sys.path.insert(0, str(ARCHIVE))
from api import dataset, public, verify


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, record):
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(record), encoding="utf8")
    partial.replace(path)


def save_array(path, **arrays):
    partial = path.with_suffix(".tmp")
    with partial.open("wb") as stream:
        np.savez(stream, **arrays)
    partial.replace(path)


def prepare_source(data, upstream, cache, dataset_name, subject, run_hash):
    path = cache / f"s{subject:02d}"
    commit = path.with_suffix(".json")
    if commit.is_file():
        receipt = json.loads(commit.read_text())
        assert receipt["run_sha256"] == run_hash
        assert receipt["data_sha256"] == data.manifest_sha
        assert all(digest(cache / name) == h for name, h in receipt["files"].items())
        return
    pack = data.raw[subject]
    include = pack["block"] != (4 if dataset_name == "thielen" else 10)
    trial_ids = pack["trial_ids"][include].tolist()
    reference = json.loads((ARCHIVE / f"cache/{dataset_name}/s{subject:02d}.json").read_text())
    assert reference["source_ids"] == trial_ids and reference["data_sha256"] == data.manifest_sha
    x = data.C.norm(pack["X"][include]).astype(np.float32).astype(np.float64)
    stats = upstream.SubjectStats(x, pack["y"][include], np.arange(data.classes))
    files = {}
    for suffix, values in (("_cov.npy", stats.cov), ("_means.npy", stats.means)):
        output = cache / (path.name + suffix)
        partial = output.with_suffix(".tmp")
        with partial.open("wb") as stream:
            np.save(stream, values, allow_pickle=False)
        partial.replace(output)
        files[output.name] = digest(output)
    save_json(commit, dict(
        subject=subject, source_ids=trial_ids, data_sha256=data.manifest_sha,
        external_alignment="none", run_sha256=run_hash, files=files,
    ))
    print("SOURCE_COMPLETE", dataset_name, subject, flush=True)


def outer_fold(data, upstream, cache, dataset_name, target, frozen, run_hash):
    result = HERE / "results" / dataset_name / f"t{target:02d}.json"
    if result.is_file():
        existing = json.loads(result.read_text())
        assert existing["status"] == "complete" and existing["run_sha256"] == run_hash
        if dataset_name == "cv100":
            assert digest(HERE / "pools" / dataset_name / result.with_suffix(".npz").name) == existing["pool_sha256"]
        return
    started = time.monotonic()
    previous = json.loads((ARCHIVE / "results" / dataset_name / result.name).read_text())
    ids = [s for s in data.ids if s != target]
    inner = data.roles(target)["inner"]
    assert ids == previous["role"]["train"] and inner == previous["inner_roles"]
    assert all(
        set(split["train"]) | set(split["held"]) == set(ids)
        and not set(split["train"]) & set(split["held"])
        for split in inner
    )
    means = []
    for s in ids:
        means.append(np.load(cache / f"s{s:02d}_means.npy"))
        individual_cov = np.load(cache / f"s{s:02d}_cov.npy", mmap_mode="r")
        if s == ids[0]:
            cov = np.array(individual_cov, copy=True)
        else:
            cov += individual_cov
    cov /= len(ids)
    mean = np.mean(means, axis=0)
    pool_hash = None
    if dataset_name == "cv100":
        pool = HERE / "pools" / dataset_name / result.with_suffix(".npz").name
        save_array(pool, means=mean, cov=cov, source_ids=np.array(ids))
        pool_hash = digest(pool)
    classes = np.arange(data.classes)
    pack = data.raw[target]
    rows = []
    for k in range(4):
        si, qi = data.indices(pack, k)
        support_ids, query_ids = pack["trial_ids"][si], pack["trial_ids"][qi]
        assert len(si) == data.classes * k and len(qi) == 20
        assert set(support_ids).isdisjoint(query_ids)
        ref, = [r for r in previous["rows"] if r["method"] == "public_transfer_lcmv_tau4" and r["k"] == k]
        np.testing.assert_array_equal(support_ids, ref["support_ids"])
        np.testing.assert_array_equal(query_ids, ref["query_ids"])
        np.testing.assert_array_equal(pack["y"][qi], ref["y_true"])
        s = data.C.norm(pack["X"][si]).astype(np.float32).astype(np.float64)
        q = data.C.norm(pack["X"][qi]).astype(np.float32).astype(np.float64)
        clf = upstream.TransferLCMV(classes, mean, cov, tau=4.).fit(s, pack["y"][si], np.eye(8))
        scores = clf.decision_function(q)
        assert scores.shape == (20, data.classes) and np.isfinite(scores).all()
        np.testing.assert_allclose(clf.decision_function(q[:1]), scores[:1], rtol=2e-10, atol=2e-10)
        perturbed = q.copy()
        perturbed[1:] *= 100
        np.testing.assert_allclose(clf.decision_function(perturbed)[:1], scores[:1], rtol=2e-10, atol=2e-10)
        rows.append(dict(
            k=k, support_ids=support_ids.tolist(), query_ids=query_ids.tolist(),
            y_true=pack["y"][qi].tolist(), y_pred=scores.argmax(axis=1).tolist(),
            scores=scores.tolist(),
        ))
    save_json(result, dict(
        status="complete", dataset=dataset_name, subject=target, model="Public third-party TransferLCMV",
        alignment="none", seed=71, backend="upstream numpy.linalg.solve float64",
        source_ids=ids, held_source_roles=inner, query_fit=False, tau=4.,
        data_sha256=data.manifest_sha, upstream_freeze_sha256=frozen, run_sha256=run_hash,
        pool_sha256=pool_hash, rows=rows, seconds=time.monotonic() - started,
    ))
    print("FOLD_COMPLETE", dataset_name, target, f"{time.monotonic() - started:.1f}s", flush=True)


def main():
    parser = ArgumentParser()
    parser.add_argument("dataset", choices=("thielen", "cv100"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    frozen = verify()
    run_hash = digest(Path(__file__).resolve())
    D = dataset(args.dataset)
    upstream = public()
    cache, results, pools = (HERE / x / args.dataset for x in ("sources", "results", "pools"))
    for directory in (cache, results, pools):
        directory.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=int(os.environ["OPENBLAS_NUM_THREADS"])):
        with ThreadPoolExecutor(max_workers=args.workers) as workers:
            list(workers.map(lambda s: prepare_source(D, upstream, cache, args.dataset, s, run_hash), D.ids))
            list(workers.map(lambda t: outer_fold(D, upstream, cache, args.dataset, t, frozen, run_hash), D.ids))
    print("COMPLETE", args.dataset, len(D.ids), flush=True)


if __name__ == "__main__":
    main()
