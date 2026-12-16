"""Paired 50 Hz notch diagnostic on ten local sessions with frozen decoders."""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy import signal
import torch


ROOT = Path("/home/cn/chenneng")
OUTPUT = Path(__file__).resolve().parent
COMPLETION = ROOT / "cvep_tnsre_completion_20261111"
WEIGHTED = ROOT / "cvep_n3_weighted_source_training_20261105"
EVALUATIONS = [
    ROOT / f"cv100_external_cn_{suffix}"
    for suffix in ("leaveblock_20261204", "new_20261204", "new_20261205")
]
RAW_EPOCHS = {
    "s1": "cv100_external_cn_20261201/session/epochs_500Hz.npz",
    "s2": "cv100_external_cn_20261202/session2/epochs_500Hz.npz",
    "s3": "cv100_external_cn_20261203/derived/s3/epochs_500Hz.npz",
    "s4": "cv100_external_cn_20261203/derived/s4/epochs_500Hz.npz",
    **{
        f"s{index}": f"cv100_external_cn_new_20261204/s{index}_original/epochs_500Hz.npz"
        for index in range(5, 8)
    },
    **{
        f"s{index}": f"cv100_external_cn_new_20261205/s{index}_original/epochs_500Hz.npz"
        for index in (8, 9)
    },
    "s10": "cv100_external_cn_new_20261205/derived/s10/epochs_500Hz.npz",
}
VARIANTS = {"ACRA": "ACRA", "ACRA-CF": "Weighted_prior_ridge"}
SEEDS = (71, 172, 273)
N_FOLDS = 12


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_sessions():
    bandpass = signal.butter(4, [1, 60], btype="bandpass", fs=500, output="sos")
    notch = signal.iirnotch(50, Q=30, fs=500)
    sessions = {}
    for evaluation in EVALUATIONS:
        plan_path = evaluation / "frozen_plan.json"
        plan = read_json(plan_path)
        for session, record in plan["sessions"].items():
            raw_path = ROOT / RAW_EPOCHS[session]
            raw_hash = digest(raw_path)
            if "epoch_sha256" in record:
                assert raw_hash == record["epoch_sha256"], session
            baseline_path = evaluation / f"{session}.npz"
            assert digest(baseline_path) == record["processed_sha256"], session
            with np.load(raw_path) as raw, np.load(baseline_path) as baseline:
                x = raw["X"].astype(np.float64)
                assert x.shape == (60, 8, 1100) and np.isfinite(x).all()
                assert raw["sample_rate_hz"].item() == 500
                for raw_key, baseline_key in [
                    ("y", "y"),
                    ("trial_id", "trial_ids"),
                    ("block_id", "block"),
                    ("channels", "channels"),
                    ("codes", "codes"),
                ]:
                    np.testing.assert_array_equal(raw[raw_key], baseline[baseline_key])
                replay = signal.sosfiltfilt(bandpass, x, axis=-1).astype(np.float32)
                unnotched = baseline["X"]
                np.testing.assert_allclose(replay, unnotched, atol=1e-5, rtol=1e-6)
                notched = signal.sosfiltfilt(
                    bandpass, signal.filtfilt(*notch, x, axis=-1), axis=-1
                ).astype(np.float32)
                labels = baseline["y"]
                trial_ids = baseline["trial_ids"]
            protocol = {
                name: role for name, role in plan["protocols"].items()
                if role["query_session"] == session
            }
            assert len(protocol) == 4
            assert sorted(i for role in protocol.values() for i in role["query_ids"]) == list(range(1, 61))
            assert all(role["support_session"] == session for role in protocol.values())
            for role in protocol.values():
                assert all(
                    len(role["support_ids"][str(k)]) == 4 * k
                    and not (set(role["support_ids"][str(k)]) & set(role["query_ids"]))
                    for k in range(4)
                )
            sessions[session] = {
                "x": {"unnotched": unnotched, "notched": notched},
                "labels": labels,
                "trial_ids": trial_ids,
                "protocol": protocol,
                "evaluation": evaluation,
                "plan_hash": digest(plan_path),
                "raw_sha256": raw_hash,
                "original_preprocessed_sha256": record["processed_sha256"],
                "raw_to_original_max_abs_error": float(np.max(np.abs(replay - unnotched))),
            }
            print("VERIFIED_INPUT", session, flush=True)
    assert set(sessions) == set(RAW_EPOCHS)
    return sessions


def load_bundles(fold):
    checkpoint = COMPLETION / f"inference/cv100/t{fold:02d}.pt"
    validation = read_json(checkpoint.with_name(f"t{fold:02d}_validation.json"))
    checkpoint_hash = digest(checkpoint)
    decoder_hash = digest(COMPLETION / "decoder.py")
    assert validation["status"] == "passed"
    assert validation["state_sha256"] == checkpoint_hash
    assert validation["decoder_sha256"] == decoder_hash
    learned = torch.load(checkpoint, map_location="cpu", weights_only=False)
    ridge_path = WEIGHTED / f"checkpoints/cv100/t{fold:02d}.pt"
    ridge_hash = digest(ridge_path)
    ridge_metadata = read_json(WEIGHTED / f"results/cv100/t{fold:02d}.json")
    assert ridge_metadata["checkpoint_sha256"] == ridge_hash
    ridge_state = torch.load(ridge_path, map_location="cpu", weights_only=False)
    assert learned["source_ids"] == ridge_state["role"]["train"] == [
        participant for participant in range(1, N_FOLDS + 1) if participant != fold
    ]
    ridge = {
        **learned,
        "states": {
            str(seed): ridge_state["states"][f"outer_{seed}_weighted_ridge"] for seed in SEEDS
        },
        "choices": {
            str(k): ridge_state["choices"][f"weighted_ridge_k{k}"] for k in range(4)
        },
    }
    for state in ridge["states"].values():
        assert torch.count_nonzero(state["logp"]) == torch.count_nonzero(state["logw"]) == 0
    return {"ACRA": (learned, checkpoint_hash), "ACRA-CF": (ridge, ridge_hash)}


def score_session(session, variants, decoder, fold):
    rows = []
    worst_error = 0.0
    for variant, (bundle, model_hash) in variants.items():
        for seed in SEEDS:
            for context, split in session["protocol"].items():
                name = VARIANTS[variant]
                path = session["evaluation"] / f"results/{context}/{name}/EA/seed{seed}/t{fold:02d}.json"
                archive = read_json(path)
                assert archive["status"] == "complete" and not archive["query_fit"]
                assert archive["checkpoint_sha256"] == model_hash
                assert archive["plan_sha256"] == session["plan_hash"]
                assert archive["choices"] == bundle["choices"]
                q = np.flatnonzero(np.isin(session["trial_ids"], split["query_ids"]))
                for k, reference in enumerate(archive["rows"]):
                    assert reference["k"] == k
                    s = np.flatnonzero(np.isin(session["trial_ids"], split["support_ids"][str(k)]))
                    labels = session["labels"]
                    assert labels[q].tolist() == reference["y_true"]
                    assert session["trial_ids"][q].tolist() == reference["query_ids"]
                    assert session["trial_ids"][s].tolist() == reference["support_ids"]
                    scores = {}
                    for arm, x in session["x"].items():
                        fitted = decoder(bundle, seed, k, "cuda").fit(
                            x[s] if k else None, labels[s] if k else None
                        )
                        scores[arm] = fitted.score(x[q])
                    archived_scores = np.asarray(reference["scores"])
                    np.testing.assert_allclose(scores["unnotched"], archived_scores, atol=3e-5, rtol=3e-5)
                    np.testing.assert_array_equal(scores["unnotched"].argmax(-1), reference["y_pred"])
                    worst_error = max(worst_error, float(np.abs(scores["unnotched"] - archived_scores).max()))
                    rows.append({
                        "variant": variant,
                        "seed": seed,
                        "source_fold": fold,
                        "context": context,
                        "k": k,
                        "query_ids": reference["query_ids"],
                        "y_true": reference["y_true"],
                        "unnotched": reference["y_pred"],
                        "notched": scores["notched"].argmax(-1).tolist(),
                    })
    return rows, worst_error


def aggregate(by_session, session_names):
    result = {}
    for variant in VARIANTS:
        result[variant] = {}
        for arm in ("unnotched", "notched"):
            means = []
            for k in range(4):
                accuracy = []
                for session in session_names:
                    rows = [
                        row for row in by_session[session] if row["variant"] == variant and row["k"] == k
                    ]
                    assert len(rows) == N_FOLDS * len(SEEDS) * 4
                    correct = sum(
                        sum(y == pred for y, pred in zip(row["y_true"], row[arm])) for row in rows
                    )
                    n = sum(len(row["y_true"]) for row in rows)
                    assert n == N_FOLDS * len(SEEDS) * 60
                    accuracy.append(100 * correct / n)
                means.append(float(np.mean(accuracy)))
            result[variant][arm] = {"mean_accuracy": means, "k3_minus_k2_pp": means[3] - means[2]}
        result[variant]["notch_minus_original_pp"] = (
            np.array(result[variant]["notched"]["mean_accuracy"])
            - result[variant]["unnotched"]["mean_accuracy"]
        ).tolist()
    return result


def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    spec = importlib.util.spec_from_file_location("decoder", COMPLETION / "decoder.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sessions = prepare_sessions()
    by_session = {session: [] for session in sessions}
    worst_error = 0.0
    for fold in range(1, N_FOLDS + 1):
        variants = load_bundles(fold)
        for name, session in sessions.items():
            rows, error = score_session(session, variants, module.Decoder, fold)
            by_session[name].extend(rows)
            worst_error = max(worst_error, error)
        print("COMPLETE_FOLD", fold, flush=True)
    summary = {
        "status": "passed",
        "design": "Exploratory paired 50 Hz IIR notch, Q=30, zero-phase on each 500 Hz epoch before the existing bandpass. Original public model, settings, and support/test split per budget.",
        "input_sha256": {
            name: {key: item[key] for key in (
                "raw_sha256", "original_preprocessed_sha256", "plan_hash", "raw_to_original_max_abs_error"
            )}
            for name, item in sessions.items()
        },
        "decoder_sha256": digest(COMPLETION / "decoder.py"),
        "unnotched_replay_max_abs_score_error": worst_error,
        "paired_predictions_per_arm": sum(
            len(row["y_true"]) for rows in by_session.values() for row in rows
        ),
        "all_ten_sessions": aggregate(by_session, list(sessions)),
        "s8_to_s10": aggregate(by_session, ["s8", "s9", "s10"]),
        "per_session": {name: aggregate(by_session, [name]) for name in sessions},
    }
    for name, data in [("notch_summary", summary), ("notch_predictions", by_session)]:
        dest = OUTPUT / f"{name}.json"
        temp = dest.with_suffix(".json.tmp")
        temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        temp.replace(dest)
    print(json.dumps(summary["all_ten_sessions"], indent=2), flush=True)


if __name__ == "__main__":
    main()
