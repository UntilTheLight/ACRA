"""Verify shipped setting counts and aggregate local-replay results."""

import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path


PACKAGE = Path(__file__).resolve().parents[1]
DIAGNOSTICS = PACKAGE / "local_diagnostics"
MODELS = {"ACRA": "archived_lag", "ACRA-CF": "weighted_ridge"}
SEEDS = (71, 172, 273)


def read_json(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def near(observed, expected):
    assert math.isclose(observed, expected, rel_tol=0, abs_tol=1e-9), (observed, expected)


def check_settings():
    freeze = read_json(DIAGNOSTICS / "frozen_castillos_settings.json")
    replay = read_json(DIAGNOSTICS / "notch_summary.json")
    decoder_digest = digest(PACKAGE / "deployment/decoder.py")
    assert digest(DIAGNOSTICS / "decoder.py") == decoder_digest == replay["decoder_sha256"]
    folds = range(1, 13)
    counts = {model: {k: Counter() for k in range(4)} for model in MODELS}
    with (PACKAGE / "frozen/data/source_selected_settings.csv").open(newline="", encoding="utf8") as f:
        learned_settings = {
            (int(row["subject"]), int(row["k"])): (
                None if row["strength"] == "disabled" else float(row["strength"]),
                float(row["residual_mix"]),
            )
            for row in csv.DictReader(f)
            if row["dataset"] == "cv100"
        }
    assert len(learned_settings) == len(folds) * 4
    for fold in folds:
        name = f"t{fold:02d}"
        receipt_path = DIAGNOSTICS / "results/cv100" / f"{name}.json"
        assert digest(receipt_path) == freeze["public_receipt_hashes"][
            f"n3_weighted_source_training_20261105/snapshot/results/cv100/{name}.json"
        ]
        receipt = read_json(receipt_path)
        assert receipt["target"] == fold and tuple(receipt["seeds"]) == SEEDS
        assert receipt["status"] == "complete" and not receipt["smoke"] and all(receipt["audits"].values())
        assert digest(DIAGNOSTICS / "checkpoints/cv100" / f"{name}.pt") == receipt["checkpoint_sha256"]
        validation = read_json(DIAGNOSTICS / "inference/cv100" / f"{name}_validation.json")
        assert validation["status"] == "passed" and validation["decoder_sha256"] == decoder_digest
        assert digest(DIAGNOSTICS / "inference/cv100" / f"{name}.pt") == validation["state_sha256"]
        for model, arm in MODELS.items():
            for k, tally in counts[model].items():
                choice = receipt["choices"][f"{arm}_k{k}"]
                setting = (choice["strength"], choice["mix"])
                tally[setting] += 1
                if model == "ACRA":
                    assert setting == learned_settings[fold, k]
    for model in MODELS:
        for k, tally in counts[model].items():
            given = freeze["joint_frequencies"][model][str(k)]
            assert tally == Counter({(row["lambda"], row["mu"]): row["folds"] for row in given})
    return len(folds), len(learned_settings)


def check_notch():
    replay = read_json(DIAGNOSTICS / "notch_summary.json")
    sessions = tuple(f"s{i}" for i in range(1, 11))
    assert set(replay["per_session"]) == set(replay["input_sha256"]) == set(sessions)
    assert replay["paired_predictions_per_arm"] == len(sessions) * len(MODELS) * 4 * 60 * len(SEEDS) * 12
    with (DIAGNOSTICS / "external_sessions_summary.csv").open(newline="", encoding="utf8") as f:
        published = {
            (row["model"], int(row["k"])): float(row["accuracy"])
            for row in csv.DictReader(f) if row["alignment"] == "EA"
        }
    for names, group in ((sessions, "all_ten_sessions"), (sessions[7:], "s8_to_s10")):
        for variant in MODELS:
            aggregate = replay[group][variant]
            for arm in ("notched", "unnotched"):
                values = aggregate[arm]["mean_accuracy"]
                for k, value in enumerate(values):
                    near(value, statistics.mean(
                        replay["per_session"][name][variant][arm]["mean_accuracy"][k] for name in names
                    ))
                    if group == "all_ten_sessions" and arm == "unnotched":
                        model = "Weighted_prior_ridge" if variant == "ACRA-CF" else variant
                        near(published[model, k], value)
                near(values[3] - values[2], aggregate[arm]["k3_minus_k2_pp"])
            for k, delta in enumerate(aggregate["notch_minus_original_pp"]):
                near(delta, aggregate["notched"]["mean_accuracy"][k] - aggregate["unnotched"]["mean_accuracy"][k])
    return len(sessions), replay["paired_predictions_per_arm"]


if __name__ == "__main__":
    n_folds, n_settings = check_settings()
    n_sessions, n_predictions = check_notch()
    print(json.dumps({
        "status": "passed",
        "source_folds": n_folds,
        "learned_settings_matched_to_manuscript": n_settings,
        "frozen_checkpoint_hashes_checked": 2 * n_folds,
        "session_aggregates_checked": n_sessions,
        "archived_prediction_count_per_filter_arm": n_predictions,
        "scope": "Bundled states, source-setting receipts and aggregate result replay",
    }))
