"""Replay the two bundled public examples with both no-external-EA ACRA variants."""
import json
from hashlib import file_digest
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deployment"))
import decoder

FOLDER = Path(__file__).resolve().parent / "acra_public"
MODELS = {"archived_lag": "ACRA", "weighted_ridge": "ACRA-CF"}


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def replay(dataset):
    target = Path(dataset) / "t01"
    receipt = json.loads((FOLDER / "results" / target.with_suffix(".json")).read_text(encoding="utf-8"))
    assert receipt["alignment"] == "none" and receipt["query_fit"] is False
    state = FOLDER / "checkpoints" / target.with_suffix(".pt")
    scores = FOLDER / "scores" / target.with_suffix(".npz")
    assert digest(state) == receipt["checkpoint_sha256"]
    assert digest(scores) == receipt["scores_sha256"]
    models = torch.load(state, map_location="cpu", weights_only=False)["bundles"]
    sample = ROOT / "deployment" / dataset / "t01_inputs.npz"
    maximum = 0.
    with np.load(sample, allow_pickle=False) as samples, np.load(scores, allow_pickle=False) as expected:
        with patch.object(decoder, "whitening", lambda c: np.eye(len(c), dtype=c.dtype)):
            for row in receipt["rows"]:
                state = models[MODELS[row["method"]]]
                assert state["alignment"] == "none"
                k = row["k"]
                fit = decoder.Decoder(state, row["seed"], k).fit(
                    samples[f"support_k{k}"] if k else None, samples[f"labels_k{k}"] if k else None)
                np.testing.assert_array_equal(fit.ea, np.eye(8))
                actual = fit.score(samples["query"])
                archived = expected[row["key"]]
                np.testing.assert_allclose(actual, archived, atol=3e-4, rtol=3e-4)
                np.testing.assert_array_equal(actual.argmax(-1), row["y_pred"])
                maximum = max(maximum, float(np.abs(actual - archived).max()))
    assert len(receipt["rows"]) == 24
    return {"groups": 24, "max_abs_score_error": maximum}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps({dataset: replay(dataset) for dataset in ("thielen", "cv100")}, indent=2))
