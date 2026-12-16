"""Refit both public no-EA variants using the archived fold algorithm."""
from argparse import ArgumentParser
from hashlib import file_digest
from pathlib import Path
from types import SimpleNamespace
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from run_nested import load_inputs, indices, norm, sufficient, M, N, train, schedule_for
import response_model as response
sys.path.insert(0, str(Path(__file__).resolve().parent / 'code'))
from run_acra import Fold, read_json, file_path, save_json, SEEDS

import numpy as np
import torch
from threadpoolctl import threadpool_limits


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def batched_moments(x, d, y):
    if not len(x):
        return {key: d.new_zeros((1, *shape)) for key, shape in
                (("g", (42, 42)), ("b", (42, 8)), ("xx", (8, 8)))}
    return {key: value[None] for key, value in sufficient(x, d, y).items()}


def configs(k):
    strengths = (None, .01, .1, 1., 10.) if k else (None,)
    return [dict(strength=strength, mix=mix) for strength in strengths for mix in (0., .5, 1.)]


def score(state, task, ref, k, choice):
    return response.predict(state, task, ref, k, choice["strength"], choice["mix"],
                            "lag_prior", M.scores)[0].double()


class PortableFold(Fold):
    """Replace the original server paths with package inputs and fold receipts."""

    def __init__(self, args, frozen):
        self.dataset = args.dataset
        self.target = args.target
        self.alignment = "none"
        self.device = torch.device("cpu")
        self.sufficient = batched_moments
        self.moments = M
        self.temporal = N
        self.train = train
        self.score = score
        self.configs = configs
        self.schedule = schedule_for
        self.normalizer = norm
        self.identity = np.eye(8)
        raw, self.d = load_inputs(args.input_dir, self.dataset, args.input_verification)
        classes = self.d.shape[0]
        self.data = SimpleNamespace(d=self.d, raw=raw, classes=classes,
                                    indices=lambda p, k: indices(p, k, self.dataset))
        self.sources = [person for person in sorted(raw) if person != self.target]
        self.inner_roles = frozen["inner_roles"]
        assert self.target in raw and self.sources == frozen["source_ids"]
        self.people = {person: self.source_stats(person) for person in self.sources}


def main(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder = Path(__file__).resolve().parent / "acra_public"
    relative = Path(args.dataset) / f"t{args.target:02d}"
    receipt = folder / "results" / relative.with_suffix(".json")
    frozen = read_json(receipt)
    assert (frozen["status"], frozen["alignment"], frozen["dataset"], frozen["target"], tuple(frozen["seeds"])) == (
        "complete", "none", args.dataset, args.target, SEEDS)
    assert not args.output.exists(), f"Use a new output directory: {args.output}"
    fold = PortableFold(args, frozen)
    rows, arrays, bundles, choices, counts = fold.run()
    score_path = folder / "scores" / relative.with_suffix(".npz")
    assert digest(score_path) == frozen["scores_sha256"]
    original_rows = {row["key"]: row for row in frozen["rows"]}
    assert len(rows) == len(original_rows) == 24
    score_delta = 0.0
    label_changes = 0
    with np.load(score_path, allow_pickle=False) as expected:
        for row in rows:
            key = row["key"]
            original = original_rows[key]
            for field in ("y_true", "query_ids", "support_ids"):
                assert row[field] == original[field], (key, field)
            score_delta = max(score_delta, float(np.abs(arrays[key] - expected[key]).max()))
            label_changes += int(np.count_nonzero(np.asarray(row["y_pred"]) != original["y_pred"]))

    # Write the new fit even when cross-environment changes alter predictions.
    state_file = file_path(args.output, "checkpoints", args.dataset, args.target, "pt")
    new_scores = file_path(args.output, "scores", args.dataset, args.target, "npz")
    np.savez_compressed(new_scores, **arrays)
    torch.save(dict(bundles=bundles, grids=counts), state_file)
    parity = dict(choices_equal=choices == frozen["choices"], changed_predictions=label_changes,
                  max_abs_score_error=score_delta)
    result = dict(dataset=args.dataset, target=args.target, alignment="none", seeds=SEEDS,
                  train_steps=160, query_fit=False, status="complete", portable_refit=True,
                  rows=rows, choices=choices, source_ids=fold.sources, inner_roles=fold.inner_roles,
                  frozen_receipt_sha256=digest(receipt), parity=parity,
                  checkpoint_sha256=digest(state_file), scores_sha256=digest(new_scores))
    save_json(file_path(args.output, "results", args.dataset, args.target, "json"), result)
    print(parity)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("thielen", "cv100"), required=True)
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--input-verification", choices=("historical-file", "array-exact"), default="array-exact")
    parser.add_argument("--output", type=Path, required=True)
    with threadpool_limits(limits=1):
        main(parser.parse_args())
