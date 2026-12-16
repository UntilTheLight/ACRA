"""Run the ACRA variants with the original nested roles and identity external EA."""

import os

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
from collections import defaultdict
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent
BASE = Path("/home/cn/chenneng")
WEIGHTED = BASE / "cvep_n3_weighted_source_training_20261105"
MODELS = {"archived_lag": "ACRA", "weighted_ridge": "ACRA-CF"}
SEEDS = (71, 172, 273)


def load_module(file, name):
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def read_json(file):
    return json.loads(file.read_text())


def save_json(file, data):
    temp = file.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(file)


class Fold:
    def __init__(self, dataset, target, alignment, device):
        self.dataset = dataset
        self.target = target
        self.alignment = alignment
        self.device = device
        weighted = load_module(WEIGHTED / "run.py", "archived_weighted_api")
        temporal = weighted.T
        self.sufficient = weighted.sufficient
        self.moments = weighted.M
        self.temporal = temporal.N
        self.train = temporal.R.R.train
        self.score = lambda st, task, ref, k, choice: weighted.N.score(
            st, task, ref, k, choice["strength"], choice["mix"], weighted.E, weighted.M
        )
        self.configs = weighted.N.configs
        self.schedule = weighted.schedule
        self.data = (
            weighted.U.Data("thielen") if dataset == "thielen" else
            weighted.load(BASE / "cvep_cv100_strict_20261029/dataset.py", "cv100_noea_input").N3Data(alignment="EA")
        )
        self.normalizer = self.data.C.norm
        self.identity = np.eye(8)
        self.d = self.data.d.to(device)
        self.sources = [s for s in self.data.ids if s != target]
        self.inner_roles = self.data.roles(target)["inner"]
        result = WEIGHTED / f"results/{dataset}/t{target:02d}.json"
        self.archived = read_json(result)
        assert self.archived["status"] == "complete" and not self.archived["smoke"] and all(self.archived["audits"].values())
        assert self.archived["inner_roles"] == self.inner_roles
        assert self.archived["role"] == {"train": self.sources, "held": [target], "target": target}
        assert (self.archived["data_sha256"], self.archived["codes_sha256"]) == (self.data.manifest_sha, self.data.codes_sha)
        self.archived_receipt_sha256 = digest(result)
        self.people = {
            person: self.source_stats(person) for person in self.sources
        }

    def spatial(self, x):
        return self.identity if self.alignment == "none" else self.data.C.whitening(self.data.C.covariance(x))

    def aligned(self, x, spatial):
        return torch.as_tensor(np.einsum("dc,nct->ndt", spatial, self.normalizer(x)).astype(np.float32), device=self.device)

    def source_stats(self, person):
        assert person in self.sources
        p = self.data.raw[person]
        early = 3 if self.dataset == "thielen" else 9
        mask = p["block"] <= early
        x = self.aligned(p["X"][mask], self.spatial(self.normalizer(p["X"][mask]))).cpu()
        labels = torch.as_tensor(p["y"][mask])
        design = self.data.d
        f, v = design[labels].flatten(0, 1), x.transpose(1, 2).flatten(0, 1)
        tasks = {}
        for k in (1, 3):
            s, q, ys, yq, _, _ = self.episode(person, k, None, torch.device("cpu"))
            g, b, _ = self.sufficient(s, design, ys).values()
            # The archived gradient fit computes XX via the unweighted episode code.
            xx = torch.einsum("nct,ndt->cd", s, s) / (len(s) * q.shape[-1])
            tasks[k] = dict(g=g[0], b=b[0], xx=xx, query=self.moments.stats(q, design),
                            pool=self.moments.stats(torch.cat([s, q]), design),
                            py=torch.cat([ys, yq]), qy=yq)
        return dict(g=f.T @ f / len(f), b=f.T @ v / len(f), tasks=tasks)

    def episode(self, person, k, w0, device):
        p = self.data.raw[person]
        s, q = self.data.indices(p, k)
        assert len(s) == self.data.classes * k and len(q) == 20 and not set(s) & set(q)
        w = self.spatial(self.normalizer(p["X"][s])) if k else w0
        assert w is not None
        xs = self.aligned(p["X"][s], w).to(device) if k else torch.empty(0, 8, self.d.shape[1], device=device)
        xq = self.aligned(p["X"][q], w).to(device)
        return xs, xq, torch.as_tensor(p["y"][s], device=device), torch.as_tensor(p["y"][q], device=device), s, q

    def geometry(self, ids):
        assert ids and set(ids) <= set(self.sources)
        w0 = self.identity if self.alignment == "none" else self.data.reference(ids)
        psds = []
        for person in ids:
            p = self.data.raw[person]
            pair = []
            for block in (1, 2):
                indexes = [np.flatnonzero((p["block"] == block) & (p["y"] == c)) for c in range(self.data.classes)]
                assert all(len(index) == 1 for index in indexes)
                x = self.normalizer(p["X"][np.concatenate(indexes)])
                pair.append(np.einsum("dc,nct->ndt", w0, x))
            psds.append(self.temporal.spectrum((pair[0] - pair[1]) / np.sqrt(2)).mean((0, 1)))
        rate = 512 if self.dataset == "thielen" else 500
        weights, _ = self.temporal.weights({"noise": np.mean(psds, axis=0)}, self.data.d.numpy(), rate)
        weight = torch.as_tensor(weights["noise"], device=self.device)
        dd = self.temporal.transform(self.d, weight, 1)
        reference = {}
        for person in ids:
            p = self.data.raw[person]
            ix = p["block"] <= 3
            x = self.aligned(p["X"][ix], self.spatial(self.normalizer(p["X"][ix])))
            y = torch.as_tensor(p["y"][ix], device=self.device)
            for name, value in self.sufficient(self.temporal.transform(x, weight, -1), dd, y).items():
                if name not in reference:
                    reference[name] = torch.zeros_like(value)
                reference[name] += value / len(ids)
        return w0, weight, dd, reference

    def task(self, person, k, geometry, training=False):
        w0, weight, dd, _ = geometry
        s, q, ys, yq, si, qi = self.episode(person, k, w0, self.device)
        s = self.temporal.transform(s, weight, -1) if k else s
        q = self.temporal.transform(q, weight, -1)
        t = self.sufficient(s, dd, ys)
        t["query"] = {key: value if key == "design" else value[None] for key, value in self.moments.stats(q, dd).items()}
        if training:
            assert person in self.sources and k in (1, 3)
            pool = self.sufficient(torch.cat([s, q]), dd, torch.cat([ys, yq]))
            query = self.sufficient(q, dd, yq)
            t["fit_g"] = .5 * (pool["g"][0] + query["g"][0])
            t["fit_b"] = .5 * (pool["b"][0] + query["b"][0])
        return t, yq, si, qi

    def fit(self, ids):
        geometry = self.geometry(ids)
        ridge_tasks = {(s, k): self.task(s, k, geometry, training=True)[0] for s in ids for k in (1, 3)}
        states = {}
        for seed in SEEDS:
            plan = self.schedule(ids, seed)
            moments = [ridge_tasks[s, k] for subjects, k in plan for s in subjects]
            g, b = [torch.stack([entry[key] for entry in moments]).mean(0) for key in ("fit_g", "fit_b")]
            eye = torch.eye(self.d.shape[-1], device=self.device)
            h = torch.linalg.solve(g + .1 * eye, b)
            states["weighted_ridge", seed] = dict(h=h, logw=torch.zeros(8, device=self.device),
                                                logp=torch.zeros(self.d.shape[-1], device=self.device))
            trained, _ = self.train(self.people, ids, "lag_meta", self.device, plan)
            states["archived_lag", seed] = {key: value.to(self.device) for key, value in trained[-1].items()}
        return geometry, states

    def run(self):
        counts = {(model, k): np.zeros((len(self.sources), len(SEEDS), len(self.configs(k))), dtype=np.int64)
                  for model in MODELS for k in range(4)}
        held_coverage = []
        for i, role in enumerate(self.inner_roles):
            ids, held = role["train"], role["held"]
            assert sorted(ids + held) == self.sources and not set(ids) & set(held)
            held_coverage.extend(held)
            geometry, states = self.fit(ids)
            with torch.no_grad():
                for person in held:
                    for k in range(4):
                        task, truth, _, _ = self.task(person, k, geometry)
                        for j, seed in enumerate(SEEDS):
                            for model in MODELS:
                                for n, choice in enumerate(self.configs(k)):
                                    pred = self.score(states[model, seed], task, geometry[3], k, choice).argmax(-1)
                                    counts[model, k][self.sources.index(person), j, n] = int((pred == truth).sum())
            print("inner", i, "complete", flush=True)
        assert sorted(held_coverage) == self.sources
        choices = {}
        for (model, k), grid in counts.items():
            total = grid.sum((0, 1))
            winner = int(total.argmax())
            choices[f"{model}_k{k}"] = dict(index=winner, **self.configs(k)[winner], correct=int(total[winner]))
        geometry, states = self.fit(self.sources)
        w0, weight, _, reference = geometry
        rows, arrays = [], {}
        with torch.no_grad():
            for k in range(4):
                task, truth, si, qi = self.task(self.target, k, geometry)
                packet = self.data.raw[self.target]
                alt = {**task, "query": {key: v.clone() for key, v in task["query"].items()}}
                alt["query"]["cross"][:, 1:] *= 7
                alt["query"]["cov"][:, 1:] *= 49
                for model in MODELS:
                    ch = choices[f"{model}_k{k}"]
                    for seed in SEEDS:
                        key = f"{seed}_{model}_selected_k{k}"
                        score = self.score(states[model, seed], task, reference, k, ch)
                        other = self.score(states[model, seed], alt, reference, k, ch)
                        torch.testing.assert_close(score[0], other[0], atol=0, rtol=0)
                        assert torch.isfinite(score).all()
                        arrays[key] = score.cpu().numpy()
                        rows.append(dict(key=key, method=model, arm="selected", seed=seed, k=k,
                                         support_ids=packet["trial_ids"][si].tolist(), query_ids=packet["trial_ids"][qi].tolist(),
                                         y_true=truth.tolist(), y_pred=score.argmax(-1).tolist(), **ch))
        bundles = {
            display: dict(format="acra_single_A_v1", dataset=self.dataset, target=self.target,
                          alignment=self.alignment, design=self.data.d.cpu(), weight=weight.cpu().numpy(),
                          source_ea=w0, reference={key: value.cpu() for key, value in reference.items()},
                          states={str(seed): {key: value.cpu() for key, value in states[model, seed].items()} for seed in SEEDS},
                          choices={str(k): choices[f"{model}_k{k}"] for k in range(4)}, source_ids=self.sources,
                          preprocessing_included=False)
            for model, display in MODELS.items()
        }
        return rows, arrays, bundles, choices, counts


def file_path(output, subdir, dataset, target, suffix):
    place = output / subdir / dataset
    place.mkdir(parents=True, exist_ok=True)
    return place / f"t{target:02d}.{suffix}"


def main(args):
    started = time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.alignment == "none":
        plan_path = ROOT / "frozen_acra.json"
        plan = read_json(plan_path)
        for relative, checksum in plan["files"].items():
            assert digest(ROOT / relative) == checksum
    else:
        plan_path = None
    fold = Fold(args.dataset, args.target, args.alignment, torch.device(args.device))
    receipt = file_path(args.output, "results", args.dataset, args.target, "json")
    assert not receipt.exists()
    rows, arrays, bundles, choices, counts = fold.run()
    parity = None
    if args.alignment == "EA":
        expected = WEIGHTED / f"scores/{args.dataset}/t{args.target:02d}.npz"
        assert digest(expected) == fold.archived["scores_sha256"]
        with np.load(expected) as archive:
            max_error = 0.0
            assert all(choice == fold.archived["choices"][key] for key, choice in choices.items())
            for key, score in arrays.items():
                origin = archive[key]
                np.testing.assert_allclose(score, origin, atol=3e-4, rtol=3e-4)
                np.testing.assert_array_equal(score.argmax(-1), origin.argmax(-1))
                max_error = max(max_error, float(np.abs(score - origin).max()))
        parity = dict(all_choices_and_predictions_equal=True, max_score_error=max_error)
    score_file = file_path(args.output, "scores", args.dataset, args.target, "npz")
    state_file = file_path(args.output, "checkpoints", args.dataset, args.target, "pt")
    np.savez_compressed(score_file, **arrays)
    torch.save(dict(bundles=bundles, grids=counts), state_file)
    save_json(receipt, dict(status="complete", dataset=args.dataset, target=args.target, alignment=args.alignment,
                            seeds=SEEDS, exact_ea_parity=parity, rows=rows, choices=choices,
                            source_ids=fold.sources, inner_roles=fold.inner_roles,
                            data_sha256=fold.data.manifest_sha, codes_sha256=fold.data.codes_sha,
                            source_plan_sha256=digest(plan_path) if plan_path else None,
                            archived_ea_receipt_sha256=fold.archived_receipt_sha256,
                            checkpoint_sha256=digest(state_file), scores_sha256=digest(score_file),
                            query_fit=False, train_steps=160, query_batch_isolation=True,
                            seconds=round(time.monotonic()-started, 2)))
    print("complete", args.dataset, args.target, parity, time.monotonic()-started, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("thielen", "cv100"), required=True)
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--alignment", choices=("none", "EA"), required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    with threadpool_limits(limits=1):
        main(parser.parse_args())
