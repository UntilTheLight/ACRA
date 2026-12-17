"""Refit ACRA and ACRA-CF under the source-nested public LOSO protocol."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import metric_ops as M
import spectral as N
from protocol import SEEDS, cov, indices, load_inputs, norm, sufficient, whitening
from response_model import predict
from source_fit import schedule_for, train


MODELS = {"archived_lag": "ACRA", "weighted_ridge": "ACRA-CF"}


def batched_moments(x, design, labels):
    if not len(x):
        return {key: design.new_zeros(shape) for key, shape in
                (("g", (1, 42, 42)), ("b", (1, 42, 8)), ("xx", (1, 8, 8)))}
    return {key: value[None] for key, value in sufficient(x, design, labels).items()}


def configs(k):
    return [
        dict(strength=strength, mix=mix)
        for strength in ((None, .01, .1, 1., 10.) if k else (None,))
        for mix in (0., .5, 1.)
    ]


def score(state, task, reference, k, choice):
    return predict(state, task, reference, k, choice["strength"], choice["mix"],
                   "lag_prior", M.scores)[0].double()


class Fold:
    def __init__(self, args, raw, design):
        self.dataset = args.dataset
        self.target = args.target
        self.alignment = args.alignment
        self.device = torch.device(args.device)
        self.sufficient = batched_moments
        self.moments = M
        self.temporal = N
        self.train = train
        self.score = score
        self.configs = configs
        self.schedule = schedule_for
        self.normalizer = norm
        self.identity = np.eye(8)
        self.d = design.to(self.device)
        self.data = SimpleNamespace(
            d=design, raw=raw, classes=len(design),
            indices=lambda pack, k: indices(pack, k, self.dataset),
        )
        self.sources = [person for person in sorted(raw) if person != self.target]
        held_groups = [group.tolist() for group in np.array_split(self.sources, 5)]
        self.inner_roles = [
            dict(held=held, train=[person for person in self.sources if person not in held])
            for held in held_groups
        ]
        self.people = {person: self.source_stats(person) for person in self.sources}

    def source_reference(self, ids):
        early = 3 if self.dataset == "thielen" else 9
        return whitening(np.mean([
            cov(norm(self.data.raw[person]["X"][self.data.raw[person]["block"] <= early]))
            for person in ids
        ], axis=0))

    def spatial(self, x):
        return self.identity if self.alignment == "none" else whitening(cov(x))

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
        w0 = self.identity if self.alignment == "none" else self.source_reference(ids)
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
        rows = []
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
                        rows.append(dict(key=key, method=model, arm="selected", seed=seed, k=k,
                                         support_ids=packet["trial_ids"][si].tolist(), query_ids=packet["trial_ids"][qi].tolist(),
                                         y_true=truth.tolist(), y_pred=score.argmax(-1).tolist(),
                                         scores=score.cpu().tolist(), **ch))
        bundles = {
            display: dict(format="acra_single_A_v1", dataset=self.dataset, target=self.target,
                          alignment=self.alignment, design=self.data.d.cpu(), weight=weight.cpu().numpy(),
                          source_ea=w0, reference={key: value.cpu() for key, value in reference.items()},
                          states={str(seed): {key: value.cpu() for key, value in states[model, seed].items()} for seed in SEEDS},
                          choices={str(k): choices[f"{model}_k{k}"] for k in range(4)}, source_ids=self.sources,
                          preprocessing_included=False)
            for model, display in MODELS.items()
        }
        return rows, bundles, choices, counts

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("thielen", "cv100"), required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--input-verification", choices=("historical-file", "array-exact"), default="array-exact")
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--alignment", choices=("EA", "none"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"Use a new fold output directory: {args.output_dir}")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        raw, design = load_inputs(args.input_dir, args.dataset, args.input_verification)
        if args.target not in raw:
            parser.error(f"Target {args.target} is outside the verified cohort")
        fold = Fold(args, raw, design)
        rows, bundles, choices, grids = fold.run()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.save(dict(bundles=bundles, grids=grids), args.output_dir / "state.pt")
    result = dict(status="complete", dataset=args.dataset, target=args.target, alignment=args.alignment,
                  seeds=SEEDS, train_steps=160, source_ids=fold.sources, inner_roles=fold.inner_roles,
                  query_fit=False, query_batch_isolation=True, choices=choices, rows=rows)
    temporary = args.output_dir / "result.json.tmp"
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output_dir / "result.json")
    print(f"Saved {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
