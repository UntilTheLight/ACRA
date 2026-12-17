"""Load the verified public cohort and define strict whole-trial splits."""

import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocessing.verify_inputs import verify


SEEDS = (71, 172, 273)


def norm(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(-1, keepdims=True)
    return x / np.maximum(x.std(axis=(-1, -2), keepdims=True), 1e-12)


def cov(x):
    return np.einsum('nct,ndt->cd', x, x) / (len(x) * x.shape[-1])


def whitening(c):
    c = (c + c.T) / 2 + max(np.trace(c) / len(c) * .01, 1e-12) * np.eye(len(c))
    values, vectors = np.linalg.eigh(c)
    return (vectors / np.sqrt(np.maximum(values, 1e-12))) @ vectors.T


def sufficient(x, design, labels):
    f = design[labels].flatten(0, 1)
    v = x.transpose(1, 2).flatten(0, 1)
    return dict(g=f.T @ f / len(f), b=f.T @ v / len(f), xx=v.T @ v / len(f))


def indices(packet, k, dataset):
    block = packet['block']
    support = np.flatnonzero(block <= k)
    query = np.flatnonzero(block == 5 if dataset == 'thielen' else block >= 11)
    assert len(query) == 20 and not set(packet['trial_ids'][support]) & set(packet['trial_ids'][query])
    return support, query


def load_inputs(folder, dataset, verification='array-exact'):
    verify(folder, dataset, verification, require_complete=True)
    manifest = json.loads((folder / 'processed_manifest.json').read_text(encoding='utf-8'))
    design = torch.tensor(np.load(folder / 'design.npy', allow_pickle=False))
    raw = {}
    for row in manifest['subjects']:
        with np.load(folder / Path(row['file']).name, allow_pickle=False) as archive:
            raw[row['subject']] = {key: archive[key] for key in archive.files}
    return raw, design
