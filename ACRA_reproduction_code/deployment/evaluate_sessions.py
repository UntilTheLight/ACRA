"""Evaluate preprocessed CVEP100-style sessions using frozen public fits."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from decoder import Decoder, load_bundle


BUDGETS = range(4)
MODELS = ('ACRA', 'ACRA-CF')
SEEDS = (71, 172, 273)
FOLDS = range(1, 13)


def read_session(path):
    with np.load(path, allow_pickle=False) as source:
        x, y, block = (source[key] for key in ('X', 'y', 'block'))
    if x.shape != (60, 8, 1100) or not np.isfinite(x).all():
        raise ValueError(f'{path}: expected finite EEG with shape (60, 8, 1100)')
    if y.shape != (60,) or block.shape != (60,) or y.dtype.kind not in 'iu' or block.dtype.kind not in 'iu':
        raise ValueError(f'{path}: expected integer y and block arrays of length 60')
    if not np.array_equal(np.unique(block), np.arange(1, 16)):
        raise ValueError(f'{path}: expected blocks 1 through 15')
    for held in range(1, 16):
        if not np.array_equal(np.sort(y[block == held]), np.arange(4)):
            raise ValueError(f'{path}: expected one trial per class in block {held}')
    return x, y.astype(np.int64, copy=False), block


def predict_session(bundle, seed, k, x, y, block, device):
    prediction = np.empty_like(y)
    fits = {}
    for held in range(1, 16):
        chosen = tuple(one for one in range(1, 16) if one != held)[:k]
        if chosen not in fits:
            mask = np.isin(block, chosen)
            fits[chosen] = Decoder(bundle, seed, k, device).fit(x[mask] if k else None, y[mask] if k else None)
        query = block == held
        prediction[query] = fits[chosen].predict(x[query])
    return prediction


def metrics(truth, prediction):
    counts = np.bincount(4 * truth + prediction, minlength=16).reshape(4, 4)
    totals = counts.sum(axis=0) + counts.sum(axis=1)
    return np.array([100 * (truth == prediction).mean(), 100 * np.mean(2 * counts.diagonal() / totals)])


def summarize(args):
    torch.set_num_threads(1)
    sessions = {str(path.resolve()): read_session(path) for path in args.sessions}
    if len(sessions) != len(args.sessions):
        raise ValueError('Each input session must be unique')
    state_paths = sorted(args.state_dir.glob('*/state.pt'))
    if len(state_paths) != len(FOLDS):
        raise ValueError('Expected 12 state files under the specified public CVEP100 alignment directory')
    records = []
    for model in MODELS:
        fold_metrics = {name: [] for name in sessions}
        targets = set()
        for path in state_paths:
            bundle = load_bundle(path, model)
            target = bundle['target']
            if (target not in FOLDS or target in targets or bundle['dataset'] != 'cv100'
                    or bundle['alignment'] != args.alignment
                    or list(bundle['source_ids']) != [person for person in FOLDS if person != target]
                    or set(bundle['states']) != {str(seed) for seed in SEEDS}):
                raise ValueError(f'Unexpected public fit or fold identity: {path}')
            targets.add(target)
            for name, (x, y, block) in sessions.items():
                fold_metrics[name].append([
                    np.mean([metrics(y, predict_session(bundle, seed, k, x, y, block, args.device))
                             for seed in SEEDS], axis=0)
                    for k in BUDGETS
                ])
        for name, values in fold_metrics.items():
            for k, (accuracy, macro_f1) in enumerate(np.mean(values, axis=0)):
                records.append(dict(session=name, model=model, alignment=args.alignment, k=k,
                                    accuracy=accuracy, macro_f1=macro_f1))
    summary = []
    for model in MODELS:
        for k in BUDGETS:
            rows = [row for row in records if row['model'] == model and row['k'] == k]
            row = dict(model=model, alignment=args.alignment, k=k, sessions=len(rows))
            for metric in ('accuracy', 'macro_f1'):
                values = [item[metric] for item in rows]
                row[metric] = float(np.mean(values))
                row[f'{metric}_session_sd'] = float(np.std(values, ddof=1)) if len(rows) > 1 else None
            summary.append(row)
    return dict(per_session=records, summary=summary, query_fit=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sessions', type=Path, nargs='+', required=True)
    parser.add_argument('--state-dir', type=Path, required=True)
    parser.add_argument('--alignment', choices=('EA', 'none'), required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'Output already exists: {args.output}')
    report = summarize(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)
    print(f'Saved {args.output}')


if __name__ == '__main__':
    main()
