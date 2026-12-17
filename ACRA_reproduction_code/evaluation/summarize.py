"""Validate a complete public LOSO run and summarize participant-level metrics."""

import argparse
from collections import defaultdict
from itertools import product
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reproduction_inputs import label_arrays


SEEDS = (71, 172, 273)
BUDGETS = range(4)
MODELS = {'archived_lag': 'ACRA', 'weighted_ridge': 'ACRA-CF'}
DATASETS = {'thielen': (30, 20, 4.2, 5), 'cv100': (12, 4, 2.2, 11)}
METRICS = ('accuracy', 'macro_f1', 'itr_bit_per_min')


def metrics(truth, prediction, classes, seconds):
    matrix = np.bincount(classes * truth + prediction, minlength=classes ** 2).reshape(classes, classes)
    counts = matrix.sum(0) + matrix.sum(1)
    macro_f1 = np.divide(2 * matrix.diagonal(), counts, out=np.zeros(classes), where=counts != 0).mean()
    accuracy = float(np.mean(truth == prediction))
    bits = 0.0
    if accuracy > 1 / classes:
        bits = math.log2(classes)
        if accuracy < 1:
            miss = 1 - accuracy
            bits += accuracy * math.log2(accuracy) + miss * math.log2(miss / (classes - 1))
    return np.array([100 * accuracy, 100 * macro_f1, 60 * bits / seconds])


def validate_fold(path, dataset, alignment, target, labels):
    size, classes, seconds, query_start = DATASETS[dataset]
    fold = json.loads(path.read_text(encoding='utf-8'))
    if (fold['status'], fold['dataset'], fold['alignment'], fold['target'], fold['seeds'], fold['query_fit']) != (
            'complete', dataset, alignment, target, list(SEEDS), False):
        raise ValueError(f'{path}: fold identity, completion or fit role mismatch')
    sources = [person for person in range(1, size + 1) if person != target]
    expected_roles = [
        dict(held=held, train=[person for person in sources if person not in held])
        for held in (group.tolist() for group in np.array_split(sources, 5))
    ]
    if fold['source_ids'] != sources or fold['inner_roles'] != expected_roles:
        raise ValueError(f'{path}: unexpected source partition')

    truth, blocks, ids = (labels[f's{target}_{key}'] for key in ('y', 'block', 'trial_ids'))
    query = blocks >= query_start
    query_truth, query_ids = truth[query], ids[query].tolist()
    expected_rows = set(product(MODELS, SEEDS, BUDGETS))
    measurements = defaultdict(list)
    for row in fold['rows']:
        method, seed, k = key = (row['method'], row['seed'], row['k'])
        if key not in expected_rows or row['arm'] != 'selected':
            raise ValueError(f'{path}: duplicate or unexpected record {key}')
        expected_rows.remove(key)
        support_ids = ids[blocks <= k].tolist()
        if (row['support_ids'] != support_ids or row['query_ids'] != query_ids
                or row['y_true'] != query_truth.tolist() or set(support_ids) & set(query_ids)):
            raise ValueError(f'{path}: incorrect Support, Query or label assignment for {key}')
        choice = fold['choices'][f'{method}_k{k}']
        if any(row[field] != value for field, value in choice.items()):
            raise ValueError(f'{path}: inconsistent source-selected setting for {key}')
        scores = np.asarray(row['scores'])
        if scores.shape != (len(query_truth), classes) or not np.isfinite(scores).all():
            raise ValueError(f'{path}: invalid scores for {key}')
        prediction = scores.argmax(1)
        if row['y_pred'] != prediction.tolist():
            raise ValueError(f'{path}: scores and predictions disagree for {key}')
        measurements[method, k].append(metrics(query_truth, prediction, classes, seconds))
    if expected_rows:
        raise ValueError(f'{path}: missing prediction groups {sorted(expected_rows)}')
    return measurements


def summarize(run_dir, dataset, alignments):
    size, _, seconds, _ = DATASETS[dataset]
    labels = label_arrays(dataset)
    expected = {Path(f't{subject:02d}/result.json') for subject in range(1, size + 1)}
    per_subject = []
    per_cohort = []
    for alignment in alignments:
        directory = run_dir / alignment
        paths = {file.relative_to(directory) for file in directory.glob('*/result.json')}
        if paths != expected:
            raise ValueError(f'{directory}: missing {sorted(expected - paths)}, unexpected {sorted(paths - expected)}')
        cohort = defaultdict(list)
        for target in range(1, size + 1):
            path = directory / f't{target:02d}' / 'result.json'
            measurements = validate_fold(path, dataset, alignment, target, labels)
            for (method, k), seed_metrics in measurements.items():
                means = np.mean(seed_metrics, axis=0)
                cohort[method, k].append(means)
                per_subject.append(dict(subject=target, model=MODELS[method], alignment=alignment, k=k,
                                        **dict(zip(METRICS, means))))
        for (method, k), records in sorted(cohort.items()):
            row = dict(model=MODELS[method], alignment=alignment, k=k, subjects=len(records))
            for key, mean, deviation in zip(METRICS, np.mean(records, axis=0), np.std(records, axis=0, ddof=1)):
                row[key] = float(mean)
                row[f'{key}_subject_sd'] = float(deviation)
            per_cohort.append(row)
    return dict(dataset=dataset, stimulus_seconds=seconds, per_subject=per_subject, summary=per_cohort)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--run-dir', type=Path, required=True, help='Dataset run directory containing EA/ and/or none/')
    parser.add_argument('--alignment', choices=('EA', 'none'), nargs='+', default=('EA', 'none'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.alignment)) != len(args.alignment):
        parser.error('Alignment values must be unique')
    if args.output.exists():
        parser.error(f'Output already exists: {args.output}')
    result = summarize(args.run_dir, args.dataset, args.alignment)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2)
    print(f'Saved {args.output}')


if __name__ == '__main__':
    main()
