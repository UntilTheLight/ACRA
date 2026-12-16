"""Check all public TransferLCMV folds and export cohort summaries."""

import csv
import json
import math
import statistics
from hashlib import sha256
from pathlib import Path

import numpy as np


WORK = Path(__file__).resolve().parent
METHOD = 'public_transfer_lcmv_tau4'
LABEL = 'Public third-party TransferLCMV'
COHORTS = {'thielen': (30, 20, 4.2), 'cv100': (12, 4, 2.2)}


def macro_f1(y_true, y_pred, classes):
    confusion = np.zeros((classes, classes), dtype=int)
    np.add.at(confusion, (y_true, y_pred), 1)
    true_pos = confusion.diagonal()
    denominator = confusion.sum(axis=0) + confusion.sum(axis=1)
    fractions = np.divide(2 * true_pos, denominator, out=np.zeros(classes), where=denominator != 0)
    return float(fractions.mean() * 100)


def itr(score, classes, seconds):
    q = score / 100
    if q <= 1 / classes:
        return 0.0
    if q == 1:
        return 60 / seconds * math.log2(classes)
    return 60 / seconds * (math.log2(classes) + q * math.log2(q) + (1 - q) * math.log2((1 - q) / (classes - 1)))


def export_csv(path, rows):
    with path.open('w', encoding='utf8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    participants, summary, checks = [], [], {}
    for dataset, (count, classes, seconds) in COHORTS.items():
        results = WORK / 'results' / dataset
        cohort = []
        parity = json.loads((WORK / 'ea_parity' / dataset / 't01.json').read_text())
        assert parity['alignment'] == 'EA' and parity['target'] == 1 and parity['status'] == 'complete'
        parity_error = max(row['archived_score_max_abs_error'] for row in parity['rows'])
        max_normal = 0.0
        for target in range(1, count + 1):
            path = results / f't{target:02d}.json'
            doc = json.loads(path.read_text(encoding='utf8'))
            score_file = path.with_suffix('.npz')
            assert sha256(score_file.read_bytes()).hexdigest() == doc['scores_sha256']
            assert doc['status'] == 'complete' and doc['target'] == target and doc['alignment'] == 'none'
            assert doc['dataset'] == dataset and doc['no_query_fit'] and doc['tau'] == 4
            sources = set(range(1, count + 1)) - {target}
            assert doc['role']['held'] == [target] and set(doc['role']['train']) == sources
            assert {p for part in doc['inner_roles'] for p in part['held']} == sources
            assert all(set(part['train']) == sources - set(part['held']) for part in doc['inner_roles'])
            rows = {row['k']: row for row in doc['rows']}
            assert set(rows) == set(range(4))
            with np.load(score_file) as arrays:
                for k, row in rows.items():
                    assert row['method'] == METHOD and row['subject'] == target and row['alignment'] == 'none'
                    assert len(row['query_ids']) == len(set(row['query_ids'])) == 20
                    assert row['query_ids'] == rows[0]['query_ids'] and row['y_true'] == rows[0]['y_true']
                    assert len(set(row['support_ids'])) == k * classes
                    assert not set(row['query_ids']) & set(row['support_ids'])
                    y_true, y_pred = np.asarray(row['y_true']), np.asarray(row['y_pred'])
                    scores = arrays[row['key']]
                    assert scores.shape == (20, classes) and np.isfinite(scores).all()
                    np.testing.assert_array_equal(scores.argmax(axis=1), y_pred)
                    accuracy = (y_true == y_pred).mean().item() * 100
                    max_normal = max(max_normal, row['normal_equation_relative_error'])
                    cohort.append(dict(dataset=dataset, model=LABEL, alignment='none', subject=target, k=k,
                                       accuracy=accuracy, macro_f1=macro_f1(y_true, y_pred, classes),
                                       itr=itr(accuracy, classes, seconds)))
        for k in range(4):
            group = [row for row in cohort if row['k'] == k]
            assert len(group) == count
            metrics = {}
            for key in ('accuracy', 'macro_f1', 'itr'):
                values = [row[key] for row in group]
                metrics[f'{key}_mean'] = statistics.mean(values)
                metrics[f'{key}_sd'] = statistics.stdev(values)
            summary.append(dict(dataset=dataset, model=LABEL, alignment='none', k=k, subjects=count, seeds=1, **metrics))
        participants.extend(cohort)
        checks[dataset] = dict(folds=count, score_groups=count * 4, ea_parity_max_abs_error=parity_error,
                               noea_max_normal_equation_relative_error=max_normal)
    export_csv(WORK / 'summary.csv', summary)
    export_csv(WORK / 'participants.csv', participants)
    (WORK / 'verification.json').write_text(json.dumps(checks, indent=2) + '\n', encoding='utf8')
    for row in summary:
        print(row['dataset'], row['k'], f"{row['accuracy_mean']:.2f} ± {row['accuracy_sd']:.2f}", flush=True)


if __name__ == '__main__':
    main()
