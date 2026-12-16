"""Verify frozen Castillos settings against the ten-session replay receipts."""

from collections import Counter
from pathlib import Path
import csv
import hashlib
import json


ROOT = Path(__file__).resolve().parents[4]
PUBLIC = ROOT / 'n3_weighted_source_training_20261105/snapshot/results/cv100'
ACQUISITION = ROOT / 'cv100_acquisition_20261128'
MANUSCRIPT_CSV = ROOT / 'tnsre_template_header_20261119/manuscript/data/source_selected_settings.csv'
OUTPUT = Path(__file__).with_name('frozen_castillos_settings.json')
ARMS = {'ACRA': ('archived_lag', 'ACRA'), 'ACRA-CF': ('weighted_ridge', 'Weighted_prior_ridge')}
LOCAL_STUDY = {
    'external_cn_leaveblock_20261204': range(1, 5),
    'external_cn_new_20261204': range(5, 8),
    'external_cn_new_20261205': range(8, 11),
}
SEEDS = (71, 172, 273)
FOLDS = range(1, 13)
BUDGETS = range(4)


def read_json(path):
    return json.loads(path.read_bytes())


def setting(entry):
    return (entry['strength'], entry['mix'])


def main():
    settings = {}
    public_hashes = {}
    for fold in FOLDS:
        path = PUBLIC / f't{fold:02d}.json'
        receipt = read_json(path)
        assert receipt['status'] == 'complete' and not receipt['smoke']
        assert receipt['target'] == fold and tuple(receipt['seeds']) == SEEDS
        assert all(receipt['audits'].values())
        public_hashes[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        for model, (public_arm, local_arm) in ARMS.items():
            for k in BUDGETS:
                settings[model, fold, k] = setting(receipt['choices'][f'{public_arm}_k{k}'])

    with MANUSCRIPT_CSV.open(newline='', encoding='utf-8') as f:
        rows = [row for row in csv.DictReader(f) if row['dataset'] == 'cv100']
    assert len(rows) == len(FOLDS) * len(BUDGETS)
    assert len({(row['subject'], row['k']) for row in rows}) == len(rows)
    for row in rows:
        strength = None if row['strength'] == 'disabled' else float(row['strength'])
        assert settings['ACRA', int(row['subject']), int(row['k'])] == (strength, float(row['residual_mix']))

    checked = Counter()
    for directory, sessions in LOCAL_STUDY.items():
        for session in sessions:
            for context in ('b01', 'b02', 'b03', 'b04_15'):
                for model, (_, local_arm) in ARMS.items():
                    path = ACQUISITION / directory / 'results' / f's{session}_{context}' / local_arm / 'EA'
                    for seed in SEEDS:
                        for fold in FOLDS:
                            receipt = read_json(path / f'seed{seed}' / f't{fold:02d}.json')
                            assert receipt['status'] == 'complete' and receipt['query_fit'] is False
                            assert (receipt['source_fold'], receipt['seed']) == (fold, seed)
                            assert set(receipt['choices']) == {str(k) for k in BUDGETS}
                            for k in BUDGETS:
                                assert setting(receipt['choices'][str(k)]) == settings[model, fold, k]
                            checked[model] += 1

    results = {
        'status': 'passed',
        'scope': 'Recorded source-setting agreement only; no refitting or causal attribution.',
        'counting_unit': 'One selection per Castillos outer source fold, variant, and budget. Shared across seeds and reused across all local sessions and contexts.',
        'source_folds_per_variant_budget': len(FOLDS),
        'ACRA_manuscript_csv_rows_checked': len(rows),
        'public_receipt_hashes': public_hashes,
        'local_receipts_checked': dict(checked),
        'joint_frequencies': {},
    }
    for model in ARMS:
        results['joint_frequencies'][model] = {}
        for k in BUDGETS:
            frequencies = Counter(settings[model, fold, k] for fold in FOLDS)
            results['joint_frequencies'][model][k] = [
                {'lambda': strength, 'mu': mix, 'folds': count}
                for (strength, mix), count in sorted(frequencies.items())
            ]
    OUTPUT.write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    print(OUTPUT)


if __name__ == '__main__':
    main()
