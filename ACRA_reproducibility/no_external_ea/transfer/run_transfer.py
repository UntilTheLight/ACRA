"""Run the fixed public TransferLCMV arm with the archived trial roles."""

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits


WORK = Path(__file__).resolve().parent
ARCHIVE = Path('/home/cn/chenneng/cvep_n3_public_beamformer_20261105')
METHOD = 'public_transfer_lcmv_tau4'


def archived_api():
    spec = importlib.util.spec_from_file_location('archived_transfer_api', ARCHIVE / 'api.py')
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    return api


def public_covariance_action(public, x, filters):
    vector = public.vec(x)
    centered = vector - vector.mean(axis=0)
    shrink, mu = public.lw_params(centered)
    return (1 - shrink) / len(centered) * (filters @ centered.T) @ centered + shrink * mu * filters


def source_statistics(public, data, dataset, aligned):
    guard = 4 if dataset == 'thielen' else 10
    statistics = {}
    for person in data.ids:
        trial = data.raw[person]
        use = trial['block'] != guard
        labels = trial['y'][use]
        if aligned:
            # These immutable aligned arrays survived the covariance-cache cleanup.
            with np.load(ARCHIVE / 'cache' / dataset / f's{person:02d}_source.npz') as saved:
                np.testing.assert_array_equal(saved['y'], labels)
                np.testing.assert_array_equal(saved['trial_ids'], trial['trial_ids'][use])
                eeg = saved['X'].astype('float64')
        else:
            eeg = data.C.norm(trial['X'][use]).astype('float32').astype('float64')
        assert len(labels) == (80 if dataset == 'thielen' else 56)
        statistics[person] = public.SubjectStats(eeg, labels, np.arange(data.classes))
        print('SOURCE_READY', dataset, person, flush=True)
    return statistics


def evaluate(public, data, dataset, source, target, out, aligned, save_local_source):
    started = time.monotonic()
    receipt = json.loads((ARCHIVE / 'results' / dataset / f't{target:02d}.json').read_text())
    assert receipt['status'] == 'complete' and not receipt['smoke'] and all(receipt['audits'].values())
    assert receipt['data_sha256'] == data.manifest_sha and receipt['codes_sha256'] == data.codes_sha
    role = data.roles(target)
    sources = [person for person in data.ids if person != target]
    assert sources == receipt['role']['train'] and receipt['role']['held'] == [target]
    assert role['inner'] == receipt['inner_roles']
    class_means = np.mean([source[person].means for person in sources], axis=0)
    # Preserve the original sequential float32 reduction.
    covariance = source[sources[0]].cov.copy()
    for person in sources[1:]:
        covariance += source[person].cov
    covariance /= len(sources)
    previous = {row['k']: row for row in receipt['rows'] if row['method'] == METHOD}
    assert set(previous) == set(range(4))
    trial = data.raw[target]
    aligned_source_reference = data.reference(sources) if aligned else None
    rows, arrays = [], {}
    identity = np.eye(8)
    for k in range(4):
        support, query = data.indices(trial, k)
        support_ids = trial['trial_ids'][support].tolist()
        query_ids = trial['trial_ids'][query].tolist()
        truth = trial['y'][query].tolist()
        assert len(support) == k * data.classes and len(query) == 20
        assert not set(support_ids) & set(query_ids)
        assert support_ids == previous[k]['support_ids']
        assert query_ids == previous[k]['query_ids'] and truth == previous[k]['y_true']
        y = trial['y'][support]
        if aligned:
            x, ya, q, si, qi = data.C.episode(trial, k, None if k else aligned_source_reference)
            np.testing.assert_array_equal(y, ya)
            np.testing.assert_array_equal(support, si)
            np.testing.assert_array_equal(query, qi)
            x, q = x.astype('float64'), q.astype('float64')
        else:
            shape = trial['X'].shape[1:]
            x = data.C.norm(trial['X'][support]).astype('float32').astype('float64') if k else np.empty((0, *shape))
            q = data.C.norm(trial['X'][query]).astype('float32').astype('float64')
        decoder = public.TransferLCMV(np.arange(data.classes), class_means, covariance, tau=4.0)
        decoder.fit(x, y, identity)
        scores = decoder.decision_function(q)
        assert scores.shape == (20, data.classes) and np.isfinite(scores).all()
        np.testing.assert_allclose(decoder.decision_function(q[:1]), scores[:1], atol=2e-10, rtol=2e-10)
        filters = decoder.W_
        patterns = class_means.copy()
        if k:
            means = np.stack([public.vec(x[y == label]).mean(0) for label in range(data.classes)])
            patterns = (k * means + 4 * patterns) / (k + 4)
            action = 4 / (k + 4) * (filters @ covariance) + k / (k + 4) * public_covariance_action(public, x, filters)
        else:
            action = filters @ covariance
        np.testing.assert_allclose(np.einsum('cd,cd->c', filters, patterns), 1, atol=1e-5, rtol=1e-5)
        proportional = np.einsum('cd,cd->c', action, patterns) / np.einsum('cd,cd->c', patterns, patterns)
        normal_error = float(np.linalg.norm(action - proportional[:, None] * patterns) / np.linalg.norm(action))
        assert normal_error < 2e-5, normal_error
        key = f'{METHOD}_k{k}'
        row = dict(key=key, method=METHOD, alignment='EA' if aligned else 'none', k=k, subject=target,
                   y_true=truth, y_pred=scores.argmax(1).tolist(), support_ids=support_ids, query_ids=query_ids,
                   normal_equation_relative_error=normal_error)
        if aligned:
            with np.load(ARCHIVE / 'scores' / dataset / f't{target:02d}.npz') as old:
                expected = old[key]
                np.testing.assert_allclose(scores, expected, atol=2e-7, rtol=2e-7)
                np.testing.assert_array_equal(row['y_pred'], previous[k]['y_pred'])
                row['archived_score_max_abs_error'] = float(abs(scores - expected).max())
        rows.append(row)
        arrays[key] = scores
        print('FOLD_BUDGET_COMPLETE', dataset, target, k, round(time.monotonic() - started, 1), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    if save_local_source:
        assert dataset == 'cv100' and not aligned
        source_dir = out / 'source_moments'
        source_dir.mkdir(exist_ok=True)
        path = source_dir / f't{target:02d}.npz'
        tmp = path.with_suffix('.tmp.npz')
        np.savez(tmp, covariance=covariance, means=class_means, source_ids=np.asarray(sources))
        tmp.replace(path)
    score_path = out / f't{target:02d}.npz'
    np.savez_compressed(score_path, **arrays)
    result = dict(status='complete', dataset=dataset, target=target, role=receipt['role'], inner_roles=role['inner'],
                  data_sha256=data.manifest_sha, codes_sha256=data.codes_sha, rows=rows, scores_sha256=archived_api().sha(score_path),
                  alignment='EA' if aligned else 'none', tau=4, no_query_fit=True,
                  seconds=time.monotonic() - started, backend='numpy-float64')
    tmp = out / f't{target:02d}.tmp'
    tmp.write_text(json.dumps(result, indent=2), encoding='utf8')
    tmp.replace(tmp.with_suffix('.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('thielen', 'cv100'), required=True)
    parser.add_argument('--aligned-parity', action='store_true')
    parser.add_argument('--target', type=int, nargs='+')
    parser.add_argument('--save-local-source', action='store_true')
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()
    api = archived_api()
    api.verify()
    public = api.public()
    data = api.dataset(args.dataset)
    subdir = 'ea_parity' if args.aligned_parity else 'results'
    out = WORK / subdir / args.dataset
    targets = args.target or ([1] if args.aligned_parity else data.ids)
    targets = [target for target in targets if not (out / f't{target:02d}.json').exists()]
    if not targets:
        return
    with threadpool_limits(limits=args.threads):
        sources = source_statistics(public, data, args.dataset, args.aligned_parity)
        for target in targets:
            assert target in data.ids
            evaluate(public, data, args.dataset, sources, target, out, args.aligned_parity, args.save_local_source)
    print('COMPLETE', args.dataset, subdir, len(targets), flush=True)


if __name__ == '__main__':
    main()
