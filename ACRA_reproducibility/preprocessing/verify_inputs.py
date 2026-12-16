"""Verify historical NPZ bytes or explicitly verify exact decompressed arrays.

The array path is an explicit alternative, never a relaxed numerical tolerance.
Both paths bind the delivered design and official labels, blocks and trial IDs.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
PACKAGE=Path(__file__).resolve().parents[1]

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def array_record(a):
    a=np.asarray(a)
    if a.dtype.hasobject: raise ValueError('Object arrays are forbidden')
    return dict(dtype=a.dtype.str,shape=list(a.shape),sha256=hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest())
def verify(folder,dataset,mode='historical-file',require_complete=True):
    folder=Path(folder)
    ref_path=PACKAGE/'preprocessing/array_reference.json';ref=json.loads(ref_path.read_text())['datasets'][dataset]
    delivered=PACKAGE/'inputs'/dataset/'processed_manifest.json'
    if sha(delivered)!=ref['historical_manifest_sha256']: raise ValueError('Bundled historical manifest identity mismatch')
    if sha(folder/'processed_manifest.json')!=ref['historical_manifest_sha256']: raise ValueError('Input historical manifest must be the unchanged delivered manifest')
    if sha(folder/'design.npy')!=ref['design_sha256']: raise ValueError('Design identity mismatch')
    manifest=json.loads(delivered.read_text());byid={r['subject']:r for r in ref['subjects']}
    with np.load(PACKAGE/'inputs'/dataset/'labels.npz',allow_pickle=False) as z: labels={k:z[k] for k in z.files}
    checked=[];missing=[]
    for row in manifest['subjects']:
        sid=row['subject'];p=folder/Path(row['file']).name
        if not p.exists(): missing.append(sid);continue
        file_hash=sha(p)
        if mode=='historical-file' and file_hash!=row['sha256']: raise ValueError(f'Historical file SHA256 mismatch: {p}; regenerated NPZs require explicit array-exact mode')
        if mode not in ('historical-file','array-exact'):raise ValueError(mode)
        with np.load(p,allow_pickle=False) as z:
            arrays={key:z[key] for key in z.files}
        expected=byid[sid]['arrays']
        if set(arrays)!=set(expected): raise ValueError(f'Array key set differs: {p}')
        for key,value in arrays.items():
            if array_record(value)!=expected[key]:raise ValueError(f'Exact canonical array identity failed: {p}::{key}')
        for key in ('y','block','trial_ids'):
            if not np.array_equal(arrays[key],labels[f's{sid}_{key}']):raise ValueError(f'Official {key} differs: {p}')
        shape=(100,8,2150) if dataset=='thielen' else (60,8,1100)
        if arrays['X'].shape!=shape or not np.isfinite(arrays['X']).all():raise ValueError(f'EEG dimensions/finite check: {p}')
        for block in np.unique(arrays['block']):
            if sorted(arrays['y'][arrays['block']==block].tolist())!=list(range(20 if dataset=='thielen' else 4)):raise ValueError(f'Official per-block class balance failed: {p}')
        checked.append(dict(subject=sid,file_sha256=file_hash,historical_file_identical=file_hash==row['sha256'],arrays_exact=True))
    if not checked:raise ValueError('No participant inputs found')
    if missing and require_complete:raise ValueError(f'Incomplete cohort, missing {missing}')
    return dict(status='verified',dataset=dataset,verification_mode=mode,full_cohort=not missing,subjects=checked,missing_subjects=missing,array_reference_sha256=sha(ref_path),design_sha256=sha(folder/'design.npy'),historical_manifest_sha256=sha(delivered),tolerance='none: exact dtype, shape and array bytes',performance_retraining=False)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',choices=['thielen','cv100'],required=True);p.add_argument('--input-dir',type=Path,required=True);p.add_argument('--mode',choices=['historical-file','array-exact'],default='historical-file');p.add_argument('--allow-partial',action='store_true',help='Engineering checks only; training always requires a complete cohort');p.add_argument('--report',type=Path,required=True);a=p.parse_args();r=verify(a.input_dir,a.dataset,a.mode,not a.allow_partial);a.report.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:v for k,v in r.items() if k!='subjects'}))
