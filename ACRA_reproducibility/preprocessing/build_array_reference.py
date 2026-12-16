"""Build canonical array records only from historical, file-SHA-verified NPZs.

Release-maintainer tool; readers use raw_to_npz.py and verify_inputs.py.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def array_record(a):
    a=np.asarray(a)
    if a.dtype.hasobject: raise ValueError('Object arrays are not accepted')
    return dict(dtype=a.dtype.str,shape=list(a.shape),sha256=hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest())
def main(a):
    package=Path(__file__).resolve().parents[1]; records={}
    for ds,folder in [('thielen',a.thielen),('cv100',a.cv100)]:
        manifest=package/'inputs'/ds/'processed_manifest.json';m=json.loads(manifest.read_text());people=[]
        for row in m['subjects']:
            p=folder/Path(row['file']).name
            if sha(p)!=row['sha256']: raise ValueError(f'Historical file identity failed: {p}')
            with np.load(p,allow_pickle=False) as z: arrays={k:array_record(z[k]) for k in sorted(z.files)}
            people.append(dict(subject=row['subject'],file=p.name,historical_file_sha256=row['sha256'],arrays=arrays))
        records[ds]=dict(historical_manifest_sha256=sha(manifest),design_sha256=sha(package/'inputs'/ds/'design.npy'),subjects=people)
    a.output.write_text(json.dumps(dict(format='acra_array_reference_v1',array_hash='SHA256 of exact contiguous C-order bytes; dtype and shape separately bound',datasets=records),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--thielen',type=Path,required=True);p.add_argument('--cv100',type=Path,required=True);p.add_argument('--output',type=Path,required=True);main(p.parse_args())
