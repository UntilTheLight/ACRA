"""Exercise acceptance, identity failures and training-loader handoff on real inputs."""
import argparse,hashlib,json,sys,tempfile,shutil
from pathlib import Path
import numpy as np
PACKAGE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PACKAGE/'training'));sys.path.insert(0,str(PACKAGE))
from verify_inputs import verify
from run_nested import load_inputs

def rejected(call):
 try:call()
 except (ValueError,AssertionError):return True
 return False
def main(a):
 checked=verify(a.input_dir,a.dataset,'array-exact',require_complete=True)
 raw,design=load_inputs(a.input_dir,a.dataset,'array-exact');first=checked['subjects'][0];name=next(r['file'] for r in json.loads((PACKAGE/'preprocessing/array_reference.json').read_text())['datasets'][a.dataset]['subjects'] if r['subject']==first['subject'])
 with tempfile.TemporaryDirectory(prefix='acra_handoff_',dir=a.report.parent) as td:
  temp=Path(td)
  for f in ('processed_manifest.json','design.npy'):shutil.copyfile(a.input_dir/f,temp/f)
  with np.load(a.input_dir/name,allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
  # Stored, uncompressed NPZ deliberately changes only the ZIP container bytes.
  np.savez(temp/name,**arrays)
  container_rejected=rejected(lambda:verify(temp,a.dataset,'historical-file',False))
  reencoded=verify(temp,a.dataset,'array-exact',False)
  arrays['X']=arrays['X'].copy();arrays['X'].flat[0]=np.nextafter(arrays['X'].flat[0],np.float32(np.inf));np.savez(temp/name,**arrays)
  tamper_rejected=rejected(lambda:verify(temp,a.dataset,'array-exact',False))
  if not container_rejected or not tamper_rejected:raise RuntimeError('Required failure-path check did not reject')
 result=dict(status='passed',dataset=a.dataset,full_cohort_loader_subjects=len(raw),design_shape=list(design.shape),historical_file_mode_rejects_reencoded_container=container_rejected,array_mode_accepts_exact_reencoded_arrays=True,array_mode_rejects_one_ulp_EEG_change=tamper_rejected,array_mode_cohort_verified=checked['full_cohort'],performance_training=False)
 a.report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['thielen','cv100'],required=True);p.add_argument('--input-dir',type=Path,required=True);p.add_argument('--report',type=Path,required=True);main(p.parse_args())
