"""All-fold export and experiment-equivalence check for the formal decoder."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,hashlib,importlib.util,json,sys,time
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from decoder import Decoder
R=Path(__file__).resolve().parent;B=Path('/home/cn/chenneng');SEEDS=(71,172,273)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p,n):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m
def main(a):
 start=time.time();torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.08)
 W=load(B/'cvep_n3_weighted_source_training_20261105/run.py','completion_export_api');T=W.T;U=T.U
 data=U.Data('thielen') if a.dataset=='thielen' else T.R.load(B/'cvep_cv100_strict_20261029/dataset.py','completion_export_cv100').N3Data(alignment='EA')
 old,ap=T.verified(T.ANGULAR,a.dataset,a.target);fair,fp=T.verified(T.FAIR,a.dataset,a.target);temp,tp=T.verified(B/'cvep_n3_temporal_noise_20261105',a.dataset,a.target)
 ids=[s for s in data.ids if s!=a.target];assert old['role']==fair['role']==temp['role']==dict(train=ids,held=[a.target],target=a.target)
 bank=old['banks']['outer'];op=temp['operators']['outer'];assert bank['ids']==op['source_ids']==ids
 weight=torch.tensor(op['weights']['noise'],device='cuda');dd=T.N.transform(data.d.cuda(),weight,1);ref={key:torch.zeros_like(v,device='cuda') for key,v in bank['reference'].items()}
 for s in ids:
  p=data.raw[s];ix=np.flatnonzero(p['block']<=3);xx=data.C.norm(p['X'][ix]);ea=data.C.whitening(data.C.covariance(xx));x=torch.tensor(np.einsum('dc,nct->ndt',ea,xx).astype('float32'),device='cuda');z=W.sufficient(T.N.transform(x,weight,-1),dd,torch.tensor(p['y'][ix],device='cuda'))
  for key,v in z.items():ref[key]+=v/len(ids)
 choices={str(k):temp['choices'][f'noise_cosine_k{k}'] for k in range(4)};assert all(c['beta']==0 for c in choices.values())
 bundle=dict(format='acra_single_A_v1',dataset=a.dataset,target=a.target,design=data.d.cpu(),weight=op['weights']['noise'],source_ea=bank['w0'],reference={key:v.cpu() for key,v in ref.items()},states={str(seed):fair['states'][f'{seed}_lag_meta'] for seed in SEEDS},choices=choices,source_ids=ids,provenance=dict(angular=ap,fair=fp,temporal=tp),preprocessing_included=False)
 dest=R/'inference'/a.dataset;dest.mkdir(parents=True,exist_ok=True);statefile=dest/f't{a.target:02d}.pt';assert not statefile.exists();torch.save(bundle,statefile)
 p=data.raw[a.target];inputs={};checks=[];qi=data.indices(p,0)[1];inputs['query']=p['X'][qi];inputs['query_labels']=p['y'][qi];inputs['query_ids']=p['trial_ids'][qi]
 with np.load(B/'cvep_n3_temporal_noise_20261105/scores'/a.dataset/f't{a.target:02d}.npz') as archive:
  for k in range(4):
   si,_=data.indices(p,k)
   if k:inputs[f'support_k{k}']=p['X'][si];inputs[f'labels_k{k}']=p['y'][si];inputs[f'support_ids_k{k}']=p['trial_ids'][si]
   for seed in SEEDS:
    m=Decoder(bundle,seed,k,'cuda').fit(p['X'][si] if k else None,p['y'][si] if k else None);z=m.score(p['X'][qi]);expected=archive[f'{seed}_noise_cosine_selected_k{k}'];np.testing.assert_allclose(z,expected,atol=3e-4,rtol=3e-4);np.testing.assert_array_equal(z.argmax(-1),expected.argmax(-1))
    poisoned=p['X'][qi].copy();poisoned[1:]*=17;other=m.score(poisoned);np.testing.assert_allclose(z[0],other[0],atol=2e-6,rtol=2e-6)
    # CPU is an actual independent deployment path, checked for every fold/seed/k.
    cpu=Decoder(bundle,seed,k,'cpu').fit(p['X'][si] if k else None,p['y'][si] if k else None);zcpu=cpu.score(p['X'][qi]);np.testing.assert_allclose(zcpu,expected,atol=3e-4,rtol=3e-4);np.testing.assert_array_equal(zcpu.argmax(-1),expected.argmax(-1))
    inputs[f'expected_s{seed}_k{k}']=expected;checks.append(dict(k=k,seed=seed,gpu_max_error=float(abs(z-expected).max()),cpu_max_error=float(abs(zcpu-expected).max()),predictions_equal=True))
 inputfile=dest/f't{a.target:02d}_inputs.npz';np.savez_compressed(inputfile,**inputs)
 result=dict(status='passed',dataset=a.dataset,target=a.target,checks=checks,score_groups=len(checks),predictions=len(checks)*len(qi),single_A=True,no_query_fit=True,cpu_gpu_verified=True,state_sha256=sha(statefile),input_sha256=sha(inputfile),decoder_sha256=sha(R/'decoder.py'),seconds=time.time()-start)
 (dest/f't{a.target:02d}_validation.json').write_text(json.dumps(result,indent=2));print('INFERENCE_VERIFIED',a.dataset,a.target,len(checks),round(time.time()-start,1),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['cv100','thielen'],required=True);p.add_argument('--target',type=int,required=True)
 with threadpool_limits(limits=1):main(p.parse_args())
