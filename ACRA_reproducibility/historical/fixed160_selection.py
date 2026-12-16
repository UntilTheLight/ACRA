import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,hashlib,importlib.util,json,time
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from model import predict,adapt
R=Path(__file__).resolve().parent;B=R.parent
def load(p,n):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
O=load(B/'cvep_n3_core_mechanism_20261029/run.py','fair_old');U=O.U;M=O.M
SEEDS=[71,172,273];MODES=['code_ridge','source_supervised','n3_meta','lag_meta'];LS=[None,.01,.1,1.,10.];MS=[0.,.5,1.]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def move(z):return {k:move(v) if isinstance(v,dict) else v.cuda() for k,v in z.items()}
def verified(root,ds,t):
 p=root/'results'/ds/f't{t:02d}.json';z=json.loads(p.read_text());cp=root/'checkpoints'/ds/f't{t:02d}.pt'
 assert z['status']=='complete' and all(z['audits'].values()) and sha(cp)==z['checkpoint_sha256']
 return torch.load(cp,map_location='cpu',weights_only=False),dict(path=str(cp),sha256=sha(cp),result_sha256=sha(p))
def main(a):
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.cuda.set_per_process_memory_fraction(.10)
 data=U.Data('thielen') if a.dataset=='thielen' else load(B/'cvep_cv100_strict_20261029/dataset.py','fair_cv').N3Data(alignment='EA')
 compact=B/'cvep_lag_compact_ablation_20261029';reprroot=B/'cvep_n3_representation_20261030_v2';core=B/'cvep_n3_core_mechanism_20261029'
 for target in a.targets:
  start=time.time();old,pc=verified(compact,a.dataset,target);rp,pr=verified(reprroot,a.dataset,target);cc,cr=verified(core,a.dataset,target)
  ids=[s for s in data.ids if s!=target];assert old['role']['train']==ids and rp['roles']['source']==ids and cc['role']['train']==ids
  grids={};choices={};saved={};arrays={};records={};eqerr=0.
  for mode in MODES:
   for k in range(4):
    gg=[]
    for i,g in enumerate(np.array_split(ids,5)):
     role=dict(held=g.tolist(),train=[s for s in ids if s not in g]);assert target not in role['train']+role['held']
     v=[]
     for seed in SEEDS:
      assert old['inner_states'][f'{i}_{seed}']['role']==role
      if mode=='code_ridge':v.append(rp['grids'][f'{i}_{seed}_code_ridge_k{k}'])
      else:v.append(old['inner_grids'][f'{i}_{seed}'][mode][k][:,4])
     gg.append(np.mean(v,0))
    grid=np.concatenate(gg);assert grid.shape==(len(ids),1 if not k else 5,3)
    grids[f'{mode}_k{k}']=grid;li,mi=np.unravel_index(grid.mean(0).argmax(),grid.shape[1:])
    choices[f'{mode}_k{k}']=dict(strength=None if not k else LS[li],mix=MS[mi],held_accuracy=float(grid.mean(0)[li,mi]),step=0 if mode=='code_ridge' else 160)
  ref=move(cc['reference']);w=data.reference(ids)
  for k in range(4):
   t=move(U.stack([U.task(data,target,k,w if not k else None)]));si,qi=data.indices(data.raw[target],k);pack=data.raw[target]
   records[k]=dict(support_ids=pack['trial_ids'][si].tolist(),query_ids=pack['trial_ids'][qi].tolist(),y_true=pack['y'][qi].tolist())
   for mode in MODES:
    for seed in SEEDS:
     state=dict(h=rp['states'][f'outer_{seed}']['h'],logw=torch.zeros(8),logp=torch.zeros(42)) if mode=='code_ridge' else old['states'][f'{seed}_{mode}'][4]
     saved[f'{seed}_{mode}']=state;st=move(state)
     for arm in ['equal_selected','fixed']:
      ch=choices[f'{mode}_k{k}'] if arm=='equal_selected' else dict(strength=None if not k else .1,mix=.5)
      kind='lag_prior' if mode=='lag_meta' else 'n3_control'
      with torch.no_grad():z=predict(st,t,ref,k,ch['strength'],ch['mix'],kind,M.scores)
      assert torch.isfinite(z).all();arrays[f'{seed}_{mode}_{arm}_k{k}']=z[0].cpu().numpy()
      alt={**t,'query':{key:v.clone() for key,v in t['query'].items()}};alt['query']['cross'][:,1:]=1e6;alt['query']['cov'][:,1:]=1e6
      with torch.no_grad():zz=predict(st,alt,ref,k,ch['strength'],ch['mix'],kind,M.scores)
      torch.testing.assert_close(z[:,0],zz[:,0],rtol=0,atol=0)
      if k and ch['strength'] is not None and mode!='lag_meta':
       g=t['g'][0].cpu().numpy().astype('float64');b=t['b'][0].cpu().numpy().astype('float64');h=state['h'].numpy().astype('float64');lam=ch['strength']
       expected=np.linalg.solve(g+lam*np.eye(42),b+lam*h)
       actual=adapt(st['h'],t['g'],t['b'],lam)[0].cpu().numpy();err=float(abs(actual-expected).max());assert err<2e-4;eqerr=max(eqerr,err)
  cp=R/'checkpoints'/a.dataset/f't{target:02d}.pt';cp.parent.mkdir(parents=True,exist_ok=True)
  torch.save(dict(states=saved,choices=choices,grids=grids,role=old['role'],reference=cc['reference'],records=records),cp)
  sp=R/'scores'/a.dataset/f't{target:02d}.npz';sp.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(sp,**arrays)
  dest=R/'results'/a.dataset/f't{target:02d}.json';dest.parent.mkdir(parents=True,exist_ok=True)
  z=dict(status='complete',dataset=a.dataset,target=target,role=old['role'],records=records,choices=choices,audits=dict(source_exclusion=True,equal_selection_budget=True,query_isolation=True,independent_normal_equation=True),normal_equation_error=eqerr,reused=dict(compact=pc,representation=pr,core=cr),checkpoint_sha256=sha(cp),scores_sha256=sha(sp),hashes={name:sha(R/name) for name in ['run.py','model.py','PROTOCOL.md']},seconds=time.time()-start)
  dest.write_text(json.dumps(z,indent=2));data.tasks={key:v for key,v in data.tasks.items() if key[1]>0};print('complete',a.dataset,target,round(time.time()-start,1),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['thielen','cv100'],required=True);p.add_argument('--targets',type=int,nargs='+',required=True)
 with threadpool_limits(limits=1):main(p.parse_args())
