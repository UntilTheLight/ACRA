"""Full LOSO family-specific inner regularization selection, frozen responses."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,hashlib,importlib.util,json,sys,time
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import subspace_model as N
R=Path(__file__).resolve().parent;B=Path('/home/cn/chenneng');SEEDS=(71,172,273)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p,n):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m
T=load(B/'cvep_n3_temporal_noise_20261105/run.py','completion_space_api');U,M,E=T.U,T.M,T.E
A=load(B/'cvep_n3_error_anatomy_20261105/model.py','completion_space_scoring')
def main(a):
 start=time.time();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.cuda.set_per_process_memory_fraction(.10)
 plan=json.loads((R/'subspace_frozen_plan.json').read_text());assert all(sha(R/n)==h for n,h in plan['files'].items())
 dest=R/('smoke_subspace' if a.smoke else 'subspace')/a.dataset/f't{a.target:02d}.json'
 if dest.exists():assert json.loads(dest.read_text())['status']=='complete';return
 data=U.Data('thielen') if a.dataset=='thielen' else T.R.load(B/'cvep_cv100_strict_20261029/dataset.py','completion_space_cv100').N3Data(alignment='EA')
 old,ap=T.verified(T.ANGULAR,a.dataset,a.target);fair,fp=T.verified(T.FAIR,a.dataset,a.target);temp,tp=T.verified(B/'cvep_n3_temporal_noise_20261105',a.dataset,a.target)
 ids=[s for s in data.ids if s!=a.target];assert old['role']==fair['role']==temp['role']==dict(train=ids,held=[a.target],target=a.target)
 d=data.d.cuda();seeds=(71,) if a.smoke else SEEDS;rows=[];grids={f'{f}_k{k}':[] for f in N.FAMILIES for k in (1,2,3)}
 def prepare(name,sources):
  bank=old['banks'][name];op=temp['operators'][name];assert bank['ids']==op['source_ids']==sources and a.target not in sources
  weight=torch.tensor(op['weights']['noise'],device='cuda');return dict(weight=weight,design=T.N.transform(d,weight,1),w0=bank['w0'])
 def task(s,k,prep):
  p=data.raw[s];si,qi=data.indices(p,k);assert not set(si)&set(qi) and len(si)==data.classes*k
  xs=data.C.norm(p['X'][si]) if k else np.empty((0,8,d.shape[1]));ea=data.C.whitening(data.C.covariance(xs)) if k else prep['w0']
  def eeg(x):return T.N.transform(torch.tensor(np.einsum('dc,nct->ndt',ea,x).astype('float32'),device='cuda'),prep['weight'],-1)
  x=eeg(xs) if k else None;qq=eeg(data.C.norm(p['X'][qi]));qs=M.stats(qq,prep['design'])
  if k:
   f=prep['design'][torch.tensor(p['y'][si],device='cuda')].flatten(0,1);v=x.transpose(1,2).flatten(0,1);g=f.T@f/len(f);b=f.T@v/len(f);xx=v.T@v/len(f)
  else:g=torch.zeros(42,42,device='cuda');b=torch.zeros(42,8,device='cuda');xx=torch.zeros(8,8,device='cuda')
  return g,b,xx,qs,p['y'][qi],si,qi
 with torch.no_grad():
  for i,ir in enumerate(old['inner_roles'][:1] if a.smoke else old['inner_roles']):
   prep=prepare(f'inner{i}',ir['train']);held=ir['held'][:1] if a.smoke else ir['held'];local={f'{f}_k{k}':np.empty((len(held),len(seeds),len(N.STRENGTHS)),dtype='int64') for f in N.FAMILIES for k in (1,2,3)}
   for hi,s in enumerate(held):
    for k in (1,2,3):
     g,b,xx,qs,y,si,qi=task(s,k,prep)
     for sj,seed in enumerate(seeds):
      st={key:v.cuda() for key,v in old['inner_states'][f'{i}_{seed}'].items()}
      for li,lam in enumerate(N.STRENGTHS):
       fits,_=N.fit(st['h'],g,b,st['logp'],lam)
       for f,hh in fits.items():local[f'{f}_k{k}'][hi,sj,li]=int((A.scores(hh,**qs,logw=st['logw'])[0].argmax(-1).cpu().numpy()==y).sum())
   for key,v in local.items():grids[key].append(v)
   print('INNER_SPACE',a.dataset,a.target,i,round(time.time()-start,1),flush=True)
  grids={key:np.concatenate(v) for key,v in grids.items()};choices={}
  for key,g in grids.items():
   assert len(g)==len(ids) if not a.smoke else True
   totals=g.sum((0,1));j=int(totals.argmax());choices[key]=dict(index=j,strength=N.STRENGTHS[j],correct=int(totals[j]),held_subjects=len(g))
  prep=prepare('outer',ids);stats={}
  for k in range(4):
   g,b,xx,qs,y,si,qi=task(a.target,k,prep)
   for seed in seeds:
    st={key:v.cuda() for key,v in fair['states'][f'{seed}_lag_meta'].items()}
    for f in N.FAMILIES:
     ch=choices[f'{f}_k{k}'] if k else dict(strength=None);fits,df=N.fit(st['h'],g,b,st['logp'],ch['strength']);hh=fits[f]
     z=A.scores(hh,**qs,logw=st['logw'])[0];alt={key:v.clone() for key,v in qs.items()};alt['cross'][1:]*=7;alt['cov'][1:]*=49
     torch.testing.assert_close(z[0],A.scores(hh,**alt,logw=st['logw'])[0][0],atol=0,rtol=0)
     rows.append(dict(k=k,seed=seed,family=f,strength=ch['strength'],effective_df=df[f],support_sse=float(A.sse(hh,g,b,xx,st['logw'])) if k else None,y_true=y.tolist(),scores=z.cpu().numpy().tolist(),y_pred=z.argmax(-1).tolist(),support_ids=data.raw[a.target]['trial_ids'][si].tolist(),query_ids=data.raw[a.target]['trial_ids'][qi].tolist()))
  result=dict(status='complete',engineering_only=a.smoke,dataset=a.dataset,target=a.target,seeds=seeds,role=old['role'],inner_roles=old['inner_roles'],choices=choices,grids={key:v.tolist() for key,v in grids.items()},rows=rows,source_hashes=dict(angular=ap,fair=fp,temporal=tp),data_sha256=data.manifest_sha,plan_sha256=sha(R/'subspace_frozen_plan.json'),audits=dict(no_query_fit=True,choices_before_outer=True,outer_target_excluded=True,query_batch_isolation=True,per_family_regularization=True),seconds=time.time()-start)
  dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(result));tmp.replace(dest);print('SPACE_COMPLETE',a.dataset,a.target,round(time.time()-start,1),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['cv100','thielen'],required=True);p.add_argument('--target',type=int,required=True);p.add_argument('--smoke',action='store_true')
 with threadpool_limits(limits=1):main(p.parse_args())
