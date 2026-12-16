"""Additional seeds, exact archived source training and adaptation schedules."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,copy,hashlib,importlib.util,json,sys,time
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
R=Path(__file__).resolve().parent;B=Path('/home/cn/chenneng')
def load(p,n):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,z):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(z,indent=2));q.replace(p)
def main(a):
 started=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.cuda.set_per_process_memory_fraction(.35)
 plan=json.loads((R/'frozen_plan.json').read_text());assert all(sha(R/n)==h for n,h in plan['files'].items())
 base=B/'cvep_n3_baseline_nested_20261030';exp=B/'cvep_n3_baseline_expansion_20261106'
 if a.model=='CVEP_EEGNet_LNSE':
  X=load(exp/'run.py','completion_expansion');N=X.N;oldroot=exp;model=a.model
 else:
  N=load(base/'run.py','completion_nested');oldroot=base;model='HEEGNet' if a.model=='HEEGNet' else 'EEGNet'
 if a.model=='EEGNet_fullFT':
  # Importing this module in its own process keeps the official EEGNet
  # constructor unchanged and reuses exactly the archived full-FT routine.
  sys.path.insert(0,str(exp));C=load(exp/'run_adaptation_controls.py','completion_fullft')
 d=N.Data(a.dataset,a.alignment);role=d.role(a.target)
 out=R/('smoke_runs' if a.smoke else 'neural')/a.dataset/a.alignment/a.model/f'seed{a.seed}'/f't{a.target:02d}'
 dest=out/'result.json'
 if dest.exists():assert json.loads(dest.read_text())['status']=='complete';return
 assert d.audit(a.target,role['source'])
 if a.seed==71 and not a.smoke:
  oldpath=(exp/'adaptation'/a.dataset/a.alignment/f't{a.target:02d}/result.json') if a.model=='EEGNet_fullFT' else oldroot/'runs'/a.dataset/a.alignment/model/f't{a.target:02d}/result.json'
  z=json.loads(oldpath.read_text());assert z['status']=='complete' and not z.get('engineering_only',False) and z['role']==role
  if a.model=='EEGNet_fullFT':
   assert sha(exp/'run_adaptation_controls.py')==z['wrapper_sha256'] and sha(exp/'PROTOCOL.md')==z['protocol_sha256']
   assert sha(z['base_result'])==z['base_result_sha256'];basez=json.loads(Path(z['base_result']).read_text());root=Path(z['base_result']).parent
   assert basez['hashes']['data']==d.manifest_sha
   for item in z['grids']:assert sha(oldpath.parent/item['path'])==item['sha256']
   for cp in basez['checkpoint_files']:assert sha(root/cp['path'])==cp['sha256']
   assert sha(basez['upstream_file'])==basez['upstream_sha256'];v=z['results']['full_network'];rows=v['rows'];choices=v['choices']
  else:
   assert sha(oldroot/'PROTOCOL.md')==z['hashes']['protocol'] and z['hashes']['data']==d.manifest_sha
   assert sha(N.__file__)==z['hashes']['runner'];assert sha(z['upstream_file'])==z['upstream_sha256']
   if a.model=='CVEP_EEGNet_LNSE':assert sha(exp/'run.py')==z['wrapper_sha256']
   for cp in z['checkpoint_files']:assert sha(oldpath.parent/cp['path'])==cp['sha256']
   rows=z['rows'];choices=z['choices']
  for row in rows:
   si,qi=d.original.indices(d.raw[a.target],row['k']);assert row['query_ids']==d.raw[a.target]['trial_ids'][qi].tolist() and row['support_ids']==d.raw[a.target]['trial_ids'][si].tolist()
   assert row['y_true']==d.raw[a.target]['y'][qi].tolist();assert row['y_pred']==np.asarray(row['scores']).argmax(-1).tolist()
  save(dest,dict(status='complete',dataset=a.dataset,alignment=a.alignment,model=a.model,target=a.target,seed=a.seed,role=role,rows=rows,choices=choices,reused=True,original_result=str(oldpath),original_result_sha256=sha(oldpath),plan_sha256=sha(R/'frozen_plan.json'),seconds=time.time()-started));print('REUSED',dest,flush=True);return
 pools={s:d.source(s) for s in role['source']};packs=[];allinner=role['inner'][:1] if a.smoke else role['inner']
 for i,ir in enumerate(allinner):
  assert a.target not in ir['train']+ir['held'] and not set(ir['train'])&set(ir['held'])
  folder=out/f'inner{i}';cp=folder/'states.pt';held=ir['held'][:1] if a.smoke else ir['held']
  pack=torch.load(cp,map_location='cpu',weights_only=False) if cp.exists() else N.fit(d,pools,ir['train'],[] if a.model=='EEGNet_fullFT' else held,model,a.seed+a.target+1000*i,a.smoke,folder)
  assert pack['source']==ir['train'] and pack['seed']==a.seed+a.target+1000*i and pack['strict_helper_sha256']==sha(N.S.__file__)
  if a.model=='EEGNet_fullFT':
   gridfile=folder/'fullft_grid.pt'
   if gridfile.exists():g=torch.load(gridfile,map_location='cpu',weights_only=False);assert g['wrapper_sha256']==sha(__file__)
   else:
    m=N.S.construct('EEGNet',d);w=d.reference(ir['train']);steps=[0,1] if a.smoke else C.STEPS;configs=C.VARIANTS['full_network'];grids={k:np.empty((len(held),len(pack['schedule']),1 if not k else len(configs)*len(steps))) for k in range(4)}
    for ei in range(len(pack['schedule'])):
     m.load_state_dict(pack['states'][ei]);m.eval()
     for hi,s in enumerate(held):
      for k in range(4):
       ss,yy,qq,_,qi=d.episode(s,k,w);truth=d.raw[s]['y'][qi]
       if not k:grids[k][hi,ei,0]=float((C.infer(m,qq).argmax(-1)==truth).mean())
       else:
        for ci,cfg in enumerate(configs):
         outputs,_=C.trajectory(m,ss,yy,qq,cfg,steps)
         for si,n in enumerate(steps):grids[k][hi,ei,ci*len(steps)+si]=float((outputs[n].argmax(-1)==truth).mean())
     print('FT_GRID',a.dataset,a.target,i,pack['schedule'][ei],flush=True)
    g=dict(grids=grids,wrapper_sha256=sha(__file__),source=ir['train'],held=held);torch.save(g,gridfile);del m;torch.cuda.empty_cache()
   pack['grids']=g['grids']
  packs.append(pack)
 schedule=packs[0]['schedule'];choices={};steps=[0,1] if a.smoke else ([0] if model=='HEEGNet' else C.STEPS if a.model=='EEGNet_fullFT' else [0,5,20])
 for k in range(4):
  grid=np.concatenate([p['grids'][k] for p in packs]);assert len(grid)==len(role['source']) if not a.smoke else True
  mean=grid.mean(0);ei,ai=np.unravel_index(mean.argmax(),mean.shape)
  ci,si=divmod(int(ai),len(steps)) if a.model=='EEGNet_fullFT' and k else (0,int(ai))
  choices[k]=dict(index=int(ei),checkpoint=schedule[ei],adaptation_steps=0 if not k else steps[si],mean_source_accuracy=float(mean[ei,ai]),held_subjects=len(grid))
  if a.model=='EEGNet_fullFT':choices[k]['configuration']=C.VARIANTS['full_network'][ci]
 folder=out/'full';cp=folder/'states.pt';full=torch.load(cp,map_location='cpu',weights_only=False) if cp.exists() else N.fit(d,pools,role['source'],[],model,a.seed+a.target+5000,a.smoke,folder)
 assert full['source']==role['source'] and full['seed']==a.seed+a.target+5000
 m=N.heeg().construct(d,'cuda') if model=='HEEGNet' else N.S.construct(model,d);rows=[];w=d.reference(role['source'])
 for k in range(4):
  ch=choices[k];m.load_state_dict(full['states'][ch['index']]);ss,yy,qq,si,qi=d.episode(a.target,k,w)
  if model=='HEEGNet':
   if k:N.heeg().refit_support(m,ss,'cuda')
   before=N.cloned(m);z=N.heeg().infer(m,qq,'cuda');one=N.heeg().infer(m,qq[:1],'cuda',batch=1);after=N.cloned(m)
  elif a.model=='EEGNet_fullFT':
   m.eval();n=ch['adaptation_steps']
   if k:outputs,meta=C.trajectory(m,ss,yy,qq,ch['configuration'],[n],True);z=outputs[n]
   else:z=C.infer(m,qq)
   before=N.cloned(m);one=z[:1];after=N.cloned(m)
  else:
   adapted=N.S.adapt(m,torch.tensor(ss),torch.tensor(yy),ch['adaptation_steps'],model);before=N.cloned(adapted);z=N.neural_infer(adapted,torch.tensor(qq),model);one=N.neural_infer(adapted,torch.tensor(qq[:1]),model);after=N.cloned(adapted);del adapted
  for key in before:torch.testing.assert_close(before[key],after[key],atol=0,rtol=0)
  np.testing.assert_allclose(z[:1],one,atol=.002,rtol=.002);assert np.isfinite(z).all()
  rows.append(dict(k=k,y_true=d.raw[a.target]['y'][qi].tolist(),scores=z.tolist(),y_pred=z.argmax(-1).tolist(),support_ids=d.raw[a.target]['trial_ids'][si].tolist(),query_ids=d.raw[a.target]['trial_ids'][qi].tolist()))
 save(dest,dict(status='complete',engineering_only=a.smoke,dataset=a.dataset,alignment=a.alignment,model=a.model,target=a.target,seed=a.seed,role=role,rows=rows,choices=choices,reused=False,plan_sha256=sha(R/'frozen_plan.json'),wrapper_sha256=sha(__file__),upstream_file=full['upstream_file'],upstream_sha256=full['upstream_sha256'],data_sha256=d.manifest_sha,query_state_unchanged=True,query_first_prediction_batch_invariant=True,checkpoint_files=[dict(path=str(p.relative_to(out)),sha256=sha(p)) for p in out.glob('*/states.pt')],seconds=time.time()-started,peak_vram_bytes=torch.cuda.max_memory_allocated()))
 print('COMPLETE',a.dataset,a.alignment,a.model,a.seed,a.target,round(time.time()-started,1),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['thielen','cv100'],required=True);p.add_argument('--alignment',choices=['EA','none'],required=True);p.add_argument('--model',choices=['HEEGNet','EEGNet_fullFT','CVEP_EEGNet_LNSE'],required=True);p.add_argument('--target',type=int,required=True);p.add_argument('--seed',type=int,choices=[71,172,273],required=True);p.add_argument('--smoke',action='store_true')
 with threadpool_limits(limits=2):main(p.parse_args())
