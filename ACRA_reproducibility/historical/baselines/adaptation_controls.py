"""Supervised EEGNet transfer controls from verified matched source checkpoints.

The public network is unchanged. Target head/full/anchored updates are selected
only on all held-source participants, including the source checkpoint choice.
"""
from pathlib import Path
import argparse,copy,hashlib,json,time,traceback
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from run import Data,N,R,B
BASE=B/'cvep_n3_baseline_nested_20261030'
STEPS=[0,5,20,50]
VARIANTS={
 'head_only':[dict(scope='head',lr=lr,anchor=0.) for lr in [.0001,.001]],
 'full_network':[dict(scope='full',lr=lr,anchor=0.) for lr in [.0001,.001]],
 'source_anchored':[dict(scope='full',lr=lr,anchor=a) for lr in [.0001,.001] for a in [.01,.1]],
}
def features(m,x):
 """Exact input to the existing final_layer; no surrogate encoder."""
 captured=[]
 hook=m.final_layer.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach()))
 try:
  with torch.no_grad():
   for b in torch.as_tensor(x).split(8):m(b.cuda())
 finally:hook.remove()
 return torch.cat(captured)
def infer(m,x):
 m.eval()
 with torch.no_grad():return torch.cat([m(b.cuda()).cpu() for b in torch.as_tensor(x).split(8)]).numpy()
def trajectory(source,s,y,q,cfg,steps,check=False):
 m=copy.deepcopy(source).eval();names=[]
 for name,p in m.named_parameters():
  use=cfg['scope']=='full' or name.startswith('final_layer.')
  p.requires_grad_(use)
  if use:names.append(name)
 assert names and (cfg['scope']!='head' or all(n.startswith('final_layer.') for n in names))
 params=[p for p in m.parameters() if p.requires_grad];initial=[p.detach().clone() for p in params]
 opt=torch.optim.AdamW(params,lr=cfg['lr'],weight_decay=.001,foreach=False)
 yy=torch.as_tensor(y,device='cuda');outputs={};meta={'parameter_names':names,'updated_parameters':sum(p.numel() for p in params)}
 if cfg['scope']=='head':
  xs=features(m,s);xq=features(m,q)
  predict=lambda:torch.cat([m.final_layer(b).detach().cpu() for b in xq.split(8)]).numpy()
 else:
  xs=torch.as_tensor(s,device='cuda');xq=torch.as_tensor(q)
  predict=lambda:infer(m,xq)
 def snapshot(n):
  before=N.cloned(m);z=predict();after=N.cloned(m)
  assert np.isfinite(z).all()
  for key in before:torch.testing.assert_close(before[key],after[key],atol=0,rtol=0)
  outputs[n]=z
 if 0 in steps:snapshot(0)
 with torch.backends.cudnn.flags(enabled=False):
  for n in range(1,max(steps)+1):
   opt.zero_grad(set_to_none=True)
   for xb,yb in zip(xs.split(8),yy.split(8)):
    z=m.final_layer(xb) if cfg['scope']=='head' else m(xb)
    loss=F.cross_entropy(z,yb,reduction='sum')/len(yy);assert torch.isfinite(loss);loss.backward()
   if cfg['anchor']:
    penalty=torch.stack([(p-init).square().mean() for p,init in zip(params,initial)]).mean()
    (cfg['anchor']*penalty).backward()
   torch.nn.utils.clip_grad_norm_(params,5);opt.step()
   if n in steps:snapshot(n)
 if check:
  before=N.cloned(m);full=infer(m,q);one=infer(m,q[:1]);after=N.cloned(m)
  np.testing.assert_allclose(outputs[max(steps)],full,atol=.002,rtol=.002);np.testing.assert_allclose(full[:1],one,atol=.002,rtol=.002)
  for key in before:torch.testing.assert_close(before[key],after[key],atol=0,rtol=0)
  # eval-mode updates must leave running statistics unchanged.
  for key,b in source.state_dict().items():
   if key not in dict(m.named_parameters()):torch.testing.assert_close(b,m.state_dict()[key],atol=0,rtol=0)
 return outputs,meta
def verify_base(d,target,alignment):
 folder=BASE/'runs'/d.name/alignment/'EEGNet'/f't{target:02d}';z=json.loads((folder/'result.json').read_text())
 assert z['status']=='complete' and z['role']==d.role(target) and z['hashes']['data']==d.manifest_sha
 assert z['hashes']['runner']==N.sha(BASE/'run.py') and z['hashes']['protocol']==N.sha(BASE/'PROTOCOL.md')
 assert N.sha(z['upstream_file'])==z['upstream_sha256']
 for cp in z['checkpoint_files']:assert N.sha(folder/cp['path'])==cp['sha256']
 return folder,z
def main(a):
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.cuda.set_per_process_memory_fraction(.20)
 d=Data(a.dataset,a.alignment);role=d.role(a.target);assert d.audit(a.target,role['source']);start=time.time();base,old=verify_base(d,a.target,a.alignment)
 out=R/('adapt_smoke' if a.smoke else 'adaptation')/a.dataset/a.alignment/f't{a.target:02d}';out.mkdir(parents=True,exist_ok=True)
 if (out/'result.json').exists():return
 variants={'head_only':VARIANTS['head_only'][:1]} if a.smoke else VARIANTS
 steps=[0,1] if a.smoke else STEPS
 grid_paths=[]
 for i,ir in enumerate(role['inner'][:1] if a.smoke else role['inner']):
  dest=out/f'inner{i}.pt';grid_paths.append(dest)
  if dest.exists():
   previous=torch.load(dest,map_location='cpu',weights_only=False);assert previous['wrapper_sha256']==N.sha(__file__);continue
  pack=torch.load(base/f'inner{i}/states.pt',map_location='cpu',weights_only=False)
  assert pack['source']==ir['train'] and pack['held']==ir['held']
  assert pack['runner_sha256']==old['hashes']['runner'] and pack['protocol_sha256']==old['hashes']['protocol'] and pack['strict_helper_sha256']==N.sha(N.S.__file__)
  for s,ids in pack['source_ids'].items():assert ids==d.source(int(s))[2]
  schedule=pack['schedule'][:1] if a.smoke else pack['schedule'];m=N.S.construct('EEGNet',d);w=d.reference(ir['train']);grids={}
  for key,configs in variants.items():grids[key]={k:np.empty((len(ir['held']),len(schedule),1 if not k else len(configs)*len(steps))) for k in range(4)}
  for ei,_ in enumerate(schedule):
   m.load_state_dict(pack['states'][ei]);m.eval()
   for hi,s in enumerate(ir['held']):
    for k in range(4):
     ss,yy,qq,_,qi=d.episode(s,k,w);truth=d.raw[s]['y'][qi]
     if not k:
      acc=float((infer(m,qq).argmax(-1)==truth).mean())
      for key in variants:grids[key][k][hi,ei,0]=acc
     else:
      for key,configs in variants.items():
       for ci,cfg in enumerate(configs):
        outputs,_=trajectory(m,ss,yy,qq,cfg,steps)
        for si,n in enumerate(steps):grids[key][k][hi,ei,ci*len(steps)+si]=float((outputs[n].argmax(-1)==truth).mean())
   print('adapt grid',a.dataset,a.alignment,a.target,i,schedule[ei],flush=True)
  torch.save(dict(grids=grids,source=ir['train'],held=ir['held'],schedule=schedule,wrapper_sha256=N.sha(__file__),source_checkpoint_sha256=N.sha(base/f'inner{i}/states.pt')),dest);del m,pack;torch.cuda.empty_cache()
 packs=[torch.load(p,map_location='cpu',weights_only=False) for p in grid_paths];full=torch.load(base/'full/states.pt',map_location='cpu',weights_only=False)
 assert full['source']==role['source'] and full['held']==[];m=N.S.construct('EEGNet',d);w=d.reference(role['source']);results={}
 for key,configs in variants.items():
  choices={};rows=[]
  for k in range(4):
   grid=np.concatenate([pack['grids'][key][k] for pack in packs]);mean=grid.mean(0);ei,ai=np.unravel_index(mean.argmax(),mean.shape)
   ci,si=(0,0) if not k else divmod(ai,len(steps));n=0 if not k else steps[si];cfg=configs[ci]
   choices[k]=dict(index=int(ei),checkpoint=full['schedule'][ei],configuration=cfg,steps=n,mean_source_accuracy=float(mean[ei,ai]),held_subjects=len(grid))
   m.load_state_dict(full['states'][ei]);m.eval();ss,yy,qq,ids,qi=d.episode(a.target,k,w)
   if k:outputs,meta=trajectory(m,ss,yy,qq,cfg,[n],True);z=outputs[n]
   else:z=infer(m,qq);meta={'parameter_names':[],'updated_parameters':0}
   rows.append(dict(k=k,y_true=d.raw[a.target]['y'][qi].tolist(),scores=z.tolist(),y_pred=z.argmax(-1).tolist(),support_ids=d.raw[a.target]['trial_ids'][ids].tolist(),query_ids=d.raw[a.target]['trial_ids'][qi].tolist(),update=meta))
  results[key]=dict(choices=choices,rows=rows)
 N.save(out/'result.json',dict(status='complete',engineering_only=a.smoke,dataset=a.dataset,alignment=a.alignment,target=a.target,role=role,results=results,base_result=str(base/'result.json'),base_result_sha256=N.sha(base/'result.json'),grids=[dict(path=p.name,sha256=N.sha(p)) for p in grid_paths],wrapper_sha256=N.sha(__file__),protocol_sha256=N.sha(R/'PROTOCOL.md'),seconds=time.time()-start,query_state_unchanged=True,query_first_prediction_batch_invariant=True))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['cv100','thielen'],required=True);p.add_argument('--alignment',choices=['EA','none'],required=True);p.add_argument('--target',type=int,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
 try:
  with threadpool_limits(limits=2):main(a)
 except Exception:
  N.save(R/'failures'/f'adapt_{a.dataset}_{a.alignment}_t{a.target:02d}_{int(time.time())}.json',dict(status='failed',args=vars(a),traceback=traceback.format_exc()));raise
