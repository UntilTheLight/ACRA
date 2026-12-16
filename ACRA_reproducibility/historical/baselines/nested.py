"""Unchanged public models, nested source selection and all-source refit."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse,copy,hashlib,importlib.util,inspect,json,random,sys,time,traceback
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
R=Path(__file__).absolute().parent;B=Path('/home/cn/chenneng')
def load(p,n):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,z):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(z,indent=2));q.replace(p)
S=load(B/'cvep_strict_k0123_20261023/strict_k0123_runner.py','nested_strict_api')
sys.path.insert(0,str(B/'cvep_n3_original_vs_lag_20261030'))
P=load(B/'cvep_n3_original_vs_lag_20261030/run.py','nested_n3_api')
H=None
def heeg():
 global H
 if H is None:
  p=B/'cvep_rerun_20261022/cvep_heegnet_20261022';sys.path.insert(0,str(p));H=load(p/'run.py','nested_official_heeg')
 return H
def cloned(m):return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
def neural_infer(m,x,name):
 # Official TimesNet selects spectral periods across the input batch.
 # Batch1 prevents one held/query trial from changing another's prediction.
 if name!='TimesNet':return S.infer(m,x,name).numpy()
 m.eval()
 with torch.no_grad():return torch.cat([S.forward(m,b.cuda(),name).cpu() for b in x.split(1)]).numpy()

class Data:
 def __init__(self,ds,alignment):
  self.name=ds;self.alignment=alignment
  self.original=P.U.Data('thielen') if ds=='thielen' else P.load(B/'cvep_cv100_strict_20261029/dataset.py','nested_cvdata').N3Data(alignment='EA')
  self.raw=self.original.raw;self.classes=self.original.classes;self.times=2150 if ds=='thielen' else 1100
  self.seconds=self.times/(512 if ds=='thielen' else 500);self.early=3 if ds=='thielen' else 9;self.ids=sorted(self.raw)
  self.C=self.original.C;self.manifest_sha=self.original.manifest_sha
 def role(self,t):return self.original.roles(t)
 def source(self,s):
  p=self.raw[s];early=p['block']<=self.early;_,qi=self.original.indices(p,0)
  ix=early.copy();ix[qi]=True;x=self.C.norm(p['X'][ix])
  w=self.C.whitening(self.C.covariance(self.C.norm(p['X'][early]))) if self.alignment=='EA' else np.eye(8)
  return np.einsum('dc,nct->ndt',w,x).astype('float32'),p['y'][ix].copy(),p['trial_ids'][ix].tolist()
 def reference(self,ids):return self.original.reference(ids) if self.alignment=='EA' else np.eye(8)
 def episode_pack(self,p,k,w):
  si,qi=self.original.indices(p,k);s=self.C.norm(p['X'][si]) if k else np.empty((0,8,self.times));q=self.C.norm(p['X'][qi])
  a=np.eye(8) if self.alignment=='none' else self.C.whitening(self.C.covariance(s)) if k else w
  assert a is not None
  return np.einsum('dc,nct->ndt',a,s).astype('float32'),p['y'][si].copy(),np.einsum('dc,nct->ndt',a,q).astype('float32'),si,qi
 def episode(self,s,k,w):return self.episode_pack(self.raw[s],k,w)
 def audit(self,t,ids):
  w=self.reference(ids)
  for k in range(4):
   p=self.raw[t];a=self.episode(t,k,w);si,qi=a[-2:];po={key:v.copy() for key,v in p.items()}
   po['y'][qi]=(po['y'][qi]+1)%self.classes;po['X'][qi[1:]]=1e6;b=self.episode_pack(po,k,w)
   for j in (0,1):np.testing.assert_array_equal(a[j],b[j])
   np.testing.assert_array_equal(a[2][0],b[2][0]);assert not set(si)&set(qi)
   if not k:
    po={key:v.copy() for key,v in p.items()};po['X'][np.setdiff1d(np.arange(len(p['X'])),qi)]=1e6
    np.testing.assert_array_equal(a[2],self.episode_pack(po,0,w)[2])
  return True

def fit(d,pools,ids,held,model,seed,smoke,folder):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 started=time.time();grids={k:[] for k in range(4)};history=[];states=[];w=d.reference(ids)
 schedule=([0,1] if smoke else [0,10,20,30,50,75,100]) if model=='HEEGNet' else ([0,1] if smoke else [0,40,80,120,160,400,800])
 counts=[0] if model=='HEEGNet' else ([0,1] if smoke else [0,5,20])
 if model=='HEEGNet':
  h=heeg();m=h.construct(d,'cuda');x=np.concatenate([pools[s][0] for s in ids]);y=np.concatenate([pools[s][1] for s in ids]);domains=torch.cat([torch.full((len(pools[s][0]),),s,dtype=torch.long) for s in ids])
  loader=h.StratifiedDomainDataLoader(h.DomainDataset(torch.as_tensor(x),torch.as_tensor(y),domains),batch_size=50,domains_per_batch=2,shuffle=True,drop_last=False)
  tr=h.Trainer(max_epochs=max(schedule),callbacks=[],loss=torch.nn.CrossEntropyLoss(),device='cuda',dtype=torch.float64,swd_weight=.5,lr=.001,weight_decay=.001)
  tr.optimizer=m.configure_optimizers(lr=.001,weight_decay=.001)
  sched=h.MomentumBatchNormScheduler(epochs=90,bs0=50,bs=25,tau0=.85);sched.on_fit_start(tr,m)
 else:
  m=S.construct(model,d);x=torch.tensor(np.concatenate([pools[s][0] for s in ids]));y=torch.tensor(np.concatenate([pools[s][1] for s in ids]));rng=np.random.default_rng(seed)
  opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.001,foreach=False)
 upstream=Path(inspect.getfile(type(m)));uphash=sha(upstream);exposures=0;updates=0
 def snapshot(step):
  if model=='HEEGNet':h.refit_source(m,pools,ids,'cuda')
  st=cloned(m);states.append(st)
  for k in range(4):
   rr=[]
   for s in held:
    ss,yy,qq,_,_=d.episode(s,k,w);values=[]
    for count in ([0] if not k else counts):
     m.load_state_dict(st)
     if model=='HEEGNet':
      if k:h.refit_support(m,ss,'cuda')
      z=h.infer(m,qq,'cuda')
     else:
      adapted=S.adapt(m,torch.tensor(ss),torch.tensor(yy),count,model);z=neural_infer(adapted,torch.tensor(qq),model);del adapted
     truth=d.raw[s]['y'][d.original.indices(d.raw[s],k)[1]];values.append(float((z.argmax(-1)==truth).mean()))
    rr.append(values)
   grids[k].append(rr)
  m.load_state_dict(st)
  history.append(dict(checkpoint=step,updates=updates,source_exposures=exposures,seconds=time.time()-started))
  print('checkpoint',folder.name,step,'seconds',round(time.time()-started,1),flush=True)
 snapshot(0)
 for step in range(1,max(schedule)+1):
  if model=='HEEGNet':
   tr.current_epoch=step-1;sched.on_train_epoch_start(tr,m);before=tr.current_step;tr.train_epoch(m,loader);delta=tr.current_step-before;updates+=delta;exposures+=delta*50
  else:
   ix=rng.choice(len(x),32,replace=False);m.train();opt.zero_grad(set_to_none=True);z=S.forward(m,x[ix].cuda(),model);loss=F.cross_entropy(z,y[ix].cuda());assert torch.isfinite(loss)
   loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();updates+=1;exposures+=32
  if step in schedule:snapshot(step)
 cp=folder/'states.pt';cp.parent.mkdir(parents=True,exist_ok=True)
 packed=dict(states=states,schedule=schedule,grids={k:np.transpose(np.array(v),(1,0,2)) if held else None for k,v in grids.items()},history=history,source=ids,held=held,source_ids={s:pools[s][2] for s in ids},seed=seed,upstream_file=str(upstream),upstream_sha256=uphash,seconds=time.time()-started,runner_sha256=sha(__file__),protocol_sha256=sha(R/'PROTOCOL.md'),strict_helper_sha256=sha(S.__file__),heeg_helper_sha256=sha(H.__file__) if model=='HEEGNet' else None)
 torch.save(packed,cp);del m;torch.cuda.empty_cache();return packed

def main(a):
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 torch.cuda.set_per_process_memory_fraction(.40);started=time.time();d=Data(a.dataset,a.alignment);role=d.role(a.target)
 out=R/('smoke' if a.smoke else 'runs')/a.dataset/a.alignment/a.model/f't{a.target:02d}';out.mkdir(parents=True,exist_ok=True)
 hashes=dict(runner=sha(__file__),protocol=sha(R/'PROTOCOL.md'),data=d.manifest_sha)
 result=out/'result.json'
 if result.exists() and json.loads(result.read_text()).get('status')=='complete':return
 pools={s:d.source(s) for s in role['source']};grids=[]
 assert d.audit(a.target,role['source'])
 if a.smoke:assert Data(a.dataset,'none').audit(a.target,role['source'])
 inner=role['inner'][:1] if a.smoke else role['inner']
 for i,ir in enumerate(inner):
  assert a.target not in ir['train']+ir['held'] and not set(ir['train'])&set(ir['held'])
  fold=out/f'inner{i}';cp=fold/'states.pt'
  if cp.exists():
   pack=torch.load(cp,map_location='cpu',weights_only=False);assert pack['source']==ir['train'] and pack['held']==ir['held']
   assert pack['runner_sha256']==sha(__file__) and pack['protocol_sha256']==sha(R/'PROTOCOL.md') and pack['strict_helper_sha256']==sha(S.__file__)
  else:pack=fit(d,pools,ir['train'],ir['held'],a.model,71+a.target+1000*i,a.smoke,fold)
  grids.append(pack['grids'])
 schedule=pack['schedule'];counts=[0] if a.model=='HEEGNet' else ([0,1] if a.smoke else [0,5,20]);choices={}
 for k in range(4):
  grid=np.concatenate([g[k] for g in grids]);assert len(grid)==len(role['source']) if not a.smoke else True
  mean=grid.mean(0);ei,ai=np.unravel_index(mean.argmax(),mean.shape);choices[k]=dict(index=int(ei),checkpoint=schedule[ei],adaptation_steps=0 if not k else counts[ai],mean_source_accuracy=float(mean[ei,ai]),held_subjects=int(len(grid)))
 full=fit(d,pools,role['source'],[],a.model,71+a.target+5000,a.smoke,out/'full')
 m=heeg().construct(d,'cuda') if a.model=='HEEGNet' else S.construct(a.model,d);rows=[];w=d.reference(role['source'])
 for k in range(4):
  ch=choices[k];m.load_state_dict(full['states'][ch['index']]);ss,yy,qq,si,qi=d.episode(a.target,k,w)
  if a.model=='HEEGNet':
   if k:heeg().refit_support(m,ss,'cuda')
   before=cloned(m);z=heeg().infer(m,qq,'cuda');single=heeg().infer(m,qq[:1],'cuda',batch=1);after=cloned(m)
  else:
   adapted=S.adapt(m,torch.tensor(ss),torch.tensor(yy),ch['adaptation_steps'],a.model);before=cloned(adapted);z=neural_infer(adapted,torch.tensor(qq),a.model);single=neural_infer(adapted,torch.tensor(qq[:1]),a.model);after=cloned(adapted);del adapted
  for key in before:torch.testing.assert_close(before[key],after[key],atol=0,rtol=0)
  np.testing.assert_allclose(z[:1],single,atol=2e-3,rtol=2e-3);np.testing.assert_array_equal(z[:1].argmax(-1),single.argmax(-1))
  rows.append(dict(k=k,y_true=d.raw[a.target]['y'][qi].tolist(),scores=z.tolist(),y_pred=z.argmax(-1).tolist(),support_ids=d.raw[a.target]['trial_ids'][si].tolist(),query_ids=d.raw[a.target]['trial_ids'][qi].tolist()))
 save(result,dict(status='complete',engineering_only=a.smoke,dataset=a.dataset,model=a.model,alignment=a.alignment,target=a.target,role=role,choices=choices,rows=rows,hashes=hashes,upstream_file=full['upstream_file'],upstream_sha256=full['upstream_sha256'],seconds=time.time()-started,peak_vram_bytes=torch.cuda.max_memory_allocated(),isolation_audit=True,query_state_unchanged=True,query_first_prediction_batch_invariant=True,checkpoint_files=[dict(path=str(p.relative_to(out)),sha256=sha(p)) for p in out.glob('*/states.pt')]))
 print('COMPLETE',a.dataset,a.model,a.alignment,a.target,round(time.time()-started,1),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['thielen','cv100'],required=True);p.add_argument('--model',choices=['EEGNet','HEEGNet','TimesNet'],required=True);p.add_argument('--alignment',choices=['EA','none'],required=True);p.add_argument('--target',type=int,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
 try:
  with threadpool_limits(limits=2):main(a)
 except Exception:
  dest=R/'failures'/f'{a.dataset}_{a.model}_{a.alignment}_t{a.target:02d}_{int(time.time())}.json';save(dest,dict(status='failed',args=vars(a),traceback=traceback.format_exc()));raise
