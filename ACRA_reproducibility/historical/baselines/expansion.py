"""Five unchanged public architectures with the established nested-source runner.

This file implements input/optimization protocol wrappers only. Author model
files remain read-only. No historical outer scores are used in selection.
"""
from pathlib import Path
import argparse,copy,hashlib,importlib.util,inspect,json,sys,time,traceback
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
R=Path(__file__).absolute().parent;B=Path('/home/cn/chenneng')
spec=importlib.util.spec_from_file_location('expansion_nested_parent',B/'cvep_n3_baseline_nested_extension_20261101/run.py')
N=importlib.util.module_from_spec(spec);sys.modules[spec.name]=N;spec.loader.exec_module(N)
N.R=R
Data=N.Data
ORIGINAL_CONSTRUCT=N.S.construct
V=B/'cvep_public_sota_20261014/baselines'
MODELS=['EEGConformer','Deep4Net','GREEN','CVEP_EEGNet_LNSE','Velut_SPDNet']
def load(p,name):
 spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def construct(name,data,cfg=None):
 if name=='CVEP_EEGNet_LNSE':
  m=load(V/'Hazarzi_cvep_eegnet/eegnet.py','expansion_author_eegnet')
  return m.EEGNet(sampling_fq=512 if data.name=='thielen' else 500,data_shape=(8,data.times),n_classes=data.classes,layernorm=True,sae=True).float().cuda()
 if name=='Velut_SPDNet':
  sys.path.insert(0,str(V/'velut_protheus/Scripts'))
  from SPDNet.SPD_torch.spd_net_torch import SPDNet_Module
  return SPDNet_Module(n_classes=data.classes,bimap_dims=[8,6,4]).double().cuda()
 return ORIGINAL_CONSTRUCT(name,data,cfg)
def covariance(x):
 x=x.double();c=x@x.transpose(-1,-2)/x.shape[-1]
 return c+.01*c.diagonal(dim1=-2,dim2=-1).mean(-1)[:,None,None]*torch.eye(8,dtype=c.dtype,device=c.device)
def forward(m,x,name):return m(covariance(x)) if name=='Velut_SPDNet' else m(x)
def infer(m,x,name):
 m.eval()
 with torch.no_grad():return torch.cat([forward(m,b.cuda(),name).cpu() for b in x.split(4)])
def optimizer(m,name,lr):
 if name=='Velut_SPDNet':
  from SPDNet.SPD_torch.optimizers.riemannian_adam import RiemannianAdam
  return RiemannianAdam(m.parameters(),lr=lr,weight_decay=.001)
 return torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.001,foreach=False)
def adapt(m,x,y,n,name):
 a=copy.deepcopy(m).eval()
 if n:
  assert len(x)>0;opt=optimizer(a,name,1e-4)
  with torch.backends.cudnn.flags(enabled=False):
   for _ in range(n):
    opt.zero_grad(set_to_none=True)
    for xx,yy in zip(x.split(4),y.split(4)):
     loss=F.cross_entropy(forward(a,xx.cuda(),name),yy.cuda(),reduction='sum')/len(x)
     assert torch.isfinite(loss);loss.backward()
    torch.nn.utils.clip_grad_norm_(a.parameters(),5);opt.step()
 return a
N.S.construct=construct;N.S.forward=forward;N.S.infer=infer;N.S.adapt=adapt

# Parent training constructs AdamW directly. SPDNet requires its public
# manifold-aware optimizer; replace only the fit wrapper for this architecture.
BASE_FIT=N.fit
def fit(d,pools,ids,held,model,seed,smoke,folder):
 if model!='Velut_SPDNet':return BASE_FIT(d,pools,ids,held,model,seed,smoke,folder)
 import random
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 start=time.time();schedule=[0,1] if smoke else [0,40,80,120,160,400,800];counts=[0,1] if smoke else [0,5,20]
 m=construct(model,d);opt=optimizer(m,model,.001);rng=np.random.default_rng(seed)
 x=torch.tensor(np.concatenate([pools[s][0] for s in ids]));y=torch.tensor(np.concatenate([pools[s][1] for s in ids]))
 w=d.reference(ids);states=[];grids={k:[] for k in range(4)};history=[]
 up=Path(inspect.getfile(type(m)));uphash=N.sha(up)
 def snapshot(step):
  st=N.cloned(m);states.append(st)
  for k in range(4):
   rows=[]
   for s in held:
    ss,yy,qq,_,qi=d.episode(s,k,w);vals=[]
    for n in ([0] if not k else counts):
     m.load_state_dict(st);a=adapt(m,torch.tensor(ss),torch.tensor(yy),n,model)
     z=infer(a,torch.tensor(qq),model).numpy();assert np.isfinite(z).all();del a
     vals.append(float((z.argmax(-1)==d.raw[s]['y'][qi]).mean()))
    rows.append(vals)
   grids[k].append(rows)
  m.load_state_dict(st);history.append(dict(checkpoint=step,updates=step,source_exposures=step*32,seconds=time.time()-start))
  print('checkpoint',folder.name,step,'seconds',round(time.time()-start,1),flush=True)
 snapshot(0)
 for step in range(1,max(schedule)+1):
  ix=rng.choice(len(x),32,replace=False);m.train();opt.zero_grad(set_to_none=True)
  z=forward(m,x[ix].cuda(),model);loss=F.cross_entropy(z,y[ix].cuda());assert torch.isfinite(loss)
  loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
  if step in schedule:snapshot(step)
 pack=dict(states=states,schedule=schedule,grids={k:np.transpose(np.array(v),(1,0,2)) if held else None for k,v in grids.items()},history=history,source=ids,held=held,source_ids={s:pools[s][2] for s in ids},seed=seed,upstream_file=str(up),upstream_sha256=uphash,seconds=time.time()-start,runner_sha256=N.sha(N.__file__),protocol_sha256=N.sha(R/'PROTOCOL.md'),strict_helper_sha256=N.sha(N.S.__file__),optimizer='author_RiemannianAdam')
 folder.mkdir(parents=True,exist_ok=True);torch.save(pack,folder/'states.pt');del m;torch.cuda.empty_cache();return pack
N.fit=fit

def main(args):
 N.main(args)
 p=R/('smoke' if args.smoke else 'runs')/args.dataset/args.alignment/args.model/f't{args.target:02d}/result.json'
 z=json.loads(p.read_text());z['wrapper_sha256']=N.sha(__file__)
 z['method_scope']={'CVEP_EEGNet_LNSE':'unchanged author EEGNet, LN+SE flags; common task protocol, not full original optimization reproduction','Velut_SPDNet':'author SPDNet covariance architecture and RiemannianAdam; not claimed full-method paper reproduction','GREEN':'unchanged Roche GREEN; common supervised transfer protocol'}.get(args.model,'unchanged Braindecode public architecture; common supervised transfer protocol')
 N.save(p,z)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['thielen','cv100'],required=True);p.add_argument('--model',choices=MODELS,required=True);p.add_argument('--alignment',choices=['EA','none'],required=True);p.add_argument('--target',type=int,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
 try:
  with threadpool_limits(limits=2):main(a)
 except Exception:
  N.save(R/'failures'/f'{a.dataset}_{a.model}_{a.alignment}_t{a.target:02d}_{int(time.time())}.json',dict(status='failed',args=vars(a),traceback=traceback.format_exc()));raise
