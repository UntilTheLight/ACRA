"""Existing MCBCS paper reconstruction under the matched five-group protocol."""
from pathlib import Path
import argparse,copy,importlib.util,inspect,json,sys,time,traceback
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from run import Data,N,R,B
spec=importlib.util.spec_from_file_location('expansion_siamese_model',B/'cvep_siamese_20261020/models.py')
M=importlib.util.module_from_spec(spec);sys.modules[spec.name]=M;spec.loader.exec_module(M)
EPOCHS=[10,20,30];COUNTS=[0,5,20]
def templates(pools,ids,classes):
 return np.stack([np.stack([pools[s][0][pools[s][1]==c].mean(0) for s in ids]).mean(0) for c in range(classes)]).astype('float32')
def proto(s,y,c):return np.stack([s[y==i].mean(0) for i in range(c)]).astype('float32')
def infer(m,x,p):
 m.eval();cols=[]
 with torch.no_grad():
  xx=torch.as_tensor(x)
  for c in range(len(p)):
   ep=m[c].encoder(torch.as_tensor(p[c:c+1],device='cuda'));parts=[]
   for b in xx.split(16):
    ex=m[c].encoder(b.cuda());parts.append(m[c].from_embeddings(ex,ep.expand(len(b),-1)).cpu())
   cols.append(torch.cat(parts))
 return torch.stack(cols,1).numpy()
def adapt(models,x,y,p,steps):
 out=copy.deepcopy(models).eval()
 if not steps:return out
 xx=torch.as_tensor(x);yy=torch.as_tensor(y)
 for c,m in enumerate(out):
  opt=torch.optim.Adam(m.parameters(),lr=.0001);pp=torch.as_tensor(p[c:c+1],device='cuda')
  for _ in range(steps):
   opt.zero_grad(set_to_none=True)
   for xb,yb in zip(xx.split(16),yy.split(16)):
    xb=xb.cuda();target=(yb.cuda()==c).float()
    loss=F.binary_cross_entropy_with_logits(m(xb,pp.expand(len(xb),-1,-1)),target,reduction='sum')/len(xx)
    assert torch.isfinite(loss);loss.backward()
   torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
 return out
def fit(d,pools,ids,held,seed,folder,smoke):
 folder.mkdir(parents=True,exist_ok=True);cp=folder/'states.pt';schedule=[1] if smoke else EPOCHS
 signature={'wrapper':N.sha(__file__),'protocol':N.sha(R/'PROTOCOL.md'),'model':N.sha(M.__file__),'data':d.manifest_sha}
 if cp.exists():
  pack=torch.load(cp,map_location='cpu',weights_only=False);assert pack['source']==ids and pack['held']==held and pack['signature']==signature;return pack
 start=time.time();p=templates(pools,ids,d.classes);x=torch.as_tensor(np.concatenate([pools[s][0] for s in ids]));y=torch.as_tensor(np.concatenate([pools[s][1] for s in ids]))
 pp=torch.as_tensor(p,device='cuda');states=[[] for _ in schedule];logs=[]
 for c in range(d.classes):
  torch.manual_seed(seed*31+c);rng=np.random.default_rng(seed*31+c);m=M.Siamese(8,d.times).cuda();opt=torch.optim.Adam(m.parameters(),lr=.001)
  for epoch in range(1,max(schedule)+1):
   m.train();perm=rng.permutation(len(x));last=None
   for off in range(0,len(x),256):
    ix=perm[off:off+256];opt.zero_grad(set_to_none=True)
    # 32-sample microbatches preserve the batch256 BCE gradient and pair ratio.
    for chunk in np.array_split(ix,max(1,int(np.ceil(len(ix)/32)))):
     xb=x[chunk].cuda();yb=(y[chunk].cuda()==c).float()
     loss=F.binary_cross_entropy_with_logits(m(xb,pp[c:c+1].expand(len(chunk),-1,-1)),yb,reduction='sum')/len(ix)
     assert torch.isfinite(loss);loss.backward();last=float(loss.detach())
    opt.step()
   if epoch in schedule:states[schedule.index(epoch)].append(N.cloned(m));logs.append(dict(member=c,epoch=epoch,last_microbatch_loss=last,seconds=time.time()-start))
  del m,opt;torch.cuda.empty_cache()
  print('trained member',c+1,'/',d.classes,'seconds',round(time.time()-start,1),flush=True)
 models=torch.nn.ModuleList([M.Siamese(8,d.times).cuda() for _ in range(d.classes)]);w=d.reference(ids);grids={k:[] for k in range(4)}
 for ei,epoch in enumerate(schedule):
  for m,st in zip(models,states[ei]):m.load_state_dict(st)
  for k in range(4):
   rows=[]
   for s in held:
    ss,yy,qq,_,qi=d.episode(s,k,w);pt=proto(ss,yy,d.classes) if k else p;values=[]
    for n in ([0] if not k else [0,1] if smoke else COUNTS):
     a=adapt(models,ss,yy,pt,n);z=infer(a,qq,pt);assert np.isfinite(z).all();del a
     values.append(float((z.argmax(-1)==d.raw[s]['y'][qi]).mean()))
    rows.append(values)
   grids[k].append(rows)
  print('validated',folder.name,'epoch',epoch,flush=True)
 pack=dict(states=states,schedule=schedule,grids={k:np.transpose(np.array(v),(1,0,2)) if held else None for k,v in grids.items()},source=ids,held=held,source_ids={s:pools[s][2] for s in ids},seed=seed,source_templates=p,signature=signature,logs=logs,upstream_file=M.__file__,upstream_sha256=N.sha(M.__file__),seconds=time.time()-start)
 torch.save(pack,cp);del models;torch.cuda.empty_cache();return pack
def main(a):
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.cuda.set_per_process_memory_fraction(.25)
 d=Data(a.dataset,a.alignment);role=d.role(a.target);assert d.audit(a.target,role['source']);start=time.time()
 out=R/('smoke' if a.smoke else 'runs')/a.dataset/a.alignment/'MCBCS'/f't{a.target:02d}';out.mkdir(parents=True,exist_ok=True)
 dest=out/'result.json'
 if dest.exists():assert json.loads(dest.read_text())['status']=='complete';return
 pools={s:d.source(s) for s in role['source']};packs=[]
 for i,ir in enumerate(role['inner'][:1] if a.smoke else role['inner']):
  packs.append(fit(d,pools,ir['train'],ir['held'],71+a.target+1000*i,out/f'inner{i}',a.smoke))
 schedule=packs[0]['schedule'];choices={}
 for k in range(4):
  grid=np.concatenate([pack['grids'][k] for pack in packs]);assert len(grid)==len(role['source']) if not a.smoke else True
  mean=grid.mean(0);ei,ai=np.unravel_index(mean.argmax(),mean.shape);counts=[0] if not k else [0,1] if a.smoke else COUNTS
  choices[k]=dict(index=int(ei),checkpoint=schedule[ei],adaptation_steps=counts[ai],mean_source_accuracy=float(mean[ei,ai]),held_subjects=len(grid))
 full=fit(d,pools,role['source'],[],71+a.target+5000,out/'full',a.smoke);models=torch.nn.ModuleList([M.Siamese(8,d.times).cuda() for _ in range(d.classes)]);rows=[];w=d.reference(role['source'])
 for k in range(4):
  ch=choices[k]
  for m,st in zip(models,full['states'][ch['index']]):m.load_state_dict(st)
  ss,yy,qq,si,qi=d.episode(a.target,k,w);pt=proto(ss,yy,d.classes) if k else full['source_templates'];adapted=adapt(models,ss,yy,pt,ch['adaptation_steps'])
  before=N.cloned(adapted);z=infer(adapted,qq,pt);single=infer(adapted,qq[:1],pt);after=N.cloned(adapted)
  for key in before:torch.testing.assert_close(before[key],after[key],atol=0,rtol=0)
  np.testing.assert_allclose(z[:1],single,atol=.002,rtol=.002);assert np.isfinite(z).all();np.testing.assert_array_equal(z[:1].argmax(-1),single.argmax(-1))
  rows.append(dict(k=k,y_true=d.raw[a.target]['y'][qi].tolist(),scores=z.tolist(),y_pred=z.argmax(-1).tolist(),support_ids=d.raw[a.target]['trial_ids'][si].tolist(),query_ids=d.raw[a.target]['trial_ids'][qi].tolist()))
  del adapted
 N.save(dest,dict(status='complete',engineering_only=a.smoke,dataset=a.dataset,model='MCBCS',alignment=a.alignment,target=a.target,role=role,choices=choices,rows=rows,hashes=dict(runner=N.sha(__file__),protocol=N.sha(R/'PROTOCOL.md'),data=d.manifest_sha),upstream_file=M.__file__,upstream_sha256=N.sha(M.__file__),wrapper_sha256=N.sha(__file__),method_scope='independent paper reconstruction; matched real-label protocol transfer; not author network source',seconds=time.time()-start,peak_vram_bytes=torch.cuda.max_memory_allocated(),isolation_audit=True,query_state_unchanged=True,query_first_prediction_batch_invariant=True,checkpoint_files=[dict(path=str(p.relative_to(out)),sha256=N.sha(p)) for p in out.glob('*/states.pt')]))
 print('COMPLETE',a.dataset,'MCBCS',a.alignment,a.target,round(time.time()-start,1),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['cv100','thielen'],required=True);p.add_argument('--alignment',choices=['EA','none'],required=True);p.add_argument('--model',default='MCBCS');p.add_argument('--target',type=int,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
 try:
  with threadpool_limits(limits=2):main(a)
 except Exception:
  N.save(R/'failures'/f'{a.dataset}_MCBCS_{a.alignment}_t{a.target:02d}_{int(time.time())}.json',dict(status='failed',args=vars(a),traceback=traceback.format_exc()));raise
