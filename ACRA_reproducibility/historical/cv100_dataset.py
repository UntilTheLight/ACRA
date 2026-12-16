"""Dataset/protocol adapter only. Archived models and equations are unchanged."""
from pathlib import Path
from types import SimpleNamespace
import hashlib,json
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def norm(x):
 x=np.asarray(x,dtype=np.float64);x=x-x.mean(-1,keepdims=True)
 return x/np.maximum(x.std(axis=(-1,-2),keepdims=True),1e-12)
def covariance(x):return np.einsum('nct,ndt->cd',x,x)/(len(x)*x.shape[-1])
def whitening(c):
 c=(c+c.T)/2+max(np.trace(c)/len(c)*.01,1e-12)*np.eye(len(c));v,u=np.linalg.eigh(c)
 return (u/np.sqrt(np.maximum(v,1e-12)))@u.T
def indices(p,k):
 assert k in range(4);si=np.flatnonzero(p['block']<=k);qi=np.flatnonzero(p['block']>=11)
 assert len(si)==4*k and len(qi)==20 and not set(si)&set(qi)
 return si,qi
def row(p,t,k,method,z):
 si,qi=indices(p,k);z=np.asarray(z);assert z.shape==(20,4) and np.isfinite(z).all()
 return dict(subject=t,k=k,method=method,status='complete',y_true=p['y'][qi].tolist(),y_pred=z.argmax(1).tolist(),scores=z.tolist(),support_ids=p['trial_ids'][si].tolist(),query_ids=p['trial_ids'][qi].tolist())
class Data:
 def __init__(self,name='cv100',alignment='EA'):
  assert name=='cv100' and alignment in ['none','EA']
  self.name=name;self.alignment=alignment;self.classes=4;self.times=1100;self.seconds=2.2;self.expected=12
  self.manifest=ROOT/'data/processed/manifest.json';m=json.loads(self.manifest.read_text())
  assert m['status']=='complete' and m['protocol_sha256']==sha(ROOT/'PROTOCOL.md')
  assert sha(ROOT/'data/processed/codes.npy')==m['codes_sha256']
  self.raw={}
  for item in m['subjects']:
   p=ROOT/item['file'];assert sha(p)==item['sha256']
   with np.load(p) as z:pack={k:z[k] for k in z.files}
   assert pack['X'].shape==(60,8,1100) and np.isfinite(pack['X']).all()
   for k in range(4):indices(pack,k)
   self.raw[item['subject']]=pack
  self.ids=sorted(self.raw);assert self.ids==list(range(1,13))
  self.C=SimpleNamespace(ROOT=ROOT,norm=norm,covariance=covariance,whitening=whitening,indices=indices,row=row,episode=self._episode,reference=self._reference)
 def roles(self,t):
  source=[s for s in self.ids if s!=t];held=source[(t-1)%len(source)]
  return dict(target=t,source=source,validation=held,train=[s for s in source if s!=held],inner=[dict(held=g.tolist(),train=[s for s in source if s not in g]) for g in np.array_split(source,5)])
 def _source(self,p,early=False):
  ix=p['block']<=9 if early else p['block']!=10;x=norm(p['X'][ix])
  w=whitening(covariance(x)) if self.alignment=='EA' else np.eye(8)
  return np.einsum('dc,nct->ndt',w,x).astype('float32'),p['y'][ix].copy()
 def source(self,s):return self._source(self.raw[s])
 def _reference(self,raw,ids):
  assert ids
  return whitening(np.mean([covariance(norm(raw[s]['X'][raw[s]['block']<=9])) for s in ids],0)) if self.alignment=='EA' else np.eye(8)
 def reference(self,ids):return self._reference(self.raw,ids)
 def _episode(self,p,k,w0=None):
  si,qi=indices(p,k);s=norm(p['X'][si]) if k else np.empty((0,8,1100));q=norm(p['X'][qi])
  if self.alignment=='none':w=np.eye(8)
  elif k:w=whitening(covariance(s))
  else:assert w0 is not None;w=w0
  return np.einsum('dc,nct->ndt',w,s).astype('float32'),p['y'][si].copy(),np.einsum('dc,nct->ndt',w,q).astype('float32'),si,qi
 def episode(self,s,k,w):return self._episode(self.raw[s],k,w)
class N3Data(Data):
 def __init__(self,name='cv100',alignment='EA'):
  super().__init__(name,alignment);bits=np.load(ROOT/'data/processed/codes.npy');times=np.arange(self.times)/500;out=[]
  for code in bits:
   events=np.arange(len(code))/60;change=np.diff(np.r_[0.,code]);columns=[]
   for sign in (1,-1):
    for lag in np.arange(0,.401,.02):
     dt=times[:,None]-events[None,:]-lag;basis=np.exp(-.5*(dt/.012)**2)*(times[:,None]>=events[None,:]);columns.append(basis@np.maximum(sign*change,0))
   out.append(np.stack(columns,1))
  self.d=torch.tensor(np.array(out,dtype='float32'));self.d/=self.d.square().mean((0,1)).sqrt().clamp_min(.05)
  self.codes_sha=sha(ROOT/'data/processed/codes.npy');self.manifest_sha=sha(self.manifest);self.tasks={}
 def source(self,p):return tuple(torch.tensor(v) for v in self._source(p,early=True))
 def indices(self,p,k):return indices(p,k)
 def row(self,t,k,z,mode):return row(self.raw[t],t,k,mode,z)
