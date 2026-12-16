"""Authoritative inference from protocol-preprocessed EEG; single-A cosine norm.

This new entry is separate from the historical evidence decoder. It does not
filter or resample raw recordings and does not estimate anything from Query.
Requires NumPy and PyTorch. CPU is the default; --device cuda is optional.
"""
import argparse,json
from pathlib import Path
import numpy as np
import torch

def normalize(x):
 x=np.asarray(x,dtype=np.float64);x=x-x.mean(-1,keepdims=True)
 return x/np.maximum(x.std(axis=(-1,-2),keepdims=True),1e-12)
def whitening(c):
 c=(c+c.T)/2+max(np.trace(c)/len(c)*.01,1e-12)*np.eye(len(c));v,u=np.linalg.eigh(c)
 return (u/np.sqrt(np.maximum(v,1e-12)))@u.T
def transform(x,w,axis):
 shape=[1]*x.ndim;shape[axis]=len(w)
 return torch.fft.irfft(torch.fft.rfft(x,dim=axis)*w.reshape(shape),n=x.shape[axis],dim=axis)
class Decoder:
 def __init__(self,bundle,seed,k,device='cpu'):
  if not isinstance(bundle,dict):bundle=torch.load(bundle,map_location='cpu',weights_only=False)
  assert bundle['format']=='acra_single_A_v1' and k in range(4)
  self.device=torch.device(device);self.k=k;self.seed=seed
  self.tensor=lambda x:torch.as_tensor(x,dtype=torch.float32,device=self.device)
  self.design=self.tensor(bundle['design']);self.weight=self.tensor(bundle['weight']);self.design=transform(self.design,self.weight,1)
  self.source_ea=np.asarray(bundle['source_ea']);self.reference={key:self.tensor(v)[0] for key,v in bundle['reference'].items()}
  st=bundle['states'][str(seed)];self.state={key:self.tensor(v) for key,v in st.items()}
  self.choice=bundle['choices'][str(k)];self.fitted=False
 def align(self,x):
  assert self.ea is not None
  xx=np.einsum('dc,nct->ndt',self.ea,normalize(x)).astype('float32')
  return transform(self.tensor(xx),self.weight,-1)
 @torch.no_grad()
 def fit(self,support=None,labels=None):
  h=self.state['h'].clone();channels=h.shape[1]
  if self.k==0:
   assert support is None or len(support)==0,'k=0 forbids target Support fitting'
   self.ea=self.source_ea.copy();g,b,xx=[self.reference[key] for key in ('g','b','xx')]
  else:
   assert support is not None and labels is not None
   labels=np.asarray(labels,dtype=np.int64);classes=len(self.design)
   assert len(labels)==self.k*classes and np.array_equal(np.bincount(labels,minlength=classes),np.full(classes,self.k))
   s=normalize(support);c=np.einsum('nct,ndt->cd',s,s)/(len(s)*s.shape[-1]);self.ea=whitening(c);x=self.align(support)
   f=self.design[torch.as_tensor(labels,device=self.device)].flatten(0,1);v=x.transpose(1,2).flatten(0,1);g=f.T@f/len(f);b=f.T@v/len(f);xx=v.T@v/len(f)
   lam=self.choice['strength']
   if lam is not None:
    v=2*self.state['logp'].tanh();p=(v-v.mean()).exp();h=h+torch.linalg.solve(g+lam*torch.diag(p),b-g@h)
  w=torch.softmax(self.state['logw'],0)*channels;a=torch.diag(w);mix=self.choice['mix']
  if mix:
   residual=xx-h.T@b-b.T@h+h.T@g@h;residual=(residual+residual.T)/2
   scale=residual.diagonal().mean().clamp_min(1e-5);eye=torch.eye(channels,device=self.device)
   precision=torch.linalg.solve(.9*residual+.1*scale*eye,eye);precision=precision/precision.diagonal().mean().clamp_min(1e-5)
   a=(1-mix)*a+mix*precision*torch.sqrt(w[:,None]*w[None,:])
  self.h=h;self.metric=a;self.dc=self.design-self.design.mean(1,keepdim=True)
  self.fitted=True;return self
 @torch.no_grad()
 def score(self,query):
  assert self.fitted,'fit(source-only for k=0 or support-only for k>0) first'
  q=self.align(query);q=q-q.mean(-1,keepdim=True)
  cross=torch.einsum('nct,ktp->nkpc',q,self.dc);cov=q@q.transpose(-1,-2);dd=self.dc.transpose(-1,-2)@self.dc
  ha=self.h@self.metric
  num=torch.einsum('nkpc,pc->nk',cross,ha)
  qn=torch.einsum('ncd,cd->n',cov,self.metric).clamp_min(1e-10)
  # Exactly one A in <template, template A>. Never ||template A||^2.
  tn=torch.einsum('kpr,pc,rc->k',dd,ha,self.h).clamp_min(1e-10)
  return (10*num/torch.sqrt(qn[:,None]*tn[None,:])).cpu().numpy()
 def predict(self,query):return self.score(query).argmax(-1)
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--state',required=True);p.add_argument('--input',required=True,help='npz with protocol-preprocessed query and support_kN/labels_kN');p.add_argument('--seed',type=int,default=71);p.add_argument('--k',type=int,choices=range(4),required=True);p.add_argument('--device',default='cpu');p.add_argument('--output',required=True);a=p.parse_args()
 torch.set_num_threads(1)
 with np.load(a.input) as x:
  m=Decoder(a.state,a.seed,a.k,a.device).fit(x[f'support_k{a.k}'] if a.k else None,x[f'labels_k{a.k}'] if a.k else None);z=m.score(x['query'])
 out=dict(k=a.k,seed=a.seed,predicted_labels=z.argmax(-1).tolist(),scores=z.tolist(),query_fit=False,input_boundary='already filtered/resampled/epoched EEG, trialwise normalization performed inside decoder')
 Path(a.output).write_text(json.dumps(out,indent=2));print('Saved',a.output)
if __name__=='__main__':main()
