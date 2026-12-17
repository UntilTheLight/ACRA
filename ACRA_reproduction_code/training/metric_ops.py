"""N3 mathematical functions reused from the preceding Thielen stage.
Dataset dimensions and number of training task sizes are parameterized.
"""
import numpy as np
import torch
from torch.nn import functional as F
from types import SimpleNamespace
C=SimpleNamespace(KS=(1,3),STEPS=(0,40,80,120,160))
def stats(x,d):
    x=x-x.mean(-1,keepdim=True);dc=d-d.mean(1,keepdim=True)
    return {'cross':torch.einsum('nct,ktp->nkpc',x,dc),
            'cov':torch.einsum('nct,ndt->ncd',x,x),
            'design':torch.einsum('ktp,ktr->kpr',dc,dc)}

def batch(people,k):
    tasks=[p['tasks'][k] for p in people.values()]
    out={key:torch.stack([t[key] for t in tasks]) for key in ['g','b','xx','py','qy']}
    for part in ['pool','query']:
        out[part]={key:torch.stack([t[part][key] for t in tasks]) for key in ['cross','cov']}
        out[part]['design']=tasks[0][part]['design']
    return out

def adapt(h,g,b,lam):
    if h.ndim==2:h=h[None]
    return h.expand(len(g),-1,-1) if lam is None else h+torch.linalg.solve(g+lam*torch.eye(g.shape[-1]),b-g@h)

def metric(h,t,logw,mix):
    weights=torch.softmax(logw,-1)*len(logw)
    diag=torch.diag(weights)[None].expand(len(t['g']),-1,-1)
    if mix==0:return diag
    r=t['xx']-h.transpose(-1,-2)@t['b']-t['b'].transpose(-1,-2)@h+h.transpose(-1,-2)@t['g']@h
    r=(r+r.transpose(-1,-2))/2
    scale=r.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1e-5)
    stable=.9*r+.1*scale[:,None,None]*torch.eye(r.shape[-1])
    precision=torch.linalg.solve(stable,torch.eye(r.shape[-1]).expand_as(stable))
    precision=precision/precision.diagonal(dim1=-2,dim2=-1).mean(-1)[:,None,None].clamp_min(1e-5)
    root=weights.sqrt()
    precision=precision*root[None,:,None]*root[None,None,:]
    return (1-mix)*diag+mix*precision

def scores(h,stat,a):
    ha=h@a
    num=torch.einsum('snkpc,spc->snk',stat['cross'],ha)
    qnorm=torch.einsum('sncd,scd->sn',stat['cov'],a).clamp_min(1e-10)
    tnorm=torch.einsum('kpr,spc,src->sk',stat['design'],ha,h).clamp_min(1e-10)
    return 10*num/(qnorm[:,:,None]*tnorm[:,None,:]).sqrt()

def predict(h,logw,t,lam,mix):
    hh=adapt(h,t['g'],t['b'],lam)
    return scores(hh,t['query'],metric(hh,t,logw,mix))

def train(people,mode):
    g=torch.stack([p['g'] for p in people.values()]).mean(0);b=torch.stack([p['b'] for p in people.values()]).mean(0)
    h0=torch.linalg.solve(g+.1*torch.eye(len(g)),b)
    h=torch.nn.Parameter(h0.clone()); logw=torch.nn.Parameter(torch.zeros(b.shape[-1]),requires_grad=mode=='weighted_residual_meta')
    params=[h]+([logw] if logw.requires_grad else [])
    opt=torch.optim.AdamW(params,lr=.005,weight_decay=.001)
    data={k:batch(people,k) for k in C.KS};states=[{'h':h.detach().clone(),'logw':logw.detach().clone()}]
    mix=0 if mode=='cosine_meta' else .5
    for step in range(1,161):
        t=data[C.KS[(step-1)%len(C.KS)]]
        hh=adapt(h,t['g'],t['b'],.1)
        ac=F.cross_entropy(scores(hh,t['query'],metric(hh,t,logw,mix)).reshape(-1,t['query']['cross'].shape[2]),t['qy'].flatten())
        base=adapt(h,t['g'],t['b'],None)
        # Supervised and meta use exactly the same source observations and
        # support-derived metric; only response adaptation in query loss differs.
        ce=F.cross_entropy(scores(base,t['pool'],metric(base,t,logw,mix)).reshape(-1,t['query']['cross'].shape[2]),t['py'].flatten())
        loss=(2*ce if mode=='residual_supervised' else ce+ac)+.01*(h-h0).square().mean()+.01*logw.square().mean()
        assert torch.isfinite(loss),mode
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,5);opt.step()
        if step in C.STEPS:states.append({'h':h.detach().clone(),'logw':logw.detach().clone()})
    return states
