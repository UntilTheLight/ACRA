"""Metric-aware source-prior regression. Research candidate, not novelty claim."""
import torch
from torch.nn import functional as F

def adapt(h,g,b,lam,p=None,a=None):
    h=h.expand(len(g),-1,-1) if h.ndim==2 else h
    if lam is None:return h
    eye=torch.eye(g.shape[-1],device=g.device,dtype=g.dtype)
    p=eye if p is None else p
    if a is None:
        return h+torch.linalg.solve(g+lam*p,b-g@h)
    # Solve G H A + lambda P H = B A + lambda P H0 exactly,
    # diagonalizing only the small (8-channel) positive metric.
    values,u=torch.linalg.eigh(a)
    assert bool((values>0).all())
    strength=lam/values
    rhs=(b-g@h)@u
    delta=torch.linalg.solve(g[:,None]+strength[:,:,None,None]*p,
                             rhs.transpose(-1,-2)[...,None]).squeeze(-1)
    return h+delta.transpose(-1,-2)@u.transpose(-1,-2)

def metric(h,t,logw,mix):
    weights=torch.softmax(logw,-1)*len(logw)
    diag=torch.diag(weights)[None].expand(len(t['g']),-1,-1)
    if mix==0:return diag
    r=t['xx']-h.transpose(-1,-2)@t['b']-t['b'].transpose(-1,-2)@h+h.transpose(-1,-2)@t['g']@h
    r=(r+r.transpose(-1,-2))/2
    scale=r.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1e-5)
    eye=torch.eye(r.shape[-1],device=r.device,dtype=r.dtype)
    precision=torch.linalg.solve(.9*r+.1*scale[:,None,None]*eye,eye.expand_as(r))
    precision=precision/precision.diagonal(dim1=-2,dim2=-1).mean(-1)[:,None,None].clamp_min(1e-5)
    root=weights.sqrt()
    return (1-mix)*diag+mix*precision*root[None,:,None]*root[None,None,:]

def precision(logp):
    return torch.diag(torch.exp(2*torch.tanh(logp)- (2*torch.tanh(logp)).mean()))

def predict(st,t,ref,k,lam,mix,mode,scores):
    h=st['h'];logw=st['logw']
    if not k:
        a=metric(h[None],ref,logw,mix)
        return scores(h[None].expand(len(t['g']),-1,-1),t['query'],a.expand(len(t['g']),-1,-1))
    p=precision(st['logp']) if mode in ['lag_prior','coupled_lag'] else None
    # A0 uses ONLY Support residual about the source prior; fixed in the
    # conditional quadratic solve. Final score recomputes residual about Hs.
    a0=metric(h[None].expand(len(t['g']),-1,-1),t,logw,mix) if mode.startswith('coupled') else None
    hh=adapt(h,t['g'],t['b'],lam,p,a0)
    return scores(hh,t['query'],metric(hh,t,logw,mix))
