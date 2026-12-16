"""P-orthonormal constrained ridge and effective degrees of freedom."""
import torch
FAMILIES=('prior','diagonal_channel','full_channel','full_response')
STRENGTHS=(None,.01,.1,1.,10.)
def fit(h,g,b,logp,strength):
 dtype=h.dtype;h=h.double();g=g.double();b=b.double();v=2*torch.tanh(logp.double());p=(v-v.mean()).exp();rhs=b-g@h
 if strength is None:return {f:h.to(dtype) for f in FAMILIES},{f:0. for f in FAMILIES}
 lam=float(strength);u,_=torch.linalg.qr(p.sqrt()[:,None]*h,mode='reduced');z=u/p.sqrt()[:,None]
 eye=torch.eye(h.shape[1],device=h.device,dtype=h.dtype);gg=z.T@g@z
 full_channel=h+z@torch.linalg.solve(gg+lam*eye,z.T@rhs)
 direction=h/torch.sqrt((p[:,None]*h.square()).sum(0))[None];dg=(direction*(g@direction)).sum(0)
 diagonal=h+direction*((direction*rhs).sum(0)/(dg+lam))[None]
 full=h+torch.linalg.solve(g+lam*torch.diag(p),rhs)
 fits=dict(prior=h,diagonal_channel=diagonal,full_channel=full_channel,full_response=full)
 df=dict(prior=0.,diagonal_channel=float((dg/(dg+lam)).sum()),full_channel=float(torch.trace(torch.linalg.solve(gg+lam*eye,gg))*h.shape[1]),full_response=float(torch.trace(torch.linalg.solve(g+lam*torch.diag(p),g))*h.shape[1]))
 objectives=[]
 for f,hh in fits.items():objectives.append(float(torch.trace(hh.T@g@hh-2*hh.T@b)+lam*(p[:,None]*(hh-h).square()).sum()))
 assert all(a+2e-8>=b for a,b in zip(objectives,objectives[1:])),objectives
 assert all(v>=-1e-5 for v in df.values())
 return {f:hh.to(dtype) for f,hh in fits.items()},df
