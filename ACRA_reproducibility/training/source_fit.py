"""Exact archived source-fit functions, isolated from old server imports."""
import numpy as np
import torch
from torch.nn import functional as F
from response_model import metric,predict
import metric_ops as M
STEPS=(0,40,80,120,160)

def move(t,device):return {k:move(v,device) if isinstance(v,dict) else v.to(device) for k,v in t.items()}

def state(h,w,p):return dict(h=h.detach().cpu().clone(),logw=w.detach().cpu().clone(),logp=p.detach().cpu().clone())

def train(people,ids,mode,device,schedule):
    g=torch.stack([people[s]['g'] for s in ids]).mean(0);b=torch.stack([people[s]['b'] for s in ids]).mean(0)
    init=torch.linalg.solve(g+.1*torch.eye(len(g)),b).to(device)
    h=torch.nn.Parameter(init.clone());w=torch.nn.Parameter(torch.zeros(8,device=device))
    p=torch.nn.Parameter(torch.zeros(42,device=device),requires_grad=mode=='lag_meta')
    params=[h,w]+([p] if p.requires_grad else []);opt=torch.optim.AdamW(params,lr=.005,weight_decay=.001)
    states=[state(h,w,p)];traces=[]
    for step,(subjects,k) in enumerate(schedule,1):
        t=move(M.batch({s:people[s] for s in subjects},k),device)
        base=h[None].expand(len(subjects),-1,-1)
        ce=F.cross_entropy(M.scores(base,t['pool'],metric(base,t,w,.5)).flatten(0,1),t['py'].flatten())
        if mode=='n3_supervised':ac=ce;loss=2*ce
        else:
            z=predict(dict(h=h,logw=w,logp=p),t,None,k,.1,.5,'lag_prior' if mode=='lag_meta' else 'n3_control',M.scores)
            ac=F.cross_entropy(z.flatten(0,1),t['qy'].flatten());loss=ce+ac
        loss=loss+.01*(h-init).square().mean()+.01*w.square().mean()
        if p.requires_grad:loss=loss+.01*p.square().mean()
        assert torch.isfinite(loss);opt.zero_grad();loss.backward()
        assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in params)
        norm=torch.nn.utils.clip_grad_norm_(params,5);opt.step()
        traces.append(dict(step=step,query_ce=float(ac.detach()),source_ce=float(ce.detach()),grad_norm=float(norm)))
        if step in STEPS:states.append(state(h,w,p))
    return states,traces

def schedule_for(ids,seed):
    rng=np.random.default_rng(seed)
    return [(rng.choice(ids,min(4,len(ids)),replace=False).tolist(),(1,3)[j%2]) for j in range(160)]
