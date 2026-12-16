"""Source fitting matched to known temporal inference metric. No novelty claim."""
import torch
from torch.nn import functional as F
METHODS=('archived_lag','weighted_ridge','weighted_supervised','weighted_meta','weighted_lag')
TRAINED=('weighted_supervised','weighted_meta','weighted_lag')
SEEDS=(71,172,273);LAMBDAS=(None,.01,.1,1.,10.);MIXES=(0.,.5,1.)
def configs(k):return [dict(strength=l,mix=m) for l in (LAMBDAS if k else (None,)) for m in MIXES]
def score(st,t,ref,k,lam,mix,E,M):
    hs=E.adapt(st['h'],t['g'],t['b'],lam,E.precision(st['logp'])) if k else st['h'][None]
    return M.scores(hs,t['query'],E.metric(hs,t if k else ref,st['logw'],mix))[0].double()
def state(h,w,p):return dict(h=h.detach().cpu().clone(),logw=w.detach().cpu().clone(),logp=p.detach().cpu().clone())
def train(init,tasks,plan,rule,E,M,steps=160):
    h=torch.nn.Parameter(init.clone());w=torch.nn.Parameter(torch.zeros(8,device=h.device));p=torch.nn.Parameter(torch.zeros(42,device=h.device),requires_grad=rule=='weighted_lag')
    params=[h,w]+([p] if p.requires_grad else []);opt=torch.optim.AdamW(params,lr=.005,weight_decay=.001);trace=[]
    for step,job in enumerate(plan[:steps],1):
        subjects,k=job;ce=[];ac=[]
        for s in subjects:
            t=tasks[s,k];base=h[None]
            ce.append(F.cross_entropy(M.scores(base,t['pool'],E.metric(base,t,w,.5))[0],t['py']))
            hs=base if rule=='weighted_supervised' else E.adapt(h,t['g'],t['b'],.1,E.precision(p))
            ac.append(F.cross_entropy(M.scores(hs,t['query'],E.metric(hs,t,w,.5))[0],t['qy']))
        c,a=torch.stack(ce).mean(),torch.stack(ac).mean();loss=c+a+.01*(h-init).square().mean()+.01*w.square().mean()
        if p.requires_grad:loss=loss+.01*p.square().mean()
        assert torch.isfinite(loss);opt.zero_grad();loss.backward();assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in params)
        grad=torch.nn.utils.clip_grad_norm_(params,5);opt.step();trace.append(dict(step=step,source_ce=float(c.detach()),query_ce=float(a.detach()),loss=float(loss.detach()),grad=float(grad)))
    return state(h,w,p),trace
