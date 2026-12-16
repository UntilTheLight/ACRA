"""Anchored second-order angular evidence from repeated source responses."""
import math
import torch

METHODS=('cosine','logit_mean','probability_mixture','sample_cumulant','repeat_cumulant','shuffled_cumulant')
BETAS=(0.,.5,1.)

def combine(base,za,zb,beta):
    n=len(za);assert n==len(zb) and n>1
    ua=za-za.mean(0,keepdim=True);ub=zb-zb.mean(0,keepdim=True)
    sample=(ua.square()+ub.square()).sum(0)/(2*(n-1))
    repeat=(ua*ub).sum(0)/(n-1)
    shuffle=(ua*ub.roll(1,0)).sum(0)/(n-1)
    mean=(za.mean(0)+zb.mean(0))/2
    logbase=base.log_softmax(-1)
    logmixture=torch.logsumexp(torch.cat([za,zb]).log_softmax(-1),0)-math.log(2*n)
    out=dict(cosine=base,logit_mean=base+beta*(mean-base),
             probability_mixture=logbase+beta*(logmixture-logbase),
             sample_cumulant=base+beta*.5*sample,
             repeat_cumulant=base+beta*.5*repeat,
             shuffled_cumulant=base+beta*.5*shuffle)
    return out,dict(sample_mean=float(sample.mean()),repeat_mean=float(repeat.mean()),
                    repeat_min=float(repeat.min()),repeat_max=float(repeat.max()),
                    repeat_fraction=float(repeat.mean()/sample.mean().clamp_min(1e-12)))

def all_scores(st,ref,query,ha,hb,metric_fn,score_fn):
    a=metric_fn(st['h'][None],ref,st['logw'],.5)
    base=score_fn(st['h'][None],query,a)[0]
    count=len(ha);q={key:(value if key=='design' else value.expand(count,*value.shape[1:])) for key,value in query.items()}
    aa=a.expand(count,-1,-1)
    za=score_fn(ha,q,aa);zb=score_fn(hb,q,aa)
    out={};diagnostic=None
    for beta in BETAS:out[beta],diagnostic=combine(base,za,zb,beta)
    return out,diagnostic
