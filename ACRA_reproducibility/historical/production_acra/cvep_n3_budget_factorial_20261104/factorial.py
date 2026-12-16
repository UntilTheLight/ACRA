"""Exact full-trial Support selection and fixed inference interventions."""
import numpy as np
import torch

FACTORS=tuple((ea,response,metric) for ea in ('source','support') for response in (False,True) for metric in ('source','support'))

def selected(pack,budget,classes,offset):
    order=np.tile((np.arange(classes)+offset)%classes,3)[:budget]
    counts={};indices=[]
    for label in order:
        candidates=np.flatnonzero((pack['y']==label)&(pack['block']<=3))
        candidates=candidates[np.argsort(pack['block'][candidates],kind='stable')]
        number=counts.get(int(label),0);indices.append(int(candidates[number]));counts[int(label)]=number+1
    return np.sort(np.asarray(indices,dtype=np.int64))

def make_task(data,person,si,ea,w0,u,m):
    pack=data.raw[person];qi=data.indices(pack,0)[1];q=data.C.norm(pack['X'][qi])
    sx=data.C.norm(pack['X'][si]) if len(si) else np.empty((0,8,q.shape[-1]))
    w=data.C.whitening(data.C.covariance(sx)) if len(si) and ea=='support' else w0
    x=torch.tensor(np.einsum('dc,nct->ndt',w,sx).astype('float32'))
    q=torch.tensor(np.einsum('dc,nct->ndt',w,q).astype('float32'))
    g,b=u.regression(data.d,torch.tensor(pack['y'][si],dtype=torch.long),x) if len(si) else (torch.zeros(42,42),torch.zeros(42,8))
    qs=m.stats(q,data.d)
    t=dict(g=g[None],b=b[None],xx=(torch.einsum('nct,ndt->cd',x,x)/(len(x)*x.shape[-1]))[None] if len(si) else torch.zeros(1,8,8),query={key:v if key=='design' else v[None] for key,v in qs.items()})
    return t,w

def predict(st,t,ref,budget,response,metric,e,m):
    h=st['h'][None]
    if budget and response:h=e.adapt(h,t['g'],t['b'],.1,e.precision(st['logp']))
    # Frozen source metric always uses the source prior, not target Hs.
    a=e.metric(h if budget and metric=='support' else st['h'][None],t if budget and metric=='support' else ref,st['logw'],.5)
    return m.scores(h,t['query'],a),float(torch.linalg.norm(h-st['h'][None]))
