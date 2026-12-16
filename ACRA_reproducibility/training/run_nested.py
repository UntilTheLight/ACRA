"""Portable source-nested ACRA re-fit from protocol-preprocessed participant NPZs.

This is a new portability wrapper around exact archived training functions, not
the script that generated the published frozen outcomes. Query has no fit role.
Input NPZ: X [trials,8,time], y [trials] (zero-based official labels), block and
trial_ids. Supply the original frozen manifest and design with --input-dir.
"""
import argparse, hashlib, json, sys

from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from preprocessing.verify_inputs import verify as verify_processed_inputs
import numpy as np
import torch
import metric_ops as M
import spectral as N
from source_fit import train,schedule_for
from response_model import adapt,metric,precision

SEEDS=(71,172,273)
LAMBDAS=(None,.01,.1,1.,10.)
MIXES=(0.,.5,1.)

def norm(x):
    x=np.asarray(x,dtype='float64');x=x-x.mean(-1,keepdims=True)
    return x/np.maximum(x.std(axis=(-1,-2),keepdims=True),1e-12)
def cov(x):return np.einsum('nct,ndt->cd',x,x)/(len(x)*x.shape[-1])
def whitening(c):
    c=(c+c.T)/2+max(np.trace(c)/len(c)*.01,1e-12)*np.eye(len(c))
    v,u=np.linalg.eigh(c);return (u/np.sqrt(np.maximum(v,1e-12)))@u.T
def align(x,w):return torch.tensor(np.einsum('dc,nct->ndt',w,norm(x)).astype('float32'))
def sufficient(x,d,y):
    f=d[y].flatten(0,1);v=x.transpose(1,2).flatten(0,1)
    return dict(g=f.T@f/len(f),b=f.T@v/len(f),xx=v.T@v/len(f))
def indices(p,k,ds):
    si=np.flatnonzero(p['block']<=k)
    qi=np.flatnonzero(p['block']==5 if ds=='thielen' else p['block']>=11)
    assert len(qi)==20 and not set(p['trial_ids'][si])&set(p['trial_ids'][qi])
    return si,qi
def task(p,k,d,w0,ds,training=False,weight=None):
    si,qi=indices(p,k,ds);w=whitening(cov(norm(p['X'][si]))) if k else w0
    assert w is not None
    s=align(p['X'][si],w) if k else torch.empty(0,8,d.shape[1])
    q=align(p['X'][qi],w)
    if weight is not None:
        s=N.transform(s,weight,-1) if k else s;q=N.transform(q,weight,-1)
    t=sufficient(s,d,p['y'][si]) if k else dict(g=torch.zeros(42,42),b=torch.zeros(42,8),xx=torch.zeros(8,8))
    t['query']=M.stats(q,d)
    if training:
        t.update(pool=M.stats(torch.cat([s,q]),d),py=torch.tensor(np.r_[p['y'][si],p['y'][qi]]),qy=torch.tensor(p['y'][qi]))
    return t
def people(raw,ids,d,ds):
    out={};early=3 if ds=='thielen' else 9
    for s in ids:
        p=raw[s];ix=np.flatnonzero(p['block']<=early);w=whitening(cov(norm(p['X'][ix])))
        st=sufficient(align(p['X'][ix],w),d,p['y'][ix])
        out[s]=dict(g=st['g'],b=st['b'],tasks={k:task(p,k,d,None,ds,True) for k in (1,3)})
    return out
def role_fit(raw,ids,d,ds,device):
    early=3 if ds=='thielen' else 9
    w0=whitening(np.mean([cov(norm(raw[s]['X'][raw[s]['block']<=early])) for s in ids],0))
    pp=people(raw,ids,d,ds);states={}
    for seed in SEEDS:
        torch.manual_seed(seed)
        states[str(seed)]=train(pp,ids,'lag_meta',device,schedule_for(ids,seed))[0][-1]
    psds=[]
    for s in ids:
        p=raw[s];pair=[]
        for block in (1,2):
            ix=[int(np.flatnonzero((p['block']==block)&(p['y']==c))[0]) for c in range(len(d))]
            pair.append(np.einsum('dc,nct->ndt',w0,norm(p['X'][ix])))
        psds.append(N.spectrum((pair[0]-pair[1])/np.sqrt(2)).mean((0,1)))
    ww=N.weights({'noise':np.mean(psds,0)},d.numpy(),512 if ds=='thielen' else 500)[0]['noise']
    weight=torch.tensor(ww);dw=N.transform(d,weight,1);refs=[]
    for s in ids:
        p=raw[s];ix=np.flatnonzero(p['block']<=3);w=whitening(cov(norm(p['X'][ix])))
        refs.append(sufficient(N.transform(align(p['X'][ix],w),weight,-1),dw,p['y'][ix]))
    reference={key:torch.stack([r[key] for r in refs]).mean(0)[None] for key in ('g','b','xx')}
    return dict(format='acra_single_A_v1',dataset=ds,design=d,weight=ww,source_ea=w0,
                reference=reference,states=states,source_ids=ids),dw
def scores(bundle,dw,p,k,ch,seed,ds):
    t=task(p,k,dw,bundle['source_ea'],ds,weight=torch.tensor(bundle['weight']))
    t={**{key:t[key][None] for key in ('g','b','xx')},
       'query':{key:v if key=='design' else v[None] for key,v in t['query'].items()}}
    st=bundle['states'][str(seed)]
    h=adapt(st['h'],t['g'],t['b'],ch['strength'],precision(st['logp'])) if k else st['h'][None]
    a=metric(h,t if k else bundle['reference'],st['logw'],ch['mix'])
    return M.scores(h,t['query'],a)[0].detach().numpy()
def load_inputs(folder,ds,verification='historical-file'):
    verify_processed_inputs(folder,ds,verification,require_complete=True)
    manifest=json.loads((folder/'processed_manifest.json').read_text())
    d=torch.tensor(np.load(folder/'design.npy'));raw={}
    for row in manifest['subjects']:
        name=Path(row['file']).name;p=folder/name
        with np.load(p) as z:raw[row['subject']]={key:z[key] for key in z.files}
        assert raw[row['subject']]['X'].shape[-2:]==(8,2150 if ds=='thielen' else 1100)
    assert len(raw)==(30 if ds=='thielen' else 12)
    return raw,d
def main(a):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    raw,d=load_inputs(a.input_dir,a.dataset,a.input_verification);sources=[s for s in sorted(raw) if s!=a.target]
    out=a.output_dir;out.mkdir(parents=True,exist_ok=False)
    grids={k:[] for k in range(4)};choices={};roles=[]
    configs={k:[dict(strength=l,mix=m) for l in (LAMBDAS if k else (None,)) for m in MIXES] for k in range(4)}
    for i,held in enumerate(np.array_split(sources,5)):
        held=held.tolist();ids=[s for s in sources if s not in held]
        assert a.target not in ids+held and not set(ids)&set(held)
        bundle,dw=role_fit(raw,ids,d,a.dataset,torch.device(a.device));roles.append(dict(train=ids,held=held))
        for k in range(4):
            rows=[]
            for s in held:
                _,qi=indices(raw[s],k,a.dataset);truth=raw[s]['y'][qi]
                rows.append([np.mean([int((scores(bundle,dw,raw[s],k,ch,seed,a.dataset).argmax(-1)==truth).sum()) for seed in SEEDS]) for ch in configs[k]])
            grids[k].extend(rows)
        print('inner',i,'complete',flush=True)
    for k in range(4):
        ix=int(np.asarray(grids[k]).mean(0).argmax());choices[str(k)]=configs[k][ix]
    # Choices are fixed before outer-target task materialization.
    bundle,dw=role_fit(raw,sources,d,a.dataset,torch.device(a.device))
    bundle.update(choices=choices,target=a.target,portability_wrapper=True,
                  preprocessing_included=True,input_verification=a.input_verification,provenance={'inner_roles':roles})
    torch.save(bundle,out/'state.pt')
    rows=[]
    for k in range(4):
        si,qi=indices(raw[a.target],k,a.dataset)
        for seed in SEEDS:
            z=scores(bundle,dw,raw[a.target],k,choices[str(k)],seed,a.dataset)
            rows.append(dict(k=k,seed=seed,scores=z.tolist(),y_true=raw[a.target]['y'][qi].tolist(),support_ids=raw[a.target]['trial_ids'][si].tolist(),query_ids=raw[a.target]['trial_ids'][qi].tolist()))
    (out/'result.json').write_text(json.dumps(dict(dataset=a.dataset,target=a.target,choices=choices,rows=rows,source_ids=sources,inner_roles=roles,query_fit=False),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',choices=['thielen','cv100'],required=True);p.add_argument('--input-dir',type=Path,required=True);p.add_argument('--target',type=int,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--device',default='cpu');p.add_argument('--input-verification',choices=['historical-file','array-exact'],default='historical-file',help='Historical compressed-file SHA by default; array-exact explicitly accepts regenerated containers only when every dtype, shape and decompressed byte matches the frozen reference');main(p.parse_args())
