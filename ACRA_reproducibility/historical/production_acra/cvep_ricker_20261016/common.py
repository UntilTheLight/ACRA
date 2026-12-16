"""Dataset-specific protocol wrapper. No upstream model architectures are changed."""
import hashlib,json,os
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
N_CLASSES=5;N_CHANNELS=8;SFREQ=500;N_TIMES=1100
KS=(0,1,2,3);TRAIN_KS=(1,3)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(d,indent=2),encoding='utf8');tmp.replace(p)
def indices(p,k):
    assert k in KS
    si=np.flatnonzero(p['block']<=k);qi=np.flatnonzero(p['block']>=11)
    assert len(si)==5*k and len(qi)==25
    assert not set(p['trial_ids'][si])&set(p['trial_ids'][qi])
    return si,qi
def load():
    m=json.loads((ROOT/'data/processed/manifest.json').read_text())
    assert m['status']=='complete' and m['protocol_sha256']==sha(ROOT/'PROTOCOL.md')
    assert m['sfreq']==SFREQ and m['window_samples']==N_TIMES and m['band_hz']==[1,60]
    assert sha(ROOT/'data/processed/codes.npy')==m['codes_sha256']
    raw={}
    for e in m['subjects']:
        path=ROOT/e['file'];assert sha(path)==e['sha256']
        with np.load(path) as z:p={key:z[key] for key in z.files}
        assert p['X'].shape==(75,N_CHANNELS,N_TIMES) and len(set(p['trial_ids']))==75
        assert np.isfinite(p['X']).all()
        for b in range(1,16):assert sorted(p['y'][p['block']==b])==list(range(5))
        for k in KS:indices(p,k)
        raw[e['subject']]=p
    assert sorted(raw)==list(range(1,25))
    return raw
def norm(x):
    x=np.asarray(x,dtype=np.float64);x=x-x.mean(-1,keepdims=True)
    return x/np.maximum(x.std(axis=(-1,-2),keepdims=True),1e-12)
def covariance(x):return np.einsum('nct,ndt->cd',x,x)/(len(x)*x.shape[-1])
def whitening(c):
    c=(c+c.T)/2+max(np.trace(c)/len(c)*.01,1e-12)*np.eye(len(c))
    v,u=np.linalg.eigh(c);return (u/np.sqrt(np.maximum(v,1e-12)))@u.T
def aligned_source(p,include_query=False):
    ix=np.flatnonzero(p['block']!=10 if include_query else p['block']<=9);x=norm(p['X'][ix]);w=whitening(covariance(x))
    return np.einsum('dc,nct->ndt',w,x).astype('float32'),p['y'][ix].copy()
def reference(raw,ids):
    return whitening(np.mean([covariance(norm(raw[s]['X'][raw[s]['block']<=9])) for s in ids],axis=0))
def episode(p,k,w0=None):
    si,qi=indices(p,k);q=norm(p['X'][qi])
    if k:
        s=norm(p['X'][si]);w=whitening(covariance(s));s=np.einsum('dc,nct->ndt',w,s).astype('float32')
    else:
        assert w0 is not None;s=np.empty((0,N_CHANNELS,N_TIMES),dtype='float32');w=w0
    return s,p['y'][si].copy(),np.einsum('dc,nct->ndt',w,q).astype('float32'),si,qi
def roles(target):
    source=[s for s in range(1,25) if s!=target]
    val=source[(target-1)%len(source)]
    return dict(target=target,source=source,validation=val,train=[s for s in source if s!=val],
                inner=[dict(held=g.tolist(),train=[s for s in source if s not in g]) for g in np.array_split(source,5)])
def row(p,target,k,method,z):
    si,qi=indices(p,k);z=np.asarray(z)
    assert z.shape==(25,N_CLASSES) and np.isfinite(z).all()
    return dict(subject=target,k=k,method=method,status='complete',y_pred=z.argmax(1).tolist(),scores=z.tolist(),
                support_ids=p['trial_ids'][si].tolist(),query_ids=p['trial_ids'][qi].tolist())
def regression(d,y,x):
    a=d[y].flatten(0,1);b=x.transpose(1,2).flatten(0,1)
    return a.T@a/len(a),a.T@b/len(a)
def design():
    bits=np.load(ROOT/'data/processed/codes.npy');assert bits.shape[0]==5 and np.isin(bits,[0,1]).all()
    times=np.arange(N_TIMES)/SFREQ;out=[]
    for code in bits:
        # One official code string; no duplication of the Thielen two-period input.
        events=np.arange(len(code))/60;change=np.diff(np.r_[0.,code]);columns=[]
        for sign in (1,-1):
            for lag in np.arange(0,.401,.02):
                dt=times[:,None]-events[None,:]-lag
                basis=np.exp(-.5*(dt/.012)**2)*(times[:,None]>=events[None,:])
                columns.append(basis@np.maximum(sign*change,0))
        out.append(np.stack(columns,1))
    d=torch.tensor(np.asarray(out,dtype='float32'));d/=d.square().mean((0,1)).sqrt().clamp_min(.05)
    return d
def provenance():
    return dict(protocol_sha256=sha(ROOT/'PROTOCOL.md'),data_manifest_sha256=sha(ROOT/'data/processed/manifest.json'),
                code_sha256={p.name:sha(p) for p in ROOT.glob('*.py')})
