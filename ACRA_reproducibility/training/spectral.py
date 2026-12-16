"""Known temporal GLS weighting as a mechanism control, not a novelty claim."""
import numpy as np
import torch
from scipy.ndimage import convolve1d

METHODS=('identity_cosine','noise_cosine','pooled_cosine','signal_cosine','scrambled_noise_cosine','identity_repeat','noise_repeat')
SEEDS=(71,172,273);LAMBDAS=(None,.01,.1,1.,10.);MIXES=(0.,.5,1.);BETAS=(0.,.5,1.)

def configs(k):return [dict(strength=l,mix=m,beta=b) for l in (LAMBDAS if k else (None,)) for m in MIXES for b in BETAS]

def spectrum(x):
    x=np.asarray(x,dtype='float64');x=x-x.mean(-1,keepdims=True);win=np.hanning(x.shape[-1])
    return abs(np.fft.rfft(x*win,axis=-1))**2/np.sum(win**2)

def weights(powers,design,rate):
    times=design.shape[1];freq=np.fft.rfftfreq(times,1/rate);band=(freq>=1)&(freq<=60)
    radius=round(2*times/rate);taper=radius+1-abs(np.arange(-radius,radius+1));taper=taper/taper.sum()
    out={};diag={};dc=design.astype('float64')-design.astype('float64').mean(1,keepdims=True)
    energy=np.sum(dc**2)
    for name,psd in powers.items():
        p=convolve1d(psd,taper,mode='reflect');floor=.1*p[band].mean();w=1/np.sqrt(.9*p+floor)
        if name=='scrambled_noise':
            w=w.copy();w[band]=np.random.default_rng(914).permutation(w[band])
        new=np.fft.irfft(np.fft.rfft(dc,axis=1)*w[None,:,None],n=times,axis=1)
        w*=np.sqrt(energy/np.sum(new**2));assert np.isfinite(w).all() and (w>0).all()
        out[name]=w.astype('float32');diag[name]=dict(min_weight=float(w.min()),max_weight=float(w.max()),max_min_ratio=float(w.max()/w.min()),mean_noise_band=float(p[band].mean()))
    return out,diag

def transform(x,w,axis):
    shape=[1]*x.ndim;shape[axis]=len(w)
    return torch.fft.irfft(torch.fft.rfft(x,dim=axis)*w.reshape(shape),n=x.shape[axis],dim=axis)

def score(st,t,ref,k,lam,mix,bank,geometry,E,M,N,repeat):
    if repeat:
        z=N.raw_scores(st,t,ref,k,lam,mix,bank,geometry,E,M.scores)
        return z['cosine'],z['repeat_kernel']
    hs=E.adapt(st['h'],t['g'],t['b'],lam,E.precision(st['logp'])) if k else st['h'][None]
    a=E.metric(hs,t if k else ref,st['logw'],mix);base=M.scores(hs,t['query'],a)[0].double()
    return base,base

def method_weight(name):
    return 'identity' if name.startswith('identity_') else name.removesuffix('_cosine').removesuffix('_repeat')
