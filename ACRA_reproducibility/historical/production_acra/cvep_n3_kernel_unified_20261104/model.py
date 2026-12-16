"""Matched first/second-order scores with support-only affine bank transfer."""
import torch

METHODS=('cosine','squared_cosine','mean_kernel','sample_kernel','repeat_kernel',
         'shuffled_kernel','reverse_kernel','repeat_static')
BETAS=(0.,.5,1.)
LAMBDAS=(None,.01,.1,1.,10.)
MIXES=(0.,.5,1.)

def geometry(d):
    d=d.double()-d.double().mean(1,keepdim=True)
    return dict(j=d.transpose(-1,-2)@d)

def positive(k):
    v,u=torch.linalg.eigh((k+k.T)/2)
    return (u*v.clamp_min(0))@u.T

def transfer(h,ha,hb,g,b,lam,p):
    """Every affine sample equals its own prior-anchored regression solution."""
    h,ha,hb=h.double(),ha.double(),hb.double()
    if lam is None:return h,ha,hb
    g,b,p=g.double(),b.double(),p.double()
    lhs=g+lam*p
    hs=h+torch.linalg.solve(lhs,b-g@h)
    f=torch.linalg.solve(lhs,lam*p)
    return hs,hs+f@(ha-h),hs+f@(hb-h)

def kernel_scores(k,a,stat,g):
    cr,cov=stat['cross'][0].double(),stat['cov'][0].double()
    num=torch.einsum('nkpc,pr,nkrd,cd->nk',cr,k,cr,a)
    ac=a@cov;qn=torch.einsum('ncd,ndc->n',ac,ac).clamp_min(1e-12)
    kj=k@g['j'];tn=torch.einsum('kpr,krp->k',kj,kj).clamp_min(1e-12)
    return 10*num/(qn[:,None]*tn[None]).sqrt()

def raw_scores(st,t,ref,k,lam,mix,bank,g,E,score_fn):
    h=st['h']
    if k:
        hh=E.adapt(h,t['g'],t['b'],lam,E.precision(st['logp']))
        aa=E.metric(hh,t,st['logw'],mix)
    else:
        hh=h[None];aa=E.metric(hh,ref,st['logw'],mix)
    base=score_fn(hh,t['query'],aa)[0].double()
    a=aa[0].double();hs=hh[0].double()
    ha,hb=bank['half_a'].double(),bank['half_b'].double()
    if k:
        exact,ha,hb=transfer(h,ha,hb,t['g'][0],t['b'][0],lam,E.precision(st['logp']))
        torch.testing.assert_close(hs,exact,atol=2e-4,rtol=2e-4)
    sample=(ha@a@ha.transpose(-1,-2)+hb@a@hb.transpose(-1,-2)).mean(0)/2
    repeat=positive((ha@a@hb.transpose(-1,-2)+hb@a@ha.transpose(-1,-2)).mean(0)/2)
    sh=hb.roll(1,0)
    shuffled=positive((ha@a@sh.transpose(-1,-2)+sh@a@ha.transpose(-1,-2)).mean(0)/2)
    oa,ob=bank['half_a'].double(),bank['half_b'].double()
    static=positive((oa@a@ob.transpose(-1,-2)+ob@a@oa.transpose(-1,-2)).mean(0)/2)
    ix=torch.arange(len(h),device=h.device).reshape(2,-1).flip(1).flatten()
    kernels=dict(mean_kernel=hs@a@hs.T,sample_kernel=sample,repeat_kernel=repeat,
                 shuffled_kernel=shuffled,reverse_kernel=repeat[ix][:,ix],repeat_static=static)
    out=dict(cosine=base,squared_cosine=base.square()/10)
    out.update({name:kernel_scores(kk,a,t['query'],g) for name,kk in kernels.items()})
    assert all(torch.isfinite(v).all() for v in out.values())
    return out

def configs(k):
    return [dict(strength=lam,mix=mix,beta=beta) for lam in (LAMBDAS if k else (None,))
            for mix in MIXES for beta in BETAS]

def fused(out,name,beta):return out['cosine']+beta*(out[name]-out['cosine'])
