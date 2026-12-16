"""CPU NumPy deployment for the current temporal code-response model.

No source training, SSH, GPU, query-batch statistics or target TTA. Parameters
must come from one locked source role. Known preprocessing/EA/MAP/correlation
formulas; this portability implementation is not claimed as an innovation.
"""
import numpy as np

def normalize_trials(x):
    x=np.asarray(x,dtype=np.float64);x=x-x.mean(-1,keepdims=True)
    return x/np.maximum(x.std(axis=(-1,-2),keepdims=True),1e-12)

def whitening(c):
    c=(c+c.T)/2+max(np.trace(c)/len(c)*.01,1e-12)*np.eye(len(c))
    values,vectors=np.linalg.eigh(c)
    return (vectors/np.sqrt(np.maximum(values,1e-12)))@vectors.T

def transform(x,weight,axis):
    if weight is None:return x
    shape=[1]*x.ndim;shape[axis]=len(weight)
    return np.fft.irfft(np.fft.rfft(x,axis=axis)*np.asarray(weight).reshape(shape),n=x.shape[axis],axis=axis)

class Decoder:
    def __init__(self,design,h,logp,logw,source_ea,source_reference,weight,strength,mix):
        self.design=transform(np.asarray(design,dtype=np.float64),weight,1)
        self.prior=np.asarray(h,dtype=np.float64).copy();self.logp=np.asarray(logp,dtype=np.float64).copy();self.logw=np.asarray(logw,dtype=np.float64).copy()
        self.source_ea=np.asarray(source_ea,dtype=np.float64).copy();self.reference={k:np.asarray(v,dtype=np.float64).copy() for k,v in source_reference.items()};self.weight=weight
        self.strength=strength;self.mix=mix;self.ea=None;self.h=None;self.a=None;self.templates=None

    def align(self,x):
        xx=normalize_trials(x);xx=np.einsum('dc,nct->ndt',self.ea,xx).astype('float32').astype('float64')
        return transform(xx,self.weight,-1)

    def fit(self,support=None,labels=None):
        if support is None or len(support)==0:
            self.ea=self.source_ea.copy();h=self.prior.copy();ref=self.reference
            g,b,xx=[np.asarray(ref[key])[0] for key in ('g','b','xx')]
        else:
            s=normalize_trials(support);self.ea=whitening(np.einsum('nct,ndt->cd',s,s)/(len(s)*s.shape[-1]));x=self.align(support)
            y=np.asarray(labels,dtype=np.int64);f=self.design[y].reshape(-1,len(self.prior));v=x.transpose(0,2,1).reshape(-1,self.prior.shape[1]);g=f.T@f/len(f);b=f.T@v/len(f);xx=v.T@v/len(f);h=self.prior.copy()
            if self.strength is not None:
                z=2*np.tanh(self.logp);p=np.diag(np.exp(z-z.mean()));h+=np.linalg.solve(g+self.strength*p,b-g@h)
        weights=np.exp(self.logw-self.logw.max());weights*=len(weights)/weights.sum();a=np.diag(weights)
        if self.mix:
            residual=xx-h.T@b-b.T@h+h.T@g@h;residual=(residual+residual.T)/2;scale=max(np.trace(residual)/len(weights),1e-5);precision=np.linalg.inv(.9*residual+.1*scale*np.eye(len(weights)));precision/=max(np.trace(precision)/len(weights),1e-5)
            a=(1-self.mix)*a+self.mix*precision*np.sqrt(weights[:,None]*weights[None,:])
        self.h=h;self.a=a;d=self.design-self.design.mean(1,keepdims=True);templates=d@h;self.templates=templates@a;self.template_norm=np.sum(self.templates*templates,axis=(1,2)).clip(1e-10)
        return self

    def score(self,query):
        assert self.templates is not None,'call fit with source-only or support-only inputs'
        x=self.align(query);x-=x.mean(-1,keepdims=True);numerator=np.einsum('nct,ktc->nk',x,self.templates,optimize=True);qnorm=np.einsum('nct,cd,ndt->n',x,self.a,x,optimize=True).clip(1e-10)
        return 10*numerator/np.sqrt(qnorm[:,None]*self.template_norm[None])

    def predict(self,query):return self.score(query).argmax(-1)
