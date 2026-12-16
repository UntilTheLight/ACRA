"""Numerical backend only; public classifier/source bytes remain unchanged."""
import numpy as np
import torch

class GPUCov(np.ndarray):
    __array_priority__=1000
    last_residual=None
    def __array_function__(self,func,types,args,kwargs):
        if func is np.linalg.solve:
            a,b=(np.asarray(x) for x in args)
            aa=torch.as_tensor(a,dtype=torch.float64,device='cuda');bb=torch.as_tensor(b,dtype=torch.float64,device='cuda')
            x=torch.linalg.solve(aa,bb)
            GPUCov.last_residual=float((aa@x-bb).norm()/bb.norm().clamp_min(1e-30))
            assert GPUCov.last_residual<1e-7
            out=x.cpu().numpy();del aa,bb,x
            return out
        return super().__array_function__(func,types,args,kwargs)

def gpu_cov(x):return np.asarray(x).view(GPUCov)
