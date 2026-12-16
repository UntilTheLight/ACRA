"""One public SubjectStats per source; a cache is not an outer model."""
import os
for n in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(n,'2')
import argparse,json,time
import numpy as np
from threadpoolctl import threadpool_limits
from api import R,verify,public,dataset,sha
def main(a):
 start=time.time();frozen=verify();D=dataset(a.dataset);P=public();s=a.subject;p=D.raw[s]
 early=p['block']<=(3 if a.dataset=='thielen' else 9);ix=np.flatnonzero(p['block']!=(4 if a.dataset=='thielen' else 10))
 w=D.C.whitening(D.C.covariance(D.C.norm(p['X'][early])))
 x=np.einsum('dc,nct->ndt',w,D.C.norm(p['X'][ix])).astype(np.float32);y=p['y'][ix].copy()
 assert len(ix)==len(x);assert set(np.unique(y))==set(range(D.classes))
 st=P.SubjectStats(x.astype(np.float64),y,np.arange(D.classes))
 out=R/'cache'/a.dataset;out.mkdir(exist_ok=True,parents=True)
 np.save(out/f's{s:02d}_cov.npy',st.cov);np.save(out/f's{s:02d}_means.npy',st.means)
 np.savez(out/f's{s:02d}_source.npz',X=x,y=y,trial_ids=p['trial_ids'][ix])
 cov=D.C.covariance(D.C.norm(p['X'][early]));np.save(out/f's{s:02d}_ea_cov.npy',cov)
 names=[f's{s:02d}_{n}' for n in ['cov.npy','means.npy','source.npz','ea_cov.npy']]
 z=dict(status='complete',dataset=a.dataset,subject=s,source_ids=p['trial_ids'][ix].tolist(),source_blocks=sorted(np.unique(p['block'][ix]).tolist()),frozen_sha256=frozen,data_sha256=D.manifest_sha,codes_sha256=D.codes_sha,
  source_shape=list(x.shape),covariance_shape=list(st.cov.shape),files={n:sha(out/n) for n in names},seconds=time.time()-start)
 (out/f's{s:02d}.json').write_text(json.dumps(z));print('PREP_COMPLETE',a.dataset,s,round(z['seconds'],1),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--subject',required=True,type=int)
 with threadpool_limits(limits=2):main(p.parse_args())
