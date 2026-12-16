"""Unchanged public classifiers; strict archived protocol and numeric GPU adapter."""
import os
for n in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(n,'2')
import argparse,json,time,resource
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from api import R,verify,public,dataset,sha
from backend import gpu_cov,GPUCov
METHODS=['public_lcmv_calibration','public_lcmv_pooled','public_transfer_lcmv_tau4']
def main(a):
 start=time.time();frozen=verify();D=dataset(a.dataset);P=public();ids=[s for s in D.ids if s!=a.target];roles=D.roles(a.target)
 assert a.target not in ids
 assert all(not set(z['train'])&set(z['held']) and a.target not in z['train']+z['held'] for z in roles['inner'])
 torch.set_num_threads(2);torch.cuda.reset_peak_memory_stats();torch.use_deterministic_algorithms(True)
 cache=R/'cache'/a.dataset;source=[];ys=[];means=[];src_cov=None;provenance={}
 for s in ids:
  meta=json.loads((cache/f's{s:02d}.json').read_text());assert meta['frozen_sha256']==frozen and meta['data_sha256']==D.manifest_sha
  for name,h in meta['files'].items():assert sha(cache/name)==h
  with np.load(cache/f's{s:02d}_source.npz') as z:source.append(z['X'].astype(np.float64));ys.append(z['y'])
  means.append(np.load(cache/f's{s:02d}_means.npy'))
  # Sequential sum preserves source order and upstream float32 mean semantics.
  cov=np.load(cache/f's{s:02d}_cov.npy',mmap_mode='r')
  if src_cov is None:src_cov=np.array(cov,copy=True)
  else:src_cov+=cov
  provenance[s]=dict(cache_sha256=sha(cache/f's{s:02d}.json'),trial_ids=meta['source_ids'])
 src_cov/=len(ids);src_means=np.mean(means,axis=0);X0=np.concatenate(source);y0=np.concatenate(ys);del source,ys,means
 classes=np.arange(D.classes);w0=D.reference(ids)
 clf0=P.LCMVBeamformer(classes).fit(X0,y0)
 params={};arrays={};rows=[];audits=[]
 for k in range(4):
  # Fit P from support or source only, never query. Keep original episode float32 output.
  pack=D.raw[a.target];si,qi=D.indices(pack,k)
  raw_s=D.C.norm(pack['X'][si]) if k else np.empty((0,8,D.raw[a.target]['X'].shape[-1]))
  w=D.C.whitening(D.C.covariance(raw_s)) if k else w0
  xs=np.einsum('dc,nct->ndt',w,raw_s).astype(np.float32).astype(np.float64);yy=pack['y'][si].copy()
  # Query remains absent until fit inputs and deterministic settings are final.
  clfs={}
  clfs[METHODS[0]]=P.LCMVBeamformer(classes).fit(xs,yy) if k else clf0
  clfs[METHODS[1]]=P.LCMVBeamformer(classes).fit(np.concatenate([X0,xs]),np.concatenate([y0,yy])) if k else clf0
  # Public TransferLCMV internally applies P. Supply already aligned protocol outputs and identity;
  # outer P saved separately, so the exact upstream arithmetic sees identical aligned float32 trials.
  transfer=P.TransferLCMV(classes,src_means,gpu_cov(src_cov),tau=4.)
  transfer.fit(xs,yy,np.eye(8));clfs[METHODS[2]]=transfer
  residual=GPUCov.last_residual
  raw_q=D.C.norm(pack['X'][qi]);xq=np.einsum('dc,nct->ndt',w,raw_q).astype(np.float32).astype(np.float64)
  # Byte identity with old episode support/query, not merely close.
  es,ey,eq,esi,eqi=D.C.episode(pack,k,w0 if not k else None)
  np.testing.assert_array_equal(xs,es);np.testing.assert_array_equal(xq,eq);np.testing.assert_array_equal(yy,ey)
  assert not set(pack['trial_ids'][si])&set(pack['trial_ids'][qi])
  for name,clf in clfs.items():
   score=np.asarray(clf.decision_function(xq));assert score.shape==(20,D.classes) and np.isfinite(score).all()
   np.testing.assert_allclose(clf.decision_function(xq[:1]),score[:1],atol=2e-10,rtol=2e-10)
   alt=xq.copy();alt[1:]*=100;np.testing.assert_allclose(clf.decision_function(alt)[:1],score[:1],atol=2e-10,rtol=2e-10)
   key=f'{name}_k{k}';arrays[key]=score;params[key+'_W']=getattr(clf,'W_');params[key+'_P']=w
   row=dict(key=key,method=name,k=k,subject=a.target,y_true=pack['y'][qi].tolist(),y_pred=score.argmax(1).tolist(),support_ids=pack['trial_ids'][si].tolist(),query_ids=pack['trial_ids'][qi].tolist())
   rows.append(row)
  params[f'k{k}_means']=src_means
  audits.append(dict(k=k,solve_relative_residual=residual,support_size=len(si),query_size=len(qi)))
  print('K_COMPLETE',a.dataset,a.target,k,round(time.time()-start,1),flush=True)
 prefix='smoke_' if a.smoke else ''
 for folder in ['scores','filters','results']:(R/(prefix+folder)/a.dataset).mkdir(parents=True,exist_ok=True)
 sp=R/(prefix+'scores')/a.dataset/f't{a.target:02d}.npz';fp=R/(prefix+'filters')/a.dataset/f't{a.target:02d}.npz';rp=R/(prefix+'results')/a.dataset/f't{a.target:02d}.json';assert not rp.exists()
 np.savez_compressed(sp,**arrays);np.savez_compressed(fp,**params)
 z=dict(status='complete',smoke=a.smoke,dataset=a.dataset,target=a.target,role=dict(train=ids,held=[a.target]),inner_roles=roles['inner'],source_records=provenance,rows=rows,numeric_audits=audits,
  audits=dict(target_excluded=True,source_pool_verified=True,no_query_fit=True,official_episode_byte_identical=True,support_query_disjoint=True,query_batch_isolation=True,public_source_unchanged=True),
  frozen_sha256=frozen,data_sha256=D.manifest_sha,codes_sha256=D.codes_sha,scores_sha256=sha(sp),filters_sha256=sha(fp),seconds=time.time()-start,peak_gpu_MB=torch.cuda.max_memory_allocated()/1e6,peak_RSS_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
 rp.write_text(json.dumps(z));print('FOLD_COMPLETE',a.dataset,a.target,len(rows),round(z['seconds'],1),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--target',required=True,type=int);p.add_argument('--smoke',action='store_true')
 with threadpool_limits(limits=2):main(p.parse_args())
