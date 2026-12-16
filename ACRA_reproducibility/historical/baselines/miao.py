"""Fixed unchanged official estimators; archived EEG protocol adapter."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(key,'1')
import argparse, hashlib, importlib.util, json, pickle, sys, time, traceback
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
BASE=Path('/home/cn/chenneng')

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p,name):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
def verify():
    plan=json.loads((ROOT/'frozen_plan.json').read_text())
    assert all(sha(ROOT/n)==h for n,h in plan['files'].items()),'Frozen scientific files changed'
    return sha(ROOT/'frozen_plan.json')
def dataset(name):
    if name=='thielen': return load(BASE/'cvep_n3_ablation_20261019/run.py','miao_old_thielen').Data('thielen')
    return load(BASE/'cvep_cv100_strict_20261029/dataset.py','miao_old_cv100').N3Data(alignment='EA')
def official(): return load(ROOT/'upstream/fewshotWN.py','miao_pinned_official')
def stimulus(d):
    if d.name=='thielen':
        bits=loadmat(d.stage/'data/resources/mgold_61_6521_flip_balanced_20.mat')['codes'].T
        bits=np.tile(bits,(1,2));fs=512;T=2150
    else:
        bits=np.load(d.C.ROOT/'data/processed/codes.npy');fs=500;T=1100
    # Fixed archived public-comparator frame edge convention, no retiming search.
    edges=np.round(np.arange(bits.shape[1])*(fs/60)).astype(int)
    ix=np.clip(np.searchsorted(edges,np.arange(T),'right')-1,0,bits.shape[1]-1)
    out=bits[:,ix].astype(float);assert out.shape==(d.classes,T)
    return out,fs,T
def source(d,ids,alignment):
    early=[];ey=[];speller=[];py=[];records={}
    for person in ids:
        p=d.raw[person];ei=np.flatnonzero(p['block']<=(3 if d.name=='thielen' else 9))
        qi=d.indices(p,0)[1];union=np.concatenate([ei,qi]);assert len(set(union))==len(union)
        xx=d.C.norm(p['X'][union]);w=d.C.whitening(d.C.covariance(xx[:len(ei)])) if alignment=='EA' else np.eye(8)
        aligned=np.einsum('dc,nct->ndt',w,xx).astype('float32').astype('float64')
        early.append(aligned[:len(ei)]);ey.append(p['y'][ei]);speller.append(aligned[len(ei):]);py.append(p['y'][qi])
        records[str(person)]=dict(early_ids=p['trial_ids'][ei].tolist(),speller_ids=p['trial_ids'][qi].tolist(),ea_fit_ids=p['trial_ids'][ei].tolist(),transform_apply_ids=p['trial_ids'][union].tolist())
    return np.stack(early),np.stack(ey),np.stack(speller),np.stack(py),records
def episode(d,t,k,alignment,ref):
    p=d.raw[t];si,qi=d.indices(p,k)
    s=d.C.norm(p['X'][si]) if k else np.empty((0,8,p['X'].shape[-1]))
    w=d.C.whitening(d.C.covariance(s)) if k and alignment=='EA' else ref
    out=np.einsum('dc,nct->ndt',w,s).astype('float32').astype('float64')
    return out,p['y'][si].copy(),si,qi,w

def main(a):
    started=time.time();plan=verify();D=dataset(a.dataset);P=official();stim,fs,T=stimulus(D)
    target=a.target;ids=[s for s in D.ids if s!=target];assert target not in ids
    rows=[];scores={};models={};source_records={};ref=D.reference(ids)
    for alignment in ('EA','none'):
        sx,sy,px,py,records=source(D,ids,alignment);source_records[alignment]=records
        for k in range(4):
            s,y,si,qi,w=episode(D,target,k,alignment,ref if alignment=='EA' else np.eye(8))
            assert not set(D.raw[target]['trial_ids'][si])&set(D.raw[target]['trial_ids'][qi])
            for method in ('TTCA','TTstCCA'):
                key=f'{method}_{alignment}_k{k}'
                row=dict(key=key,method=method,alignment=alignment,k=k,subject=target)
                if k==0 and method=='TTstCCA':
                    rows.append(dict(**row,status='unsupported',reason='Official response-combination fit requires target calibration'));continue
                try:
                    begin=time.time()
                    if method=='TTCA':
                        clf=P.TTCA(stim,stim,srate=fs,winLEN=(T-round(.14*fs))/fs,labels_test=np.arange(D.classes),tmax=.16,n_band=2,bandmethod=3,jitter=1,filterlearn=False)
                        xx,yy=(sx.reshape(-1,8,T),sy.flatten()) if k==0 else (s,y)
                    else:
                        clf=P.TTstCCA(stim,stim,sx.copy(),sy.copy(),px.copy(),py.copy(),srate=fs,winLEN=(T-round(.14*fs))/fs,tmax=.16)
                        xx,yy=s,y
                    # Target query values do not enter this fit call.
                    clf.fit(xx.copy(),yy.copy());fit_seconds=time.time()-begin
                    q=np.einsum('dc,nct->ndt',w,D.C.norm(D.raw[target]['X'][qi])).astype('float32').astype('float64')
                    frozen=hashlib.sha256(pickle.dumps(clf,protocol=5)).hexdigest()
                    begin=time.time();pred=clf.predict(q.copy());z=clf.corrmatrix.copy();predict_seconds=time.time()-begin
                    assert z.shape==(20,D.classes) and np.isfinite(z).all()
                    np.testing.assert_array_equal(pred,z.argmax(1))
                    first=clf.predict(q[:1].copy());np.testing.assert_array_equal(first,pred[:1]);np.testing.assert_allclose(clf.corrmatrix,z[:1],atol=1e-12,rtol=1e-12)
                    alt=q.copy();alt[1:]*=71
                    clf.predict(alt);np.testing.assert_allclose(clf.corrmatrix[:1],z[:1],atol=1e-12,rtol=1e-12)
                    scores[key]=z
                    # Store actual upstream object for audit; no retraining needed.
                    models[key]=clf
                    row.update(status='complete',y_true=D.raw[target]['y'][qi].tolist(),y_pred=pred.tolist(),support_ids=D.raw[target]['trial_ids'][si].tolist(),query_ids=D.raw[target]['trial_ids'][qi].tolist(),fit_seconds=fit_seconds,predict_seconds=predict_seconds,fit_state_sha256=frozen,query_batch_isolation=True)
                except Exception:
                    row.update(status='failed',error=traceback.format_exc());print('MODEL_FAILURE',key,row['error'],flush=True)
                rows.append(row)
                print('METHOD_COMPLETE',a.dataset,target,key,row['status'],round(time.time()-started,1),flush=True)
    prefix='smoke_' if a.smoke else ''
    paths={n:ROOT/(prefix+n)/a.dataset/f't{target:02d}.{ext}' for n,ext in [('results','json'),('scores','npz'),('models','pickle')]}
    for p in paths.values():p.parent.mkdir(parents=True,exist_ok=True)
    assert not paths['results'].exists()
    np.savez_compressed(paths['scores'],**scores)
    with paths['models'].open('wb') as f:pickle.dump(models,f,protocol=5)
    out=dict(status='complete',dataset=a.dataset,target=target,role=dict(train=ids,held=[target]),rows=rows,source_records=source_records,seconds=time.time()-started,plan_sha256=plan,source_sha256=sha(ROOT/'upstream/fewshotWN.py'),data_sha256=D.manifest_sha,codes_sha256=D.codes_sha,scores_sha256=sha(paths['scores']),models_sha256=sha(paths['models']),effective_samples=T-round(.14*fs),acquired_samples=T,fs=fs,smoke=a.smoke)
    paths['results'].write_text(json.dumps(out,indent=2));print('FOLD_COMPLETE',a.dataset,target,len(rows),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['thielen','cv100'],required=True);p.add_argument('--target',type=int,required=True);p.add_argument('--smoke',action='store_true')
    with threadpool_limits(limits=1):main(p.parse_args())
