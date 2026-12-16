"""New calibration points; public architectures and previous stage files untouched."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sys, argparse, json, hashlib, importlib, time, traceback
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
N2=BASE/'cvep_n2_public_20261013'
N3=BASE/'cvep_n3_metric_20261014'
DATA=N2/'data/processed'
OUT=ROOT/'results'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2),encoding='utf-8');tmp.replace(p)

def load():
    man=json.loads((DATA/'manifest.json').read_text())
    assert man['sfreq']==512 and man['window_samples']==2150 and man['band_hz']==[1,60]
    raw={}
    for e in man['subjects']:
        p=DATA/f"sub-{e['subject']:02d}.npz";assert sha(p)==e['sha256']
        with np.load(p) as f:raw[e['subject']]={k:f[k] for k in f.files}
        z=raw[e['subject']];assert z['X'].shape==(100,8,2150)
        assert len(set(z['trial_ids']))==100
        for b in range(1,6):assert sorted(z['y'][z['block']==b])==list(range(20))
    assert sorted(raw)==list(range(1,31))
    return raw

def norm(x):
    x=np.asarray(x,dtype=np.float64);x=x-x.mean(-1,keepdims=True)
    return x/np.maximum(x.std(axis=(-1,-2),keepdims=True),1e-12)
def covariance(x): return np.einsum('nct,ndt->cd',x,x)/(len(x)*x.shape[-1])
def whitening(c):
    c=(c+c.T)/2+max(np.trace(c)/len(c)*.01,1e-12)*np.eye(len(c))
    v,u=np.linalg.eigh(c);return (u/np.sqrt(np.maximum(v,1e-12)))@u.T
def reference(raw,subjects):
    return whitening(np.mean([covariance(norm(raw[s]['X'][raw[s]['block']<=3])) for s in subjects],axis=0))
def indices(p,k):
    assert k in (0,1,2,3)
    si=np.flatnonzero(p['block']<=k);qi=np.flatnonzero(p['block']==5)
    assert len(si)==20*k and len(qi)==20 and not set(p['trial_ids'][si])&set(p['trial_ids'][qi])
    return si,qi
def episode(p,k,w0=None):
    si,qi=indices(p,k)
    q=norm(p['X'][qi])
    if k:
        s=norm(p['X'][si]);w=whitening(covariance(s));s=np.einsum('dc,nct->ndt',w,s).astype('float32')
    else:
        assert w0 is not None;s=np.empty((0,8,2150),dtype='float32');w=w0
    return s,p['y'][si].copy(),np.einsum('dc,nct->ndt',w,q).astype('float32'),si,qi
def row(p,target,k,method,z):
    si,qi=indices(p,k);z=np.asarray(z)
    assert z.shape==(20,20) and np.isfinite(z).all()
    return dict(subject=target,k=k,method=method,status='complete',y_pred=z.argmax(-1).tolist(),
                scores=z.tolist(),support_ids=p['trial_ids'][si].tolist(),query_ids=p['trial_ids'][qi].tolist())

def neural(stage,kind,names,targets):
    stage=BASE/stage;os.chdir(stage)
    sys.path[:0]=[str(stage),str(stage/'vendor/site'),str(stage/'vendor/neuro-green')]
    if kind=='tslib':
        sys.path.insert(0,str(stage/'protocol_code'))
        runner=importlib.import_module('tslib_loso');make=runner.make
        infer=runner.infer;adapt=runner.adapt
        tensor=lambda x:torch.tensor(x.transpose(0,2,1).copy())
        ckdir=stage/'results/checkpoints';prefix=''
    else:
        runner=importlib.import_module('neural_run');make=lambda n:runner.construct(n).cuda()
        infer=runner.inference;adapt=runner.adapt;tensor=lambda x:torch.tensor(x)
        ckdir=stage/'results/neural_models';prefix='neural_'
    raw=load();torch.set_num_threads(2)
    for name in names:
        for target in targets:
            dest=OUT/f'{kind}_{name}_t{target:02d}.json'
            if dest.exists() and json.loads(dest.read_text()).get('status')=='predictions_complete_unscored':continue
            start=time.time();old=json.loads((stage/f'results/{prefix}{name}_t{target:02d}.json').read_text())
            ck=ckdir/f'{name}_t{target:02d}.pt';assert sha(ck)==old['checkpoint_sha256']
            assert target not in old['source'] and old['validation'] not in old['source']
            assert sorted(old['source']+[old['validation'],target])==list(range(1,31))
            state=torch.load(ck,map_location='cpu',weights_only=False)
            if kind=='tslib':
                cfg=state['config'];cfg['device']='cuda'
                runner.config=lambda:SimpleNamespace(**cfg)
                public=stage/'vendor/Time-Series-Library/models'/f'{name}.py'
                assert sha(public)==old['upstream_model_sha256']
            model=make(name);rows=[];selection={};audits=[]
            try:
                # First ensure unchanged old k1 predictions are exactly recoverable.
                ch=old['choices']['1'];model.load_state_dict(state['states'][ch['index']])
                s,sy,q,_,_=episode(raw[target],1);a=adapt(model,tensor(s),torch.tensor(sy),ch['adapt'])
                z=infer(a,tensor(q)).numpy();del a
                previous=next(r for r in old['rows'] if r['k']==1 and r['method'].endswith('support_adapted'))
                np.testing.assert_allclose(z,previous['scores'],rtol=1e-4,atol=1e-4)
                audits.append('old_k1_checkpoint_prediction_replay_passed')
                w0=reference(raw,old['source'])
                for k in (0,2):
                    vs,vy,vq,_,vqi=episode(raw[old['validation']],k,w0)
                    counts=(0,) if k==0 else (0,5,20)
                    grid=np.empty((len(state['states']),len(counts)))
                    for ei,st in enumerate(state['states']):
                        model.load_state_dict(st)
                        for ai,n in enumerate(counts):
                            a=adapt(model,tensor(vs),torch.tensor(vy),n)
                            vz=infer(a,tensor(vq)).numpy();del a
                            grid[ei,ai]=np.mean(vz.argmax(1)==raw[old['validation']]['y'][vqi])
                    ei,ai=np.unravel_index(grid.argmax(),grid.shape)
                    selection[k]=dict(index=int(ei),adapt=counts[ai],held_grid=grid.tolist(),
                                      reference_subjects=old['source'])
                    model.load_state_dict(state['states'][ei]);s,sy,q,_,_=episode(raw[target],k,w0)
                    a=adapt(model,tensor(s),torch.tensor(sy),counts[ai]);z=infer(a,tensor(q)).numpy();del a
                    rows.append(row(raw[target],target,k,f'{name}_strict_zero' if k==0 else f'{name}_support_adapted',z))
                result=dict(status='predictions_complete_unscored',rows=rows,selection=selection,audits=audits,
                            checkpoint_sha256=sha(ck),source=old['source'],validation=old['validation'])
            except Exception:
                save(dest,dict(status='failed',error=traceback.format_exc(),model=name,target=target));raise
            finally:
                del model,state;torch.cuda.empty_cache()
            save(dest,dict(**result,target=target,model=name,kind=kind,source_stage=str(stage),seconds=time.time()-start,
                           protocol_sha256=sha(ROOT/'PROTOCOL.md'),runner_sha256=sha(__file__)))
            print(kind,name,target,'complete',round(time.time()-start,1),flush=True)

def n3(targets):
    os.chdir(N3);sys.path.insert(0,str(N3))
    import core as C
    import metric_run as M
    from common import source,codes_design
    raw=load();_,d,_=codes_design();torch.set_num_threads(1)
    people={s:M.cached(source(p,d),d) for s,p in raw.items()}
    def task(s,k,w=None):
        x,y,q,_,_=episode(raw[s],k,w)
        g,b=C.regression(d,torch.tensor(y),torch.tensor(x)) if k else (torch.zeros(42,42),torch.zeros(42,8))
        return {'g':g,'b':b,'xx':torch.einsum('nct,ndt->cd',torch.tensor(x),torch.tensor(x))/(len(x)*2150) if k else torch.zeros(8,8),
                'query':M.stats(torch.tensor(q),d)}
    def stack(tasks):
        return {**{key:torch.stack([t[key] for t in tasks]) for key in ('g','b','xx')},
                'query':{**{key:torch.stack([t['query'][key] for t in tasks]) for key in ('cross','cov')},'design':tasks[0]['query']['design']}}
    def source_stats(ids):
        # Source support residual only, using the original k3 support EA coordinates.
        return {key:torch.stack([people[s]['tasks'][3][key] for s in ids]).mean(0)[None] for key in ('g','b','xx')}
    def zero_predict(st,t,ref,mix):
        a=M.metric(st['h'][None],ref,st['logw'],mix)
        return M.scores(st['h'][None].expand(len(t['g']),-1,-1),t['query'],a.expand(len(t['g']),-1,-1))
    mode='weighted_residual_meta'
    for target in targets:
        dest=OUT/f'N3_t{target:02d}.json'
        if dest.exists():continue
        start=time.time();role=C.loso_roles(target);grids0=[];grids2=[]
        for inner in role['inner']:
            states=M.train({s:people[s] for s in inner['train']},mode)
            w=reference(raw,inner['train']);ref=source_stats(inner['train'])
            t0=stack([task(s,0,w) for s in inner['held']]);t2=stack([task(s,2) for s in inner['held']])
            truth=torch.tensor(np.stack([raw[s]['y'][raw[s]['block']==5] for s in inner['held']]))
            g0=np.empty((len(inner['held']),len(states),3));g2=np.empty((len(inner['held']),len(states),5,3))
            with torch.no_grad():
                for ei,st in enumerate(states):
                    for mi,mix in enumerate(M.MIXES):
                        g0[:,ei,mi]=(zero_predict(st,t0,ref,mix).argmax(-1)==truth).float().mean(-1)
                        for li,lam in enumerate(C.LAMBDAS):
                            g2[:,ei,li,mi]=(M.predict(st['h'],st['logw'],t2,lam,mix).argmax(-1)==truth).float().mean(-1)
            grids0.append(g0);grids2.append(g2)
        ck=N3/f'results/metric_models/t{target:02d}.pt'
        old=json.loads((N3/f'results/metric_t{target:02d}.json').read_text());assert sha(ck)==old['checkpoint_sha256']
        final=torch.load(ck,map_location='cpu',weights_only=False)['states'][mode]
        m0=np.concatenate(grids0).mean(0);ei,mi=np.unravel_index(m0.argmax(),m0.shape)
        w=reference(raw,role['source']);ref=source_stats(role['source']);st=final[ei]
        with torch.no_grad():z0=zero_predict(st,stack([task(target,0,w)]),ref,M.MIXES[mi])[0].numpy()
        choice0=dict(index=int(ei),step=C.STEPS[ei],mix=M.MIXES[mi],source_accuracy=float(m0[ei,mi]),reference_subjects=role['source'])
        m2=np.concatenate(grids2).mean(0);ei,li,mi=np.unravel_index(m2.argmax(),m2.shape);st=final[ei]
        with torch.no_grad():z2=M.predict(st['h'],st['logw'],stack([task(target,2)]),C.LAMBDAS[li],M.MIXES[mi])[0].numpy()
        choice2=dict(index=int(ei),step=C.STEPS[ei],mix=M.MIXES[mi],ridge=C.LAMBDAS[li],source_accuracy=float(m2[ei,li,mi]))
        save(dest,dict(status='predictions_complete_unscored',target=target,model='N3_weighted_residual_meta',roles=role,
                       rows=[row(raw[target],target,0,'N3_weighted_residual_meta',z0),row(raw[target],target,2,'N3_weighted_residual_meta',z2)],
                       choices={0:choice0,2:choice2},held_grids0=[x.tolist() for x in grids0],held_grids2=[x.tolist() for x in grids2],
                       checkpoint_sha256=sha(ck),seconds=time.time()-start,protocol_sha256=sha(ROOT/'PROTOCOL.md'),runner_sha256=sha(__file__)))
        print('N3',target,'complete',round(time.time()-start,1),flush=True)

def public(targets):
    os.chdir(N2);sys.path[:0]=[str(N2),str(N2/'vendor/site'),str(N2/'vendor/miao_fewshot/code')]
    import public_run as P
    P.identity();raw=load();_,d,stim=P.codes_design()
    # rCCA excluded from this extension at the user's request.
    names=['PyntBCI_eCCA','Meegkit_TRCA_singleband','Meegkit_ensemble_TRCA_singleband','Miao_TTCA_defaults','Miao_TTCA_author_config']
    for target in targets:
        dest=OUT/f'public_t{target:02d}.json'
        if dest.exists():continue
        s,y,q,_,_=episode(raw[target],2);rows=[]
        for name in names:
            si,qi=indices(raw[target],0)
            rows.append(dict(subject=target,k=0,method=name,status='unsupported',reason='Target-supervised public fit requires labeled target trials; no source-transfer algorithm in this wrapper',support_ids=[],query_ids=raw[target]['trial_ids'][qi].tolist()))
            try:
                pred=P.predict(name,s,y,q,d,stim);si,qi=indices(raw[target],2)
                assert np.asarray(pred).shape==(20,)
                rows.append(dict(subject=target,k=2,method=name,status='complete',y_pred=np.asarray(pred).astype(int).tolist(),support_ids=raw[target]['trial_ids'][si].tolist(),query_ids=raw[target]['trial_ids'][qi].tolist()))
            except Exception:
                rows.append(dict(subject=target,k=2,method=name,status='failed',error=traceback.format_exc()))
        save(dest,dict(status='predictions_complete_unscored',target=target,rows=rows,protocol_sha256=sha(ROOT/'PROTOCOL.md'),runner_sha256=sha(__file__)))
        print('public',target,'complete',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['n3','tslib','neural','public']);p.add_argument('--stage');p.add_argument('--models',nargs='+');p.add_argument('--targets',type=int,nargs='+',default=list(range(1,31)))
    a=p.parse_args()
    with threadpool_limits(limits=1):
        if a.kind=='n3':n3(a.targets)
        elif a.kind=='public':public(a.targets)
        else:neural(a.stage,a.kind,a.models,a.targets)
