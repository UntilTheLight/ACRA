"""Controlled inference mechanism study; source checkpoints stay immutable."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,hashlib,importlib.util,json,time
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from model import adapt,metric,precision
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent
PRIOR=BASE/'cvep_lag_compact_ablation_20261029'
def load(p,n):
    sp=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
O=load(PRIOR/'run.py','frozen_compact_api');U=O.U;M=O.M
SEEDS=(71,172,273);MODES=('matched_ridge','source_supervised','n3_meta','lag_meta')
PATHS=('off','on_fixed_A','on_recomputed_A')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def move(t,d):return {k:move(v,d) if isinstance(v,dict) else v.to(d) for k,v in t.items()}

def matched_stats(data,people):
    out={}
    for s in data.ids:
        for k in [1,3]:
            x,y,q,si,qi=data.C.episode(data.raw[s],k,None)
            gq,bq=U.regression(data.d,torch.tensor(data.raw[s]['y'][qi],dtype=torch.long),torch.tensor(q))
            t=people[s]['tasks'][k];ns=len(si);nq=len(qi)
            gp=(ns*t['g']+nq*gq)/(ns+nq);bp=(ns*t['b']+nq*bq)/(ns+nq)
            out[s,k]=dict(g=.5*(gp+gq),b=.5*(bp+bq))
    return out

def fit_ridge(stats,ids,schedule):
    assert all(set(ss)<=set(ids) for ss,k in schedule)
    parts=[stats[s,k] for ss,k in schedule for s in ss]
    g=torch.stack([p['g'] for p in parts]).mean(0);b=torch.stack([p['b'] for p in parts]).mean(0)
    h=torch.linalg.solve(g+.1*torch.eye(len(g)),b)
    err=float(((g+.1*torch.eye(len(g)))@h-b).abs().max());assert err<1e-5
    return dict(h=h,logw=torch.zeros(8),logp=torch.zeros(42)),dict(g=g,b=b,normal_equation_max_error=err,appearances=len(parts))

def paths(st,t,ref,k,lam,mix,mode):
    h=st['h'][None].expand(len(t['g']),-1,-1)
    a0=metric(h,t if k else ref,st['logw'],mix)
    hh=adapt(h,t['g'],t['b'],lam,precision(st['logp']) if mode=='lag_meta' else None) if k else h
    af=metric(hh,t,st['logw'],mix) if k else a0
    return {name:M.scores(hh if name!='off' else h,t['query'],af if name=='on_recomputed_A' else a0) for name in PATHS}

def main(a):
    started=time.time();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(.12);device=torch.device('cuda')
    data=U.Data('thielen') if a.dataset=='thielen' else load(BASE/'cvep_cv100_strict_20261029/dataset.py','core_cv100').N3Data(alignment='EA')
    if a.dataset=='cv100':data.stage=BASE/'cvep_cv100_strict_20261029'
    priorresult=PRIOR/'results'/data.name/f't{a.target:02d}.json'
    z=json.loads(priorresult.read_text());assert z['status']=='complete' and all(z['audits'].values())
    for key,name in [('runner','run.py'),('model','model.py'),('protocol','PROTOCOL.md')]:assert z['hashes'][key]==sha(PRIOR/name)
    assert sha(PRIOR/'model.py')==sha(ROOT/'model.py')
    assert z['hashes']['data']==data.manifest_sha and z['hashes']['codes']==data.codes_sha
    cp=PRIOR/'checkpoints'/data.name/f't{a.target:02d}.pt';sc=PRIOR/'scores'/data.name/f't{a.target:02d}.npz'
    assert sha(cp)==z['checkpoint_sha256'] and sha(sc)==z['scores_sha256']
    old=torch.load(cp,map_location='cpu',weights_only=False)
    ids=[s for s in data.ids if s!=a.target];assert old['role']==dict(train=ids,held=[a.target],target=a.target)
    people=U.cache(data);stats=matched_stats(data,people);w=data.reference(ids);ref=move(U.refstats(people,ids),device)
    tasks={k:move(U.stack([U.task(data,a.target,k,w if not k else None)]),device) for k in range(4)}
    arrays={};states={};ridge_stats={};choices={};records={};audits=dict(source_exclusion=True,source_schedule_verified=True,normal_equations=True,k0_identity=True,query_isolation=True,reused_full_predictions_identical=True)
    with np.load(sc) as original:
        for seed in SEEDS:
            schedule=O.schedule_for(ids,seed);assert schedule==old['schedules'][seed]
            ridge,rs=fit_ridge(stats,ids,schedule);ridge_stats[seed]=rs
            for mode in MODES:
                for arm in (['fixed'] if mode=='matched_ridge' else ['fixed','source_selected']):
                    for k in range(4):
                        choice=dict(index=4,step=160,ridge=None if not k else .1,mix=.5) if arm=='fixed' else old['choices'][mode][k]
                        state=ridge if mode=='matched_ridge' else old['states'][f'{seed}_{mode}'][choice['index']]
                        key=f'{seed}_{mode}_{arm}_k{k}';states[key]=state;choices[key]=choice
                        st=move(state,device)
                        with torch.no_grad():outs=paths(st,tasks[k],ref,k,choice['ridge'],choice['mix'],mode)
                        for path,score in outs.items():
                            assert torch.isfinite(score).all();arrays[f'{key}_{path}']=score.cpu().numpy()
                        if not k:
                            for path in PATHS[1:]:torch.testing.assert_close(outs['off'],outs[path],rtol=0,atol=0)
                        if mode!='matched_ridge':
                            expected=original[f'{seed}_{mode}_k{k}'][:,4] if arm=='fixed' else original[f'selected_{seed}_{mode}_k{k}']
                            np.testing.assert_array_equal(outs['on_recomputed_A'].cpu().numpy(),expected)
                        alt={**tasks[k],'query':{key:v.clone() for key,v in tasks[k]['query'].items()}}
                        alt['query']['cross'][:,1:]=1e6;alt['query']['cov'][:,1:]=1e6
                        with torch.no_grad():other=paths(st,alt,ref,k,choice['ridge'],choice['mix'],mode)
                        for path in PATHS:torch.testing.assert_close(outs[path][:,0],other[path][:,0],rtol=0,atol=0)
            print(data.name,a.target,seed,'complete',round(time.time()-started,1),flush=True)
    for k in range(4):
        si,qi=data.indices(data.raw[a.target],k)
        records[k]=dict(support_ids=data.raw[a.target]['trial_ids'][si].tolist(),query_ids=data.raw[a.target]['trial_ids'][qi].tolist(),y_true=data.raw[a.target]['y'][qi].tolist())
    refdir=ROOT/'reference'/data.name;refdir.mkdir(parents=True,exist_ok=True)
    for name in ['manifest.json','labels.npz','design.npy']:
        dest=refdir/name;temp=dest.with_name(f'{name}.{os.getpid()}.tmp');temp.write_bytes((PRIOR/'reference'/data.name/name).read_bytes());temp.replace(dest)
    dest=ROOT/'checkpoints'/data.name/f't{a.target:02d}.pt';dest.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(states=states,choices=choices,ridge_stats=ridge_stats,schedules=old['schedules'],role=old['role'],reference={k:v.cpu() for k,v in ref.items()},records=records),dest)
    sp=ROOT/'scores'/data.name/f't{a.target:02d}.npz';sp.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(sp,**arrays)
    rp=ROOT/'results'/data.name/f't{a.target:02d}.json';rp.parent.mkdir(parents=True,exist_ok=True)
    result=dict(status='complete',dataset=data.name,target=a.target,role=old['role'],records=records,audits=audits,seconds=time.time()-started,
        reused=dict(result=str(priorresult),result_sha256=sha(priorresult),checkpoint=str(cp),checkpoint_sha256=sha(cp),scores=str(sc),scores_sha256=sha(sc)),
        checkpoint_sha256=sha(dest),scores_sha256=sha(sp),hashes=dict(runner=sha(__file__),model=sha(ROOT/'model.py'),protocol=sha(ROOT/'PROTOCOL.md'),data=data.manifest_sha,codes=data.codes_sha,loader=z['hashes']['loader'],equations=z['hashes']['equations']))
    temp=rp.with_suffix('.tmp');temp.write_text(json.dumps(result,indent=2));temp.replace(rp)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True,choices=['thielen','cv100']);p.add_argument('--target',required=True,type=int)
    with threadpool_limits(limits=1):main(p.parse_args())
