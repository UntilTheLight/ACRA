"""Complete nested source-only angular-response study with fixed old weights."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,hashlib,importlib.util,json,sys,time
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent;BASE=Path('/home/cn/chenneng')
def load(p,name):
    sp=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(sp);sys.modules[name]=m;sp.loader.exec_module(m);return m
sys.path.insert(0,str(BASE/'cvep_n3_budget_factorial_20261104'))
R=load(BASE/'cvep_n3_budget_factorial_20261104/run.py','zero_angular_old_api');U,M,E=R.U,R.M,R.E
N=load(ROOT/'model.py','zero_angular_candidate');FAIR=BASE/'cvep_n3_prior_fair_20261030';COMPACT=BASE/'cvep_lag_compact_ablation_20261029'
SEEDS=(71,172,273)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def move(z):return {k:move(v) if isinstance(v,dict) else v.cuda() for k,v in z.items()}
def verified(stage,ds,target):
    cp=stage/'checkpoints'/ds/f't{target:02d}.pt';rp=stage/'results'/ds/f't{target:02d}.json';r=json.loads(rp.read_text());assert r['status']=='complete' and all(r['audits'].values()) and sha(cp)==r['checkpoint_sha256']
    return torch.load(cp,map_location='cpu',weights_only=False),dict(checkpoint_sha256=sha(cp),result_sha256=sha(rp))
def response_record(data,s):
    p=data.raw[s];out=[]
    for block in (1,2):
        ix=np.flatnonzero(p['block']==block);x=data.C.norm(p['X'][ix]);d=data.d[p['y'][ix]].double().numpy().reshape(-1,42);x=x.transpose(0,2,1).reshape(-1,8);g=d.T@d/len(d);b=d.T@x/len(d);out.append(np.linalg.solve(g+.1*np.eye(42),b))
    return out,dict(subject=s,half_a_ids=p['trial_ids'][p['block']==1].tolist(),half_b_ids=p['trial_ids'][p['block']==2].tolist())
def main(a):
    start=time.time();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.cuda.set_per_process_memory_fraction(.15)
    data=U.Data('thielen') if a.dataset=='thielen' else R.load(BASE/'cvep_cv100_strict_20261029/dataset.py','zero_angular_cv100').N3Data(alignment='EA')
    fair,fp=verified(FAIR,a.dataset,a.target);compact,cp=verified(COMPACT,a.dataset,a.target);ids=[s for s in data.ids if s!=a.target];role=dict(train=ids,held=[a.target],target=a.target);assert fair['role']==compact['role']==role
    people={};raw_responses={};records=[]
    for s in ids:
        people[s]={'tasks':{3:U.task(data,s,3)}};raw_responses[s],rec=response_record(data,s);records.append(rec)
    def bank(sources):
        w0=data.reference(sources);ha,hb=[torch.tensor(np.stack([raw_responses[s][j]@w0.T for s in sources]),dtype=torch.float32) for j in (0,1)]
        return dict(ids=sources,w0=w0,half_a=ha,half_b=hb,reference=U.refstats(people,sources))
    banks={};grids={name:[] for name in N.METHODS};diagnostics={};inner=data.roles(a.target)['inner'];states={}
    for i,r in enumerate(inner):
        assert a.target not in r['train']+r['held'] and not set(r['train'])&set(r['held'])
        b=bank(r['train']);banks[f'inner{i}']=b;bm=move({key:b[key] for key in ('half_a','half_b','reference')});local={name:np.empty((len(r['held']),3,3)) for name in N.METHODS}
        for j,s in enumerate(r['held']):
            t=move(U.stack([U.task(data,s,0,b['w0'])]));p=data.raw[s];y=torch.tensor(p['y'][data.indices(p,0)[1]],device='cuda')
            for jj,seed in enumerate(SEEDS):
                old=compact['inner_states'][f'{i}_{seed}'];assert old['role']==r;st=move(old['states']['lag_meta'][4]);states[f'{i}_{seed}']=old['states']['lag_meta'][4]
                with torch.no_grad():out,diag=N.all_scores(st,bm['reference'],t['query'],bm['half_a'],bm['half_b'],E.metric,M.scores)
                diagnostics[f'inner{i}_s{s}_{seed}']=diag
                for bi,beta in enumerate(N.BETAS):
                    for name,z in out[beta].items():local[name][j,jj,bi]=float((z.argmax(-1)==y).float().mean())
        for name in N.METHODS:grids[name].append(local[name])
        print('INNER_COMPLETE',a.dataset,a.target,i,round(time.time()-start,1),flush=True)
    grids={name:np.concatenate(z,axis=0) for name,z in grids.items()}
    choices={name:dict(beta=N.BETAS[int(z.mean(1).mean(0).argmax())],held_accuracy=float(z.mean(1).mean(0).max())) for name,z in grids.items()}
    assert choices['cosine']['beta']==0 and all(key[0]!=a.target for key in data.tasks)
    b=bank(ids);banks['outer']=b;bm=move({key:b[key] for key in ('half_a','half_b','reference')})
    for key in fair['reference']:torch.testing.assert_close(bm['reference'][key].cpu(),fair['reference'][key],atol=1e-5,rtol=1e-5)
    t=move(U.stack([U.task(data,a.target,0,b['w0'])]));arrays={};rows=[];maxbase=0.;source_repeat={}
    with np.load(FAIR/'scores'/a.dataset/f't{a.target:02d}.npz') as archive:
        for seed in SEEDS:
            raw=fair['states'][f'{seed}_lag_meta'];st=move(raw)
            with torch.no_grad():out,diag=N.all_scores(st,bm['reference'],t['query'],bm['half_a'],bm['half_b'],E.metric,M.scores)
            diagnostics[f'outer_{seed}']=diag
            alt={key:v.clone() for key,v in t['query'].items()};alt['cross'][:,1:]*=10;alt['cov'][:,1:]*=100
            with torch.no_grad():other,_=N.all_scores(st,bm['reference'],alt,bm['half_a'],bm['half_b'],E.metric,M.scores)
            for beta in N.BETAS:
                for name,z in out[beta].items():assert torch.isfinite(z).all();torch.testing.assert_close(z[0],other[beta][name][0],atol=0,rtol=0)
            for arm in ('selected','fixed'):
                for name in N.METHODS:
                    beta=choices[name]['beta'] if arm=='selected' else .5
                    for k in range(4):
                        key=f'{seed}_{name}_{arm}_k{k}';z=archive[f'{seed}_lag_meta_equal_selected_k{k}'].copy() if k else out[beta][name].cpu().numpy()
                        if k==0 and name=='cosine':
                            expected=archive[f'{seed}_lag_meta_fixed_k0'];np.testing.assert_allclose(z,expected,atol=2e-4,rtol=2e-4);np.testing.assert_array_equal(z.argmax(-1),expected.argmax(-1));maxbase=max(maxbase,float(abs(z-expected).max()))
                        arrays[key]=z;rows.append(dict(key=key,seed=seed,method=name,arm=arm,k=k,beta=beta,**fair['records'][k]))
            # Parameter-space response repeatability in known code geometry.
            aa=E.metric(st['h'][None],bm['reference'],st['logw'],.5)[0].double();j=t['query']['design'].mean(0).double();ha=bm['half_a'].double();hb=bm['half_b'].double();ua=ha-ha.mean(0);ub=hb-hb.mean(0)
            cross=torch.einsum('spc,pr,srd,cd->',ua,j,ub,aa);ea=torch.einsum('spc,pr,srd,cd->',ua,j,ua,aa);eb=torch.einsum('spc,pr,srd,cd->',ub,j,ub,aa);source_repeat[seed]=float(cross/(ea*eb).sqrt().clamp_min(1e-12))
    prefix='smoke_' if a.smoke else '';paths={name:ROOT/(prefix+name)/a.dataset/f't{a.target:02d}.{ext}' for name,ext in [('results','json'),('scores','npz'),('checkpoints','pt')]};assert not paths['results'].exists()
    for p in paths.values():p.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(banks=banks,raw_responses=raw_responses,source_records=records,inner_states=states,choices=choices,grids=grids,role=role,inner_roles=inner,diagnostic=diagnostics,source_repeatability=source_repeat),paths['checkpoints']);np.savez_compressed(paths['scores'],**arrays)
    result=dict(status='complete',smoke=a.smoke,dataset=a.dataset,target=a.target,seeds=SEEDS,role=role,inner_roles=inner,source_records=records,choices=choices,rows=rows,source_repeatability=source_repeat,diagnostic=diagnostics,
        checkpoint_sha256=sha(paths['checkpoints']),scores_sha256=sha(paths['scores']),reused=dict(fair=fp,compact=cp),data_sha256=data.manifest_sha,codes_sha256=data.codes_sha,baseline_max_score_error=maxbase,
        hashes={name:sha(ROOT/name) for name in ('run.py','model.py','PROTOCOL.md')},audits=dict(source_target_exclusion=True,inner_source_exclusion=True,no_target_fit=True,baseline_archive_reproduced=True,positive_k_archive_unchanged=True,query_batch_isolation=True,finite_scores=True),seconds=time.time()-start,peak_gpu_MB=torch.cuda.max_memory_allocated()/1e6)
    paths['results'].write_text(json.dumps(result));print('FOLD_COMPLETE',a.dataset,a.target,len(rows),round(time.time()-start,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=('thielen','cv100'),required=True);p.add_argument('--target',type=int,required=True);p.add_argument('--smoke',action='store_true')
    with threadpool_limits(limits=1):main(p.parse_args())
