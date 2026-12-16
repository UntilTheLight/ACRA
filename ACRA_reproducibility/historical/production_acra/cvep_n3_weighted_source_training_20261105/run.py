"""Weighted source fit under unchanged inductive nested LOSO."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,hashlib,importlib.util,json,sys,time
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent;BASE=Path('/home/cn/chenneng')
def load(p,n):
    sp=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(sp);sys.modules[n]=m;sp.loader.exec_module(m);return m
N=load(ROOT/'model.py','weighted_source_model');T=load(BASE/'cvep_n3_temporal_noise_20261105/run.py','weighted_temporal_api');U,M,E=T.U,T.M,T.E
TEMP=BASE/'cvep_n3_temporal_noise_20261105'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def move(z):return {key:move(v) if isinstance(v,dict) else v.cuda() for key,v in z.items()}
def sufficient(x,d,y):
    if not len(x):return dict(g=torch.zeros(1,42,42,device=d.device),b=torch.zeros(1,42,8,device=d.device),xx=torch.zeros(1,8,8,device=d.device))
    f=d[y].flatten(0,1);v=x.transpose(1,2).flatten(0,1);count=len(f)
    return dict(g=(f.T@f/count)[None],b=(f.T@v/count)[None],xx=(v.T@v/count)[None])
def schedule(ids,seed):
    rng=np.random.default_rng(seed)
    return [(rng.choice(ids,min(4,len(ids)),replace=False).tolist(),(1,3)[j%2]) for j in range(160)]
def main(args):
    started=time.time();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.cuda.set_per_process_memory_fraction(.20)
    freeze=json.loads((ROOT/'frozen_plan.json').read_text());assert all(sha(ROOT/n)==h for n,h in freeze['files'].items())
    data=U.Data('thielen') if args.dataset=='thielen' else T.R.load(BASE/'cvep_cv100_strict_20261029/dataset.py','weighted_training_cv100').N3Data(alignment='EA')
    old,ap=T.verified(T.ANGULAR,args.dataset,args.target);fair,fp=T.verified(T.FAIR,args.dataset,args.target);temporal,tp=T.verified(TEMP,args.dataset,args.target)
    ids=[s for s in data.ids if s!=args.target];role=dict(train=ids,held=[args.target],target=args.target);assert old['role']==fair['role']==temporal['role']==role
    inner=old['inner_roles'];seeds=(71,) if args.smoke else N.SEEDS;steps=2 if args.smoke else 160;d=data.d.cuda();states={};traces={};plans={};initials={};grids={f'{name}_k{k}':[] for name in N.METHODS for k in range(4)}
    def prepare(name,sources):
        bank=old['banks'][name];saved=temporal['operators'][name];assert args.target not in sources and bank['ids']==saved['source_ids']==sources
        weight=torch.tensor(saved['weights']['noise'],device='cuda');dd=T.N.transform(d,weight,1);ref={key:torch.zeros_like(v,device='cuda') for key,v in bank['reference'].items()}
        for s in sources:
            p=data.raw[s];ix=np.flatnonzero(p['block']<=3);xx=data.C.norm(p['X'][ix]);ea=data.C.whitening(data.C.covariance(xx));x=torch.tensor(np.einsum('dc,nct->ndt',ea,xx).astype('float32'),device='cuda');ss=sufficient(T.N.transform(x,weight,-1),dd,torch.tensor(p['y'][ix],device='cuda'))
            for key in ss:ref[key]+=ss[key]/len(sources)
        return dict(weight=weight,design=dd,reference=ref,w0=bank['w0'])
    def task(person,k,prep,training=False):
        p=data.raw[person];si,qi=data.indices(p,k);xs=data.C.norm(p['X'][si]) if k else np.empty((0,8,d.shape[1]));ea=data.C.whitening(data.C.covariance(xs)) if k else prep['w0']
        xs=torch.tensor(np.einsum('dc,nct->ndt',ea,xs).astype('float32'),device='cuda');xq=torch.tensor(np.einsum('dc,nct->ndt',ea,data.C.norm(p['X'][qi])).astype('float32'),device='cuda');ys=torch.tensor(p['y'][si],device='cuda');yq=torch.tensor(p['y'][qi],device='cuda');ss=T.N.transform(xs,prep['weight'],-1) if k else xs;qq=T.N.transform(xq,prep['weight'],-1);dd=prep['design'];z=sufficient(ss,dd,ys)
        z['query']={key:value if key=='design' else value[None] for key,value in M.stats(qq,dd).items()}
        if training:
            assert person in current_sources and args.target!=person and k>0
            pool=torch.cat([ss,qq]);py=torch.cat([ys,yq]);z['pool']={key:value if key=='design' else value[None] for key,value in M.stats(pool,dd).items()};z['py']=py;z['qy']=yq
            a=sufficient(pool,dd,py);b=sufficient(qq,dd,yq);z['fit_g']=.5*(a['g'][0]+b['g'][0]);z['fit_b']=.5*(a['b'][0]+b['b'][0])
        return z,yq
    def fit(name,sources,prep,ir):
        tasks={}
        with torch.no_grad():
            for s in sources:
                for k in (1,3):tasks[s,k]=task(s,k,prep,True)[0]
        output={}
        for seed in seeds:
            plan=schedule(sources,seed);plans[f'{name}_{seed}']=plan
            g=torch.stack([tasks[s,k]['fit_g'] for subjects,k in plan for s in subjects]).mean(0);b=torch.stack([tasks[s,k]['fit_b'] for subjects,k in plan for s in subjects]).mean(0);init=torch.linalg.solve(g+.1*torch.eye(42,device='cuda'),b);initials[f'{name}_{seed}']=dict(h=init.cpu(),g=g.cpu(),b=b.cpu())
            output[seed,'weighted_ridge']=dict(h=init,logw=torch.zeros(8,device='cuda'),logp=torch.zeros(42,device='cuda'))
            archived=fair['states'][f'{seed}_lag_meta'] if ir is None else old['inner_states'][f'{ir}_{seed}'];output[seed,'archived_lag']=move(archived)
            for rule in N.TRAINED:
                with torch.enable_grad():st,trace=N.train(init,tasks,plan,rule,E,M,steps)
                output[seed,rule]=move(st);traces[f'{name}_{seed}_{rule}']=trace
                print('TRAINED',args.dataset,args.target,name,seed,rule,round(time.time()-started,1),flush=True)
        for (seed,rule),st in output.items():states[f'{name}_{seed}_{rule}']={key:v.cpu() for key,v in st.items()}
        return output
    with torch.no_grad():
        for ir,r in enumerate(inner):
            assert args.target not in r['train']+r['held'] and not set(r['train'])&set(r['held']);current_sources=r['train'];prep=prepare(f'inner{ir}',current_sources);ss=fit(f'inner{ir}',current_sources,prep,ir)
            for k in range(4):
                local={name:np.empty((len(r['held']),len(seeds),len(N.configs(k))),dtype=np.int64) for name in N.METHODS}
                for j,s in enumerate(r['held']):
                    tt,y=task(s,k,prep)
                    for js,seed in enumerate(seeds):
                        for name in N.METHODS:
                            for i,ch in enumerate(N.configs(k)):
                                z=N.score(ss[seed,name],tt,prep['reference'],k,ch['strength'],ch['mix'],E,M);local[name][j,js,i]=int(sum(z.argmax(-1)==y))
                for name in N.METHODS:grids[f'{name}_k{k}'].append(local[name])
            print('INNER_COMPLETE',args.dataset,args.target,ir,round(time.time()-started,1),flush=True)
            del prep,ss
    grids={key:np.concatenate(v) for key,v in grids.items()};choices={}
    for key,grid in grids.items():
        total=grid.sum((0,1));i=int(total.argmax());choices[key]=dict(index=i,**N.configs(int(key[-1]))[i],correct=int(total[i]))
    current_sources=ids;prep=prepare('outer',ids);ss=fit('outer',ids,prep,None);arrays={};rows=[];maximum=0.
    with torch.no_grad(),np.load(TEMP/'scores'/args.dataset/f't{args.target:02d}.npz') as archive:
        for k in range(4):
            tt,y=task(args.target,k,prep)
            for seed in seeds:
                for name in N.METHODS:
                    for arm in ('selected','fixed'):
                        ch=choices[f'{name}_k{k}'] if arm=='selected' else dict(strength=.1 if k else None,mix=.5);z=N.score(ss[seed,name],tt,prep['reference'],k,ch['strength'],ch['mix'],E,M)
                        alt={**tt,'query':{key:value.clone() for key,value in tt['query'].items()}};alt['query']['cross'][:,1:]*=7;alt['query']['cov'][:,1:]*=49;other=N.score(ss[seed,name],alt,prep['reference'],k,ch['strength'],ch['mix'],E,M);torch.testing.assert_close(z[0],other[0],atol=0,rtol=0)
                        actual=z.cpu().numpy();assert np.isfinite(actual).all()
                        if name=='archived_lag' and (not args.smoke or arm=='fixed'):
                            expected=archive[f'{seed}_noise_cosine_{arm}_k{k}'];np.testing.assert_allclose(actual,expected,atol=2e-4,rtol=2e-4);np.testing.assert_array_equal(actual.argmax(-1),expected.argmax(-1));maximum=max(maximum,float(abs(actual-expected).max()))
                        key=f'{seed}_{name}_{arm}_k{k}';arrays[key]=actual;rows.append(dict(key=key,seed=seed,method=name,arm=arm,k=k,**ch,**fair['records'][k]))
            print('OUTER_COMPLETE',args.dataset,args.target,k,round(time.time()-started,1),flush=True)
    prefix='smoke_' if args.smoke else '';paths={name:ROOT/(prefix+name)/args.dataset/f't{args.target:02d}.{ext}' for name,ext in [('results','json'),('scores','npz'),('checkpoints','pt')]};assert not paths['results'].exists()
    for p in paths.values():p.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(states=states,traces=traces,plans=plans,initials=initials,grids=grids,choices=choices,role=role,inner_roles=inner),paths['checkpoints']);np.savez_compressed(paths['scores'],**arrays)
    result=dict(status='complete',smoke=args.smoke,dataset=args.dataset,target=args.target,seeds=seeds,training_steps=steps,role=role,inner_roles=inner,rows=rows,choices=choices,checkpoint_sha256=sha(paths['checkpoints']),scores_sha256=sha(paths['scores']),reused=dict(angular=ap,fair=fp,temporal=tp),data_sha256=data.manifest_sha,codes_sha256=data.codes_sha,hashes={name:sha(ROOT/name) for name in ('run.py','model.py','PROTOCOL.md')},plan_sha256=sha(ROOT/'frozen_plan.json'),audits=dict(source_target_exclusion=True,inner_source_exclusion=True,source_only_operator=True,weighted_fit=True,equal_grid_budget=True,choices_before_outer_query=True,no_query_fit=True,lag_archive_reproduced=True,query_batch_isolation=True),baseline_max_score_error=maximum,seconds=time.time()-started,peak_gpu_MB=torch.cuda.max_memory_allocated()/1e6)
    tmp=paths['results'].with_suffix('.tmp');tmp.write_text(json.dumps(result));tmp.replace(paths['results']);print('FOLD_COMPLETE',args.dataset,args.target,len(rows),round(time.time()-started,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=('thielen','cv100'),required=True);p.add_argument('--target',type=int,required=True);p.add_argument('--smoke',action='store_true')
    with threadpool_limits(limits=1):main(p.parse_args())
