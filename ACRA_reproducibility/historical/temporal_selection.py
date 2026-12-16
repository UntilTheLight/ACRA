"""Full nested temporal-noise diagnosis with frozen response model parameters."""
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
N=load(ROOT/'model.py','noise_candidate')
sys.path.insert(0,str(BASE/'cvep_n3_budget_factorial_20261104'))
R=load(BASE/'cvep_n3_budget_factorial_20261104/run.py','noise_protocol_api');U,M,E=R.U,R.M,R.E
K=load(BASE/'cvep_n3_kernel_unified_20261104/model.py','noise_kernel_control')
ANGULAR=BASE/'cvep_n3_zero_angular_20261104';FAIR=BASE/'cvep_n3_prior_fair_20261030';MATCHED=BASE/'cvep_n3_kernel_unified_20261104/count_confirmation'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def move(z):return {key:move(v) if isinstance(v,dict) else v.cuda() for key,v in z.items()}
def verified(root,ds,target):
    p=root/'checkpoints'/ds/f't{target:02d}.pt';r=json.loads((root/'results'/ds/f't{target:02d}.json').read_text());assert r['status']=='complete' and all(r['audits'].values()) and sha(p)==r['checkpoint_sha256']
    return torch.load(p,weights_only=False,map_location='cpu'),dict(checkpoint_sha256=sha(p))

def main(args):
    started=time.time();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.cuda.set_per_process_memory_fraction(.15)
    freeze=json.loads((ROOT/'frozen_plan.json').read_text())
    for name,value in freeze['files'].items():assert sha(ROOT/name)==value
    data=U.Data('thielen') if args.dataset=='thielen' else R.load(BASE/'cvep_cv100_strict_20261029/dataset.py','noise_cv100').N3Data(alignment='EA')
    rate=512 if args.dataset=='thielen' else 500
    old,op=verified(ANGULAR,args.dataset,args.target);fair,fp=verified(FAIR,args.dataset,args.target);matched,mp=verified(MATCHED,args.dataset,args.target)
    ids=[s for s in data.ids if s!=args.target];role=dict(train=ids,held=[args.target],target=args.target);assert old['role']==fair['role']==matched['role']==role
    seeds=(71,) if args.smoke else N.SEEDS;d=data.d.cuda();inner=old['inner_roles'];power_cache={};saves={};grids={f'{name}_k{k}':[] for name in N.METHODS for k in range(4)}
    # Only source trials are materialized until all inner choices are fixed.
    def powers(sources,w0):
        out={name:[] for name in ('noise','pooled','signal')}
        for s in sources:
            p=data.raw[s];pair=[]
            for block in (1,2):
                ix=[]
                for c in range(len(data.d)):
                    which=np.flatnonzero((p['block']==block)&(p['y']==c));assert len(which)==1;ix.append(int(which[0]))
                xx=data.C.norm(p['X'][ix]);pair.append(np.einsum('dc,nct->ndt',w0,xx))
            a,b=pair
            out['noise'].append(N.spectrum((a-b)/np.sqrt(2)).mean((0,1)))
            out['pooled'].append((N.spectrum(a).mean((0,1))+N.spectrum(b).mean((0,1)))/2)
            out['signal'].append(N.spectrum((a+b)/np.sqrt(2)).mean((0,1)))
        out={name:np.mean(v,axis=0) for name,v in out.items()};out['scrambled_noise']=out['noise'].copy()
        return out

    def sufficient(x,design,y):
        if not len(x):return dict(g=torch.zeros(1,42,42,device='cuda'),b=torch.zeros(1,42,8,device='cuda'),xx=torch.zeros(1,8,8,device='cuda'))
        flat=design[y].flatten(0,1);eeg=x.transpose(1,2).flatten(0,1);count=len(eeg)
        return dict(g=(flat.T@flat/count)[None],b=(flat.T@eeg/count)[None],xx=(eeg.T@eeg/count)[None])

    def prepare(role_name,sources,bank):
        assert args.target not in sources and bank['ids']==sources
        psd=powers(sources,bank['w0']);ww,diagnostic=N.weights(psd,data.d.numpy(),rate);ww['identity']=np.ones(len(d[0])//2+1,dtype='float32')
        design={name:(d if name=='identity' else N.transform(d,torch.tensor(w,device='cuda'),1)) for name,w in ww.items()}
        ref={name:{key:torch.zeros_like(value,device='cuda') for key,value in bank['reference'].items()} for name in design if name!='identity'}
        for s in sources:
            p=data.raw[s];si=np.flatnonzero(p['block']<=3);x=data.C.norm(p['X'][si]);w=data.C.whitening(data.C.covariance(x));x=torch.tensor(np.einsum('dc,nct->ndt',w,x).astype('float32'),device='cuda');y=torch.tensor(p['y'][si],device='cuda')
            for name in ref:
                xx=N.transform(x,torch.tensor(ww[name],device='cuda'),-1);z=sufficient(xx,design[name],y)
                for key in z:ref[name][key]+=z[key]/len(sources)
        ref['identity']=move(bank['reference']);saves[role_name]=dict(weights=ww,powers=psd,diagnostics=diagnostic,source_ids=sources)
        return dict(weights={name:torch.tensor(w,device='cuda') for name,w in ww.items()},design=design,reference=ref,bank=move({key:bank[key] for key in ('half_a','half_b','reference')}),w0=bank['w0'])

    def tasks(person,k,prep):
        # Reuse exact original identity calculations for the archive control.
        identity=move(U.stack([U.task(data,person,k,prep['w0'] if not k else None)]));out=dict(identity=identity)
        p=data.raw[person];si,qi=data.indices(p,k);xs=data.C.norm(p['X'][si]) if k else np.empty((0,8,d.shape[1]));w=data.C.whitening(data.C.covariance(xs)) if k else prep['w0'];xq=data.C.norm(p['X'][qi])
        xs=torch.tensor(np.einsum('dc,nct->ndt',w,xs).astype('float32'),device='cuda');xq=torch.tensor(np.einsum('dc,nct->ndt',w,xq).astype('float32'),device='cuda');ys=torch.tensor(p['y'][si],device='cuda')
        for name,weight in prep['weights'].items():
            if name=='identity':continue
            ss=N.transform(xs,weight,-1) if k else xs;qq=N.transform(xq,weight,-1);z=sufficient(ss,prep['design'][name],ys);qs=M.stats(qq,prep['design'][name]);z['query']={key:value if key=='design' else value[None] for key,value in qs.items()};out[name]=z
        return out,torch.tensor(p['y'][qi],device='cuda')

    def all_scores(st,tt,prep,k,lam,mix):
        z={}
        # One call computes cosine and repeat for either shared geometry.
        for name in N.METHODS:
            weight=N.method_weight(name);repeat=name.endswith('_repeat');t=tt[weight];geo=K.geometry(prep['design'][weight])
            z[name]=N.score(st,t,prep['reference'][weight],k,lam,mix,prep['bank'],geo,E,M,K,repeat)
        return z

    with torch.no_grad():
        for ir,r in enumerate(inner):
            assert args.target not in r['train']+r['held'] and not set(r['train'])&set(r['held'])
            prep=prepare(f'inner{ir}',r['train'],old['banks'][f'inner{ir}'])
            for k in range(4):
                local={name:np.empty((len(r['held']),len(seeds),len(N.configs(k))),dtype=np.int64) for name in N.METHODS}
                for j,s in enumerate(r['held']):
                    tt,y=tasks(s,k,prep)
                    for jj,seed in enumerate(seeds):
                        st=move(old['inner_states'][f'{ir}_{seed}']);index=0
                        for lam in (N.LAMBDAS if k else (None,)):
                            for mix in N.MIXES:
                                zz=all_scores(st,tt,prep,k,lam,mix)
                                for beta in N.BETAS:
                                    for name,(base,second) in zz.items():local[name][j,jj,index]=int(((base+beta*(second-base)).argmax(-1)==y).sum())
                                    index+=1
                for name in N.METHODS:grids[f'{name}_k{k}'].append(local[name])
            print('INNER_COMPLETE',args.dataset,args.target,ir,round(time.time()-started,1),flush=True)
            del prep
    grids={key:np.concatenate(v) for key,v in grids.items()};choices={}
    for key,grid in grids.items():
        total=grid.sum((0,1));index=int(total.argmax());choices[key]=dict(index=index,**N.configs(int(key[-1]))[index],correct=int(total[index]))
    assert all(key[0]!=args.target for key in data.tasks)
    prep=prepare('outer',ids,old['banks']['outer']);arrays={};rows=[];maxbase=0.
    with torch.no_grad(),np.load(MATCHED/'scores'/args.dataset/f't{args.target:02d}.npz') as archive:
        for k in range(4):
            tt,y=tasks(args.target,k,prep)
            for seed in seeds:
                st=move(fair['states'][f'{seed}_lag_meta']);cache={}
                for arm in ('selected','fixed'):
                    for name in N.METHODS:
                        ch=choices[f'{name}_k{k}'] if arm=='selected' else dict(strength=.1 if k else None,mix=.5,beta=.5 if name.endswith('_repeat') else 0.)
                        cachekey=(ch['strength'],ch['mix'])
                        if cachekey not in cache:cache[cachekey]=all_scores(st,tt,prep,k,*cachekey)
                        base,second=cache[cachekey][name];z=base+ch['beta']*(second-base)
                        # Each query is scored in isolation; poisoning others
                        # must not change the first prediction or model state.
                        wt=N.method_weight(name);t=tt[wt];alt={**t,'query':{key:value.clone() for key,value in t['query'].items()}};alt['query']['cross'][:,1:]*=7;alt['query']['cov'][:,1:]*=49
                        b2,s2=N.score(st,alt,prep['reference'][wt],k,ch['strength'],ch['mix'],prep['bank'],K.geometry(prep['design'][wt]),E,M,K,name.endswith('_repeat'))
                        torch.testing.assert_close(z[0],(b2+ch['beta']*(s2-b2))[0],atol=0,rtol=0)
                        if name.startswith('identity_') and (not args.smoke or arm=='fixed'):
                            keyold=f"{seed}_{'repeat_kernel' if name.endswith('_repeat') else 'cosine'}_{arm}_k{k}";expected=archive[keyold];actual=z.cpu().numpy();np.testing.assert_allclose(actual,expected,atol=2e-4,rtol=2e-4);np.testing.assert_array_equal(actual.argmax(-1),expected.argmax(-1));maxbase=max(maxbase,float(abs(actual-expected).max()))
                        assert torch.isfinite(z).all();key=f'{seed}_{name}_{arm}_k{k}';arrays[key]=z.cpu().numpy();rows.append(dict(key=key,seed=seed,method=name,arm=arm,k=k,**ch,**fair['records'][k]))
            print('OUTER_COMPLETE',args.dataset,args.target,k,round(time.time()-started,1),flush=True)
    prefix='smoke_' if args.smoke else '';paths={name:ROOT/(prefix+name)/args.dataset/f't{args.target:02d}.{ext}' for name,ext in [('results','json'),('scores','npz'),('checkpoints','pt')]}
    assert not paths['results'].exists()
    for p in paths.values():p.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(operators=saves,grids=grids,choices=choices,role=role,inner_roles=inner),paths['checkpoints']);np.savez_compressed(paths['scores'],**arrays)
    result=dict(status='complete',smoke=args.smoke,dataset=args.dataset,target=args.target,seeds=seeds,role=role,inner_roles=inner,rows=rows,choices=choices,
        checkpoint_sha256=sha(paths['checkpoints']),scores_sha256=sha(paths['scores']),reused=dict(angular=op,fair=fp,matched=mp),data_sha256=data.manifest_sha,codes_sha256=data.codes_sha,
        hashes={name:sha(ROOT/name) for name in ('run.py','model.py','PROTOCOL.md')},plan_sha256=sha(ROOT/'frozen_plan.json'),audits=dict(source_target_exclusion=True,inner_source_exclusion=True,source_only_noise=True,choices_before_outer_query=True,no_query_fit=True,baseline_archive_reproduced=True,positive_k_new_scores=True,query_batch_isolation=True),baseline_max_score_error=maxbase,seconds=time.time()-started,peak_gpu_MB=torch.cuda.max_memory_allocated()/1e6)
    tmp=paths['results'].with_suffix('.tmp');tmp.write_text(json.dumps(result));tmp.replace(paths['results']);print('FOLD_COMPLETE',args.dataset,args.target,len(rows),round(time.time()-started,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=('thielen','cv100'),required=True);p.add_argument('--target',required=True,type=int);p.add_argument('--smoke',action='store_true')
    with threadpool_limits(limits=1):main(p.parse_args())
