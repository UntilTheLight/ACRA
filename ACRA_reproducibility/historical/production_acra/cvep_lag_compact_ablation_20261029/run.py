import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,hashlib,importlib.util,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from model import metric,predict
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent
def load(p,n):
    spec=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
R=load(BASE/'cvep_n3_reliability_20261028/run.py','lag_validation_api');U=R.U;M=R.M
TRAIN=('n3_meta','lag_meta','lag_no_residual','source_supervised');MODES=TRAIN
STEPS=(0,40,80,120,160);SEEDS=(71,172,273)
LAMBDAS=(None,.01,.1,1.,10.);MIXES=(0.,.5,1.)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def move(t,device):return {k:move(v,device) if isinstance(v,dict) else v.to(device) for k,v in t.items()}
def state(h,w,p):return dict(h=h.detach().cpu().clone(),logw=w.detach().cpu().clone(),logp=p.detach().cpu().clone())
def train(people,ids,mode,device,schedule):
    g=torch.stack([people[s]['g'] for s in ids]).mean(0);b=torch.stack([people[s]['b'] for s in ids]).mean(0)
    init=torch.linalg.solve(g+.1*torch.eye(len(g)),b).to(device)
    h=torch.nn.Parameter(init.clone());w=torch.nn.Parameter(torch.zeros(8,device=device))
    p=torch.nn.Parameter(torch.zeros(42,device=device),requires_grad=mode in ['lag_meta','lag_no_residual'])
    params=[h,w]+([p] if p.requires_grad else []);opt=torch.optim.AdamW(params,lr=.005,weight_decay=.001)
    states=[state(h,w,p)];traces=[]
    mix=0. if mode=='lag_no_residual' else .5
    for step,(subjects,k) in enumerate(schedule,1):
        t=move(M.batch({s:people[s] for s in subjects},k),device)
        base=h[None].expand(len(subjects),-1,-1)
        ce=F.cross_entropy(M.scores(base,t['pool'],metric(base,t,w,mix)).flatten(0,1),t['py'].flatten())
        if mode=='source_supervised':
            ac=F.cross_entropy(M.scores(base,t['query'],metric(base,t,w,mix)).flatten(0,1),t['qy'].flatten());loss=ce+ac
        else:
            z=inference(dict(h=h,logw=w,logp=p),t,None,k,.1,mix,mode)
            ac=F.cross_entropy(z.flatten(0,1),t['qy'].flatten());loss=ce+ac
        loss=loss+.01*(h-init).square().mean()+.01*w.square().mean()
        if p.requires_grad:loss=loss+.01*p.square().mean()
        assert torch.isfinite(loss);opt.zero_grad();loss.backward()
        assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in params)
        norm=torch.nn.utils.clip_grad_norm_(params,5);opt.step()
        traces.append(dict(step=step,query_ce=float(ac.detach()),source_ce=float(ce.detach()),grad_norm=float(norm)))
        if step in STEPS:states.append(state(h,w,p))
    return states,traces
def inference(st,t,ref,k,lam,mix,mode):
    return predict(st,t,ref,k,lam,0. if mode=='lag_no_residual' else mix,
                   'lag_prior' if mode in ['lag_meta','lag_no_residual'] else 'n3_control',M.scores)

def previous(ds):return BASE/('cvep_n3_lag_loso_20261029_v2' if ds=='thielen' else 'cvep_cv100_strict_20261029')

def read_reused(data,target):
    root=previous(data.name);p=root/'results'/data.name/f't{target:02d}.json';z=json.loads(p.read_text())
    assert z['status']=='complete' and z['hashes']['data']==data.manifest_sha and z['hashes']['codes']==data.codes_sha
    for key,name in [('runner','screen.py'),('model','model.py'),('protocol','PROTOCOL.md')]:assert z['hashes'][key]==sha(root/name)
    assert sha(root/'model.py')==sha(ROOT/'model.py')
    assert z['hashes']['equations']==sha(BASE/'cvep_ricker_20261016/metric_ops.py')
    loader=BASE/'cvep_k02_20261016/extend.py' if data.name=='thielen' else root/'dataset.py'
    assert z['hashes']['loader']==sha(loader)
    cp=root/'checkpoints'/data.name/f't{target:02d}.pt'
    assert sha(cp)==z['checkpoint_sha256']
    old=torch.load(cp,map_location='cpu',weights_only=False)
    return old,dict(result=str(p),result_sha256=sha(p),checkpoint=str(cp),checkpoint_sha256=sha(cp))

def export_reference(data):
    # Read-only labels/IDs for local audits, disjoint from training inputs.
    dest=ROOT/'reference'/data.name;dest.mkdir(parents=True,exist_ok=True)
    source=data.stage/'data/processed';manifest=json.loads((source/'manifest.json').read_text())
    (dest/'manifest.json').write_text(json.dumps(manifest,indent=2))
    if (data.stage/'PROTOCOL.md').exists():
        (dest/'DATA_PROTOCOL.md').write_bytes((data.stage/'PROTOCOL.md').read_bytes())
    np.save(dest/'design.npy',data.d.numpy())
    refs={}
    for person,p in data.raw.items():
        for key in ['y','block','trial_ids']:refs[f's{person}_{key}']=p[key]
    # Each process exports identical bytes; its own temporary file then replace.
    temp=dest/f'labels_{os.getpid()}.npz';np.savez(temp,**refs);temp.replace(dest/'labels.npz')

def schedule_for(ids,seed):
    rng=np.random.default_rng(seed)
    return [(rng.choice(ids,min(4,len(ids)),replace=False).tolist(),(1,3)[j%2]) for j in range(160)]

def held_grid(data,people,role,ss,device):
    """Validation scores only; outer target never occurs in this role."""
    w=data.reference(role['train']);ref=move(U.refstats(people,role['train']),device)
    truth=torch.tensor(np.stack([data.raw[s]['y'][data.indices(data.raw[s],0)[1]] for s in role['held']]),device=device)
    result={mode:{} for mode in TRAIN}
    for k in range(4):
        tt=move(U.stack([U.task(data,s,k,w if not k else None) for s in role['held']]),device)
        for mode in TRAIN:
            if mode in ['n3_meta','lag_meta']:
                result[mode][k]=None;continue
            grid=np.empty((len(role['held']),5,1 if k==0 else 5,1 if mode=='lag_no_residual' else 3))
            for ei,st in enumerate(ss[mode]):
                st=move(st,device)
                for li,lam in enumerate((None,) if not k else LAMBDAS):
                    for mi,mix in enumerate((0.,) if mode=='lag_no_residual' else MIXES):
                        with torch.no_grad():z=inference(st,tt,ref,k,lam,mix,mode)
                        grid[:,ei,li,mi]=(z.argmax(-1)==truth).float().mean(-1).cpu().numpy()
            result[mode][k]=grid
    return result
def main(a):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.cuda.set_per_process_memory_fraction(.12);device=torch.device('cuda')
    data=U.Data('thielen') if a.dataset=='thielen' else load(BASE/'cvep_cv100_strict_20261029/dataset.py','ablation_cv100').N3Data(alignment='EA')
    if a.dataset=='cv100':data.stage=BASE/'cvep_cv100_strict_20261029'
    reused,provenance=read_reused(data,a.target)
    export_reference(data)
    people=U.cache(data);role=dict(train=[s for s in data.ids if s!=a.target],held=[a.target],target=a.target);assert a.target not in role['train']
    w=data.reference(role['train']);ref=move(U.refstats(people,role['train']),device)
    tasks={k:move(U.stack([U.task(data,s,k,w if not k else None) for s in role['held']]),device) for k in range(4)}
    cp={};arrays={};schedules={};traces={};started=time.time();audits=dict(query_isolation=True,identical_initial_states=True,roles=True,target_excluded_from_reference_and_fit=True)
    inner_states={};inner_grids={};choices={mode:{} for mode in TRAIN}
    for index,inner in enumerate(data.roles(a.target)['inner']):
        assert a.target not in inner['train']+inner['held'] and not set(inner['train'])&set(inner['held'])
        for seed in SEEDS:
            torch.manual_seed(seed);schedule=schedule_for(inner['train'],seed)
            prior=reused['inner_states'][f'{index}_{seed}']
            assert prior['role']==inner and prior['schedule']==schedule
            ss={mode:(prior['states'][mode] if mode in ['n3_meta','lag_meta'] else train(people,inner['train'],mode,device,schedule)[0]) for mode in TRAIN}
            for mode in TRAIN:
                for key in ['h','logw','logp']:torch.testing.assert_close(ss[mode][0][key],ss['n3_meta'][0][key],rtol=0,atol=0)
            inner_states[f'{index}_{seed}']=dict(role=inner,schedule=schedule,states=ss)
            inner_grids[f'{index}_{seed}']=held_grid(data,people,inner,ss,device)
            for mode in ['n3_meta','lag_meta']:inner_grids[f'{index}_{seed}'][mode]=reused['inner_grids'][f'{index}_{seed}'][mode]
        print(data.name,a.target,'inner',index,'complete',round(time.time()-started,1),flush=True)
    for mode in TRAIN:
        for k in range(4):
            grids=np.concatenate([np.mean([inner_grids[f'{i}_{seed}'][mode][k] for seed in SEEDS],axis=0) for i in range(5)],axis=0)
            assert len(grids)==len(role['train'])
            mean=grids.mean(0);ei,li,mi=np.unravel_index(mean.argmax(),mean.shape)
            choices[mode][k]=dict(index=int(ei),step=STEPS[ei],ridge=None if k==0 else LAMBDAS[li],mix=(0. if mode=='lag_no_residual' else MIXES[mi]),held_accuracy=float(mean[ei,li,mi]))
    for seed in SEEDS:
        torch.manual_seed(seed);rng=np.random.default_rng(seed)
        schedule=schedule_for(role['train'],seed);schedules[seed]=schedule
        ss={}
        for mode in TRAIN:
            assert reused['schedules'][seed]==schedule
            if mode in ['n3_meta','lag_meta']:states=reused['states'][f'{seed}_{mode}'];trace=reused['traces'][f'{seed}_{mode}']
            else:states,trace=train(people,role['train'],mode,device,schedule)
            ss[mode]=states
            traces[f'{seed}_{mode}']=trace;cp[f'{seed}_{mode}']=states
            for key,v in states[0].items():torch.testing.assert_close(v,ss['n3_meta'][0][key],rtol=0,atol=0)
        for mode in MODES:
            states=ss[mode]
            for k in range(4):
                zz=[]
                for ei,st in enumerate(states):
                    st=move(st,device)
                    with torch.no_grad():z=inference(st,tasks[k],ref,k,.1,.5,mode)
                    assert torch.isfinite(z).all();zz.append(z.cpu().numpy())
                    if ei==4:
                        alt={**tasks[k],'query':{key:v.clone() for key,v in tasks[k]['query'].items()}}
                        alt['query']['cross'][:,1:]=1e6;alt['query']['cov'][:,1:]=1e6
                        with torch.no_grad():other=inference(st,alt,ref,k,.1,.5,mode)
                        torch.testing.assert_close(z[:,0],other[:,0],rtol=0,atol=0)
                arrays[f'{seed}_{mode}_k{k}']=np.stack(zz,axis=1)
                if mode in TRAIN:
                    ch=choices[mode][k];st=move(states[ch['index']],device)
                    with torch.no_grad():selected=inference(st,tasks[k],ref,k,ch['ridge'],ch['mix'],mode)
                    arrays[f'selected_{seed}_{mode}_k{k}']=selected.cpu().numpy()
        for arm in ['fixed','source_selected']:
            for k in range(4):
                ch=choices['lag_meta'][k];st=move(ss['lag_meta'][4 if arm=='fixed' else ch['index']],device)
                identity={**st,'logp':torch.zeros_like(st['logp'])}
                with torch.no_grad():z=inference(identity,tasks[k],ref,k,.1 if arm=='fixed' else ch['ridge'],.5 if arm=='fixed' else ch['mix'],'lag_meta')
                arrays[f'{arm}_identity_{seed}_k{k}']=z.cpu().numpy()
                if k==0:
                    full=arrays[f'{seed}_lag_meta_k0'][:,4] if arm=='fixed' else arrays[f'selected_{seed}_lag_meta_k0']
                    np.testing.assert_array_equal(z.cpu().numpy(),full)
        print(data.name,a.target,seed,'complete',round(time.time()-started,1),flush=True)
    with np.load(previous(data.name)/'scores'/data.name/f't{a.target:02d}.npz') as old_scores:
        for seed in SEEDS:
            for mode in ['n3_meta','lag_meta']:
                for k in range(4):
                    for key in [f'{seed}_{mode}_k{k}',f'selected_{seed}_{mode}_k{k}']:
                        np.testing.assert_array_equal(arrays[key],old_scores[key])
    audits['reused_predictions_bitwise_identical']=True
    ids={str(s):{str(k):dict(support_ids=data.raw[s]['trial_ids'][data.indices(data.raw[s],k)[0]].tolist(),query_ids=data.raw[s]['trial_ids'][data.indices(data.raw[s],k)[1]].tolist(),y_true=data.raw[s]['y'][data.indices(data.raw[s],k)[1]].tolist()) for k in range(4)} for s in role['held']}
    dest=ROOT/'checkpoints'/data.name/f't{a.target:02d}.pt';dest.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(states=cp,traces=traces,schedules=schedules,role=role,audits=audits,inner_states=inner_states,inner_grids=inner_grids,choices=choices),dest)
    sc=ROOT/'scores'/data.name/f't{a.target:02d}.npz';sc.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(sc,**arrays)
    out=ROOT/'results'/data.name/f't{a.target:02d}.json';out.parent.mkdir(parents=True,exist_ok=True)
    z=dict(status='complete',dataset=data.name,target=a.target,reused=provenance,role=role,ids=ids,audits=audits,choices=choices,checkpoint_sha256=sha(dest),scores_sha256=sha(sc),seconds=time.time()-started,hashes=dict(runner=sha(__file__),model=sha(ROOT/'model.py'),protocol=sha(ROOT/'PROTOCOL.md'),data=data.manifest_sha,codes=data.codes_sha,loader=sha(data.stage/'dataset.py') if data.name=='cv100' else sha(BASE/'cvep_k02_20261016/extend.py'),upstream_runner=sha(BASE/'cvep_n3_ablation_20261019/run.py'),equations=sha(BASE/'cvep_ricker_20261016/metric_ops.py')))
    temp=out.with_suffix('.tmp');temp.write_text(json.dumps(z,indent=2));temp.replace(out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True,choices=['thielen','cv100']);p.add_argument('--target',type=int,required=True)
    with threadpool_limits(limits=1):main(p.parse_args())
