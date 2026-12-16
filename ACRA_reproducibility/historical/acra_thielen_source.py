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
TRAIN=('n3_meta','lag_meta');MODES=(*TRAIN,'lag_reversed','lag_identity')
STEPS=(0,40,80,120,160);SEEDS=(71,172,273)
LAMBDAS=(None,.01,.1,1.,10.);MIXES=(0.,.5,1.)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def move(t,device):return {k:move(v,device) if isinstance(v,dict) else v.to(device) for k,v in t.items()}
def state(h,w,p):return dict(h=h.detach().cpu().clone(),logw=w.detach().cpu().clone(),logp=p.detach().cpu().clone())
def train(people,ids,mode,device,schedule):
    g=torch.stack([people[s]['g'] for s in ids]).mean(0);b=torch.stack([people[s]['b'] for s in ids]).mean(0)
    init=torch.linalg.solve(g+.1*torch.eye(len(g)),b).to(device)
    h=torch.nn.Parameter(init.clone());w=torch.nn.Parameter(torch.zeros(8,device=device))
    p=torch.nn.Parameter(torch.zeros(42,device=device),requires_grad=mode=='lag_meta')
    params=[h,w]+([p] if p.requires_grad else []);opt=torch.optim.AdamW(params,lr=.005,weight_decay=.001)
    states=[state(h,w,p)];traces=[]
    for step,(subjects,k) in enumerate(schedule,1):
        t=move(M.batch({s:people[s] for s in subjects},k),device)
        base=h[None].expand(len(subjects),-1,-1)
        ce=F.cross_entropy(M.scores(base,t['pool'],metric(base,t,w,.5)).flatten(0,1),t['py'].flatten())
        if mode=='n3_supervised':ac=ce;loss=2*ce
        else:
            z=predict(dict(h=h,logw=w,logp=p),t,None,k,.1,.5,'lag_prior' if mode=='lag_meta' else 'n3_control',M.scores)
            ac=F.cross_entropy(z.flatten(0,1),t['qy'].flatten());loss=ce+ac
        loss=loss+.01*(h-init).square().mean()+.01*w.square().mean()
        if p.requires_grad:loss=loss+.01*p.square().mean()
        assert torch.isfinite(loss);opt.zero_grad();loss.backward()
        assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in params)
        norm=torch.nn.utils.clip_grad_norm_(params,5);opt.step()
        traces.append(dict(step=step,query_ce=float(ac.detach()),source_ce=float(ce.detach()),grad_norm=float(norm)))
        if step in STEPS:states.append(state(h,w,p))
    return states,traces
def deploy(st,mode):
    st={k:v.clone() for k,v in st.items()}
    if mode=='lag_reversed':st['logp']=st['logp'].reshape(2,21).flip(-1).reshape(42)
    if mode=='lag_identity':st['logp'].zero_()
    return st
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
            grid=np.empty((len(role['held']),5,1 if k==0 else 5,3))
            for ei,st in enumerate(ss[mode]):
                st=move(st,device)
                for li,lam in enumerate((None,) if not k else LAMBDAS):
                    for mi,mix in enumerate(MIXES):
                        with torch.no_grad():z=predict(st,tt,ref,k,lam,mix,'lag_prior' if mode=='lag_meta' else 'n3_control',M.scores)
                        grid[:,ei,li,mi]=(z.argmax(-1)==truth).float().mean(-1).cpu().numpy()
            result[mode][k]=grid
    return result
def main(a):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.cuda.set_per_process_memory_fraction(.12);device=torch.device('cuda')
    data=U.Data('thielen') if a.dataset=='thielen' else load(BASE/'cvep_burst100_strict_20261027/burst_data.py','lag_loso_burst').N3Data(alignment='EA')
    if a.dataset=='burst100':data.stage=BASE/'cvep_burst100_strict_20261027'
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
            ss={mode:train(people,inner['train'],mode,device,schedule)[0] for mode in TRAIN}
            inner_states[f'{index}_{seed}']=dict(role=inner,schedule=schedule,states=ss)
            inner_grids[f'{index}_{seed}']=held_grid(data,people,inner,ss,device)
        print(data.name,a.target,'inner',index,'complete',round(time.time()-started,1),flush=True)
    for mode in TRAIN:
        for k in range(4):
            grids=np.concatenate([np.mean([inner_grids[f'{i}_{seed}'][mode][k] for seed in SEEDS],axis=0) for i in range(5)],axis=0)
            assert len(grids)==len(role['train'])
            mean=grids.mean(0);ei,li,mi=np.unravel_index(mean.argmax(),mean.shape)
            choices[mode][k]=dict(index=int(ei),step=STEPS[ei],ridge=None if k==0 else LAMBDAS[li],mix=MIXES[mi],held_accuracy=float(mean[ei,li,mi]))
    for seed in SEEDS:
        torch.manual_seed(seed);rng=np.random.default_rng(seed)
        schedule=schedule_for(role['train'],seed);schedules[seed]=schedule
        ss={}
        for mode in TRAIN:
            states,trace=train(people,role['train'],mode,device,schedule);ss[mode]=states
            traces[f'{seed}_{mode}']=trace;cp[f'{seed}_{mode}']=states
            for key,v in states[0].items():torch.testing.assert_close(v,ss['n3_meta'][0][key],rtol=0,atol=0)
        for mode in MODES:
            states=ss['lag_meta'] if mode.startswith('lag_') else ss[mode]
            for k in range(4):
                zz=[]
                for ei,st in enumerate(states):
                    st=move(deploy(st,mode),device);kind='lag_prior' if mode.startswith('lag_') else 'n3_control'
                    with torch.no_grad():z=predict(st,tasks[k],ref,k,.1,.5,kind,M.scores)
                    assert torch.isfinite(z).all();zz.append(z.cpu().numpy())
                    if ei==4:
                        alt={**tasks[k],'query':{key:v.clone() for key,v in tasks[k]['query'].items()}}
                        alt['query']['cross'][:,1:]=1e6;alt['query']['cov'][:,1:]=1e6
                        with torch.no_grad():other=predict(st,alt,ref,k,.1,.5,kind,M.scores)
                        torch.testing.assert_close(z[:,0],other[:,0],rtol=0,atol=0)
                arrays[f'{seed}_{mode}_k{k}']=np.stack(zz,axis=1)
                if mode in TRAIN:
                    ch=choices[mode][k];st=move(states[ch['index']],device)
                    with torch.no_grad():selected=predict(st,tasks[k],ref,k,ch['ridge'],ch['mix'],'lag_prior' if mode=='lag_meta' else 'n3_control',M.scores)
                    arrays[f'selected_{seed}_{mode}_k{k}']=selected.cpu().numpy()
        for mode in ['lag_reversed','lag_identity']:np.testing.assert_array_equal(arrays[f'{seed}_{mode}_k0'],arrays[f'{seed}_lag_meta_k0'])
        print(data.name,a.target,seed,'complete',round(time.time()-started,1),flush=True)
    ids={str(s):{str(k):dict(support_ids=data.raw[s]['trial_ids'][data.indices(data.raw[s],k)[0]].tolist(),query_ids=data.raw[s]['trial_ids'][data.indices(data.raw[s],k)[1]].tolist(),y_true=data.raw[s]['y'][data.indices(data.raw[s],k)[1]].tolist()) for k in range(4)} for s in role['held']}
    dest=ROOT/'checkpoints'/data.name/f't{a.target:02d}.pt';dest.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(states=cp,traces=traces,schedules=schedules,role=role,audits=audits,inner_states=inner_states,inner_grids=inner_grids,choices=choices),dest)
    sc=ROOT/'scores'/data.name/f't{a.target:02d}.npz';sc.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(sc,**arrays)
    out=ROOT/'results'/data.name/f't{a.target:02d}.json';out.parent.mkdir(parents=True,exist_ok=True)
    z=dict(status='complete',dataset=data.name,target=a.target,role=role,ids=ids,audits=audits,choices=choices,checkpoint_sha256=sha(dest),scores_sha256=sha(sc),seconds=time.time()-started,hashes=dict(runner=sha(__file__),model=sha(ROOT/'model.py'),protocol=sha(ROOT/'PROTOCOL.md'),data=data.manifest_sha,codes=data.codes_sha,loader=sha(data.stage/'burst_data.py') if data.name=='burst100' else sha(BASE/'cvep_k02_20261016/extend.py'),upstream_runner=sha(BASE/'cvep_n3_ablation_20261019/run.py'),equations=sha(BASE/'cvep_ricker_20261016/metric_ops.py')))
    temp=out.with_suffix('.tmp');temp.write_text(json.dumps(z,indent=2));temp.replace(out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True,choices=['thielen','burst100']);p.add_argument('--target',type=int,required=True)
    with threadpool_limits(limits=1):main(p.parse_args())
