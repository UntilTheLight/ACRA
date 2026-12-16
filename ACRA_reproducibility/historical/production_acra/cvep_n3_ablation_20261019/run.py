"""Matched N3 ablations. Reuse audited N3 equations, keep target queries out of fitting."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse,copy,hashlib,importlib.util,json,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent;BASE=ROOT.parent
MODES=('cosine_meta','weighted_cosine_meta','residual_meta','residual_supervised',
       'weighted_residual_supervised','weighted_residual_no_update','weighted_residual_meta','ridge_prior')
STEPS=(0,40,80,120,160);LAMBDAS=(None,.01,.1,1.,10.);MIXES=(0.,.5,1.);KS=(0,1,2,3)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,z):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(z,indent=2));q.replace(p)
def module(p,name):
    sp=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(sp);sys.modules[name]=m;sp.loader.exec_module(m);return m
M=module(BASE/'cvep_ricker_20261016/metric_ops.py','n3_equations')

class Data:
    def __init__(self,name):
        self.name=name
        if name=='thielen':
            self.stage=BASE/'cvep_n2_public_20261013';self.C=module(BASE/'cvep_k02_20261016/extend.py','strict_thielen_protocol')
            self.raw=self.C.load();core=module(BASE/'cvep_n3_metric_20261014/core.py','code_design_core')
            from scipy.io import loadmat
            candidates=[self.stage/'data/resources/mgold_61_6521_flip_balanced_20.mat',BASE/'cvep_n3_metric_20261014/data/resources/mgold_61_6521_flip_balanced_20.mat']
            resource=next(p for p in candidates if p.exists());bits=loadmat(resource)['codes']
            assert bits.shape==(126,20) and np.isin(bits,[0,1]).all()
            self.d=torch.tensor(core.design(bits.T.astype('float32')*2-1,np.arange(2150)/512))
            self.d/=self.d.square().mean((0,1)).sqrt().clamp_min(.05)
            self.classes=20;self.seconds=4.2;self.codes_sha=sha(resource)
        else:
            self.stage=BASE/'cvep_ricker_20261016';self.C=module(self.stage/'common.py','strict_ricker_protocol')
            self.raw=self.C.load();self.d=self.C.design();self.classes=5;self.seconds=2.2;self.codes_sha=sha(self.stage/'data/processed/codes.npy')
        self.ids=sorted(self.raw);self.manifest_sha=sha(self.stage/'data/processed/manifest.json');self.tasks={}
    def roles(self,target):
        sources=[s for s in self.ids if s!=target]
        return dict(target=target,source=sources,inner=[dict(held=g.tolist(),train=[s for s in sources if s not in g]) for g in np.array_split(sources,5)])
    def source(self,p):
        ix=p['block']<=3 if self.name=='thielen' else p['block']<=9
        x=self.C.norm(p['X'][ix]);w=self.C.whitening(self.C.covariance(x))
        return torch.tensor(np.einsum('dc,nct->ndt',w,x).astype('float32')),torch.tensor(p['y'][ix],dtype=torch.long)
    def indices(self,p,k):return self.C.indices(p,k)
    def reference(self,ids):return self.C.reference(self.raw,ids)
    def row(self,target,k,z,mode):
        return self.C.row(self.raw[target],target,k,mode,z)

def regression(d,y,x):
    a=d[y].flatten(0,1);b=x.transpose(1,2).flatten(0,1);return a.T@a/len(a),a.T@b/len(a)
def task(data,s,k,w=None,training=False):
    key=(s,k,training,hashlib.sha256(w.tobytes()).hexdigest() if k==0 else None)
    if key in data.tasks:return data.tasks[key]
    p=data.raw[s];x,y,q,si,qi=data.C.episode(p,k,w);x=torch.tensor(x);q=torch.tensor(q);y=torch.tensor(y,dtype=torch.long)
    g,b=regression(data.d,y,x) if k else (torch.zeros(data.d.shape[-1],data.d.shape[-1]),torch.zeros(data.d.shape[-1],8))
    t=dict(g=g,b=b,xx=torch.einsum('nct,ndt->cd',x,x)/(len(x)*q.shape[-1]) if k else torch.zeros(8,8),query=M.stats(q,data.d))
    if training:
        assert k>0
        truth=torch.tensor(p['y'][qi],dtype=torch.long)
        t.update(pool=M.stats(torch.cat([x,q]),data.d),py=torch.cat([y,truth]),qy=truth)
    data.tasks[key]=t
    return t
def cache(data):
    people={}
    for s,p in data.raw.items():
        x,y=data.source(p);g,b=regression(data.d,y,x)
        people[s]=dict(g=g,b=b,tasks={k:task(data,s,k,training=True) for k in (1,3)})
    return people
def stack(tasks):
    return {**{key:torch.stack([t[key] for t in tasks]) for key in ('g','b','xx')},
            'query':{**{key:torch.stack([t['query'][key] for t in tasks]) for key in ('cross','cov')},'design':tasks[0]['query']['design']}}
def refstats(people,ids):return {key:torch.stack([people[s]['tasks'][3][key] for s in ids]).mean(0)[None] for key in ('g','b','xx')}
def weighted(mode):return mode.startswith('weighted_')
def mixes(mode,fixed):return (0.,) if 'cosine' in mode else ((.5,) if fixed else MIXES)
def lambdas(mode,fixed):return (None,) if mode=='weighted_residual_no_update' else ((.1,) if fixed else LAMBDAS)
def train(people,mode):
    g=torch.stack([p['g'] for p in people.values()]).mean(0);b=torch.stack([p['b'] for p in people.values()]).mean(0)
    h0=torch.linalg.solve(g+.1*torch.eye(len(g)),b)
    h=torch.nn.Parameter(h0.clone());logw=torch.nn.Parameter(torch.zeros(b.shape[-1]),requires_grad=weighted(mode))
    params=[h]+([logw] if logw.requires_grad else []);opt=torch.optim.AdamW(params,lr=.005,weight_decay=.001)
    data={k:M.batch(people,k) for k in (1,3)};states=[dict(h=h.detach().clone(),logw=logw.detach().clone())]
    if mode=='ridge_prior':return states
    mix=0. if 'cosine' in mode else .5
    for step in range(1,161):
        t=data[(1,3)[(step-1)%2]];lam=None if mode=='weighted_residual_no_update' else .1
        hh=M.adapt(h,t['g'],t['b'],lam)
        ac=F.cross_entropy(M.scores(hh,t['query'],M.metric(hh,t,logw,mix)).reshape(-1,t['query']['cross'].shape[2]),t['qy'].flatten())
        base=M.adapt(h,t['g'],t['b'],None)
        ce=F.cross_entropy(M.scores(base,t['pool'],M.metric(base,t,logw,mix)).reshape(-1,t['query']['cross'].shape[2]),t['py'].flatten())
        loss=(2*ce if mode.endswith('supervised') else ce+ac)+.01*(h-h0).square().mean()+.01*logw.square().mean()
        assert torch.isfinite(loss)
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,5);opt.step()
        if step in STEPS:states.append(dict(h=h.detach().clone(),logw=logw.detach().clone()))
    return states
def predict(state,t,ref,k,lam,mix):
    if k:
        return M.predict(state['h'],state['logw'],t,lam,mix)
    # No target support exists. Both precision/residual and EA reference are source-only.
    a=M.metric(state['h'][None],ref,state['logw'],mix)
    return M.scores(state['h'][None].expand(len(t['g']),-1,-1),t['query'],a.expand(len(t['g']),-1,-1))
def held_grid(data,people,states,ids,train_ids,mode,fixed):
    w=data.reference(train_ids);ref=refstats(people,train_ids);ms=mixes(mode,fixed);ls=lambdas(mode,fixed);out={}
    truth=torch.tensor(np.stack([data.raw[s]['y'][data.indices(data.raw[s],0)[1]] for s in ids]))
    for k in KS:
        tt=stack([task(data,s,k,w if k==0 else None) for s in ids]);nlam=1 if k==0 else len(ls)
        g=np.empty((len(ids),len(states),nlam,len(ms)))
        with torch.no_grad():
            for ei,st in enumerate(states):
                for li,lam in enumerate((None,) if k==0 else ls):
                    for mi,mix in enumerate(ms):
                        g[:,ei,li,mi]=(predict(st,tt,ref,k,lam,mix).argmax(-1)==truth).float().mean(-1).numpy()
        out[k]=g
    return out
def run(a):
    torch.set_num_threads(1);torch.manual_seed(71);torch.use_deterministic_algorithms(True)
    data=Data(a.dataset);people=cache(data)
    fingerprint=hashlib.sha256(json.dumps(dict(runner=sha(__file__),equations=sha(BASE/'cvep_ricker_20261016/metric_ops.py'),data=data.manifest_sha,
                          codes=data.codes_sha,protocol=sha(ROOT/'PROTOCOL.md'),fixed=a.fixed),sort_keys=True).encode()).hexdigest()
    out=ROOT/'results'/a.dataset
    for target in a.targets or data.ids:
        dest=out/f't{target:02d}.json';fixed_dest=ROOT/'fixed_results'/a.dataset/f't{target:02d}.json'
        if all(p.exists() and json.loads(p.read_text()).get('fingerprint')==fingerprint for p in [dest,fixed_dest]):continue
        start=time.time();roles=data.roles(target);allstates={};choices={};rows=[];grids_by_mode={}
        fixed_choices={};fixed_rows=[];fixed_grids={}
        for mode in MODES:
            grids={k:[] for k in KS}
            for inner in roles['inner']:
                states=train({s:people[s] for s in inner['train']},mode)
                g=held_grid(data,people,states,inner['held'],inner['train'],mode,False)
                for k in KS:grids[k].append(g[k])
            states=train({s:people[s] for s in roles['source']},mode);allstates[mode]=states
            w=data.reference(roles['source']);ref=refstats(people,roles['source']);ch={};gs={}
            for k in KS:
                joined=np.concatenate(grids[k],axis=0);assert len(joined)==len(roles['source'])
                mean=joined.mean(0);ei,li,mi=np.unravel_index(mean.argmax(),mean.shape)
                lam=None if k==0 else lambdas(mode,False)[li];mix=mixes(mode,False)[mi]
                ch[k]=dict(index=int(ei),step=STEPS[ei],ridge=lam,mix=mix,held_accuracy=float(mean[ei,li,mi]))
                tt=stack([task(data,target,k,w if k==0 else None)])
                with torch.no_grad():z=predict(states[ei],tt,ref,k,lam,mix)[0].numpy()
                rows.append(data.row(target,k,z,mode));gs[k]=joined.tolist()
            choices[mode]=ch;grids_by_mode[mode]=gs
            fc={};fg={}
            for k in KS:
                joined=np.concatenate(grids[k],axis=0)
                li=0 if k==0 else lambdas(mode,False).index(lambdas(mode,True)[0])
                mi=mixes(mode,False).index(mixes(mode,True)[0])
                restricted=joined[:,:,li:li+1,mi:mi+1];mean=restricted.mean(0);ei=int(mean[:,0,0].argmax())
                lam=None if k==0 else lambdas(mode,True)[0];mix=mixes(mode,True)[0]
                fc[k]=dict(index=ei,step=STEPS[ei],ridge=lam,mix=mix,held_accuracy=float(mean[ei,0,0]))
                tt=stack([task(data,target,k,w if k==0 else None)])
                with torch.no_grad():z=predict(states[ei],tt,ref,k,lam,mix)[0].numpy()
                fixed_rows.append(data.row(target,k,z,mode));fg[k]=restricted.tolist()
            fixed_choices[mode]=fc;fixed_grids[mode]=fg
        ck=out/'checkpoints'/f't{target:02d}.pt';ck.parent.mkdir(parents=True,exist_ok=True)
        torch.save(dict(states=allstates,choices=choices,roles=roles,fingerprint=fingerprint),ck)
        save(dest,dict(status='complete',dataset=a.dataset,target=target,roles=roles,choices=choices,rows=rows,
                       held_grids=grids_by_mode,checkpoint_sha256=sha(ck),fingerprint=fingerprint,seconds=time.time()-start))
        fixed_ck=ROOT/'fixed_results'/a.dataset/'checkpoints'/f't{target:02d}.pt';fixed_ck.parent.mkdir(parents=True,exist_ok=True)
        torch.save(dict(states=allstates,choices=fixed_choices,roles=roles,fingerprint=fingerprint),fixed_ck)
        save(fixed_dest,dict(status='complete',dataset=a.dataset,target=target,roles=roles,choices=fixed_choices,rows=fixed_rows,
                            held_grids=fixed_grids,checkpoint_sha256=sha(fixed_ck),fingerprint=fingerprint,seconds=time.time()-start))
        print(a.dataset,'both_selection_rules',target,'/',len(data.ids),'complete',round(time.time()-start,1),flush=True)
        # Positive-k statistics are subject-specific; zero-shot references vary with each outer split.
        data.tasks={key:value for key,value in data.tasks.items() if key[1]>0}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['thielen','ricker'],required=True);p.add_argument('--targets',nargs='+',type=int);p.add_argument('--fixed',action='store_true');a=p.parse_args()
    with threadpool_limits(limits=1):run(a)
