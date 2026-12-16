"""Six local optimizer replays from processed EEG, not all-fold training."""
import argparse,ast,hashlib,importlib.util,json,sys
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
R=Path(__file__).resolve().parent;B=R.parent
def load(p,n):
    sp=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(sp);sys.modules[n]=m;sp.loader.exec_module(m);return m
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def move(z):return {key:move(v) if isinstance(v,dict) else v for key,v in z.items()}
def main(datasets):
    torch.set_num_threads(1);core=load(B/'n3_core_mechanism_20261029/local_verify.py','weighted_replay_raw');E=load(B/'n3_prior_fair_20261030/model.py','weighted_replay_equations');N=load(R/'model.py','weighted_replay_train');V=load(B/'n3_temporal_noise_20261105/local_verify.py','weighted_replay_filter')
    node=next(n for n in ast.parse((R/'run.py').read_text(encoding='utf-8')).body if isinstance(n,ast.FunctionDef) and n.name=='sufficient');scope=dict(torch=torch);exec(compile(ast.Module(body=[node],type_ignores=[]),'weighted_sufficient','exec'),scope);sufficient=scope['sufficient'];records=[]
    for ds in datasets:
        rd=B/'n3_core_mechanism_20261029/snapshot/reference'/ds;d=torch.tensor(np.load(rd/'design.npy'));ck=torch.load(R/'snapshot/checkpoints'/ds/'t01.pt',weights_only=False,map_location='cpu');temp=torch.load(B/'n3_temporal_noise_20261105/snapshot/checkpoints'/ds/'t01.pt',weights_only=False,map_location='cpu');w=torch.tensor(temp['operators']['outer']['weights']['noise']);dd=torch.fft.irfft(torch.fft.rfft(d,dim=1)*w[None,:,None],n=d.shape[1],dim=1);raw={};tasks={}
        for item in json.loads((rd/'manifest.json').read_text())['subjects']:
            if item['subject']==1:continue
            p=B/('server_n2_public_20261013' if ds=='thielen' else 'n3_third_dataset_20261029/snapshot')/item['file'];assert sha(p)==item['sha256']
            with np.load(p) as a:raw[item['subject']]={key:a[key] for key in a.files}
        for s,p in raw.items():
            qi=np.flatnonzero(p['block']==5 if ds=='thielen' else p['block']>=11)
            for k in (1,3):
                si=np.flatnonzero(p['block']<=k);xs=core.C.norm(p['X'][si]);ea=core.C.whitening(core.C.covariance(xs));ss=torch.tensor(np.einsum('dc,nct->ndt',ea,xs).astype('float32'));qq=torch.tensor(np.einsum('dc,nct->ndt',ea,core.C.norm(p['X'][qi])).astype('float32'));ss=torch.fft.irfft(torch.fft.rfft(ss,dim=-1)*w,n=d.shape[1],dim=-1);qq=torch.fft.irfft(torch.fft.rfft(qq,dim=-1)*w,n=d.shape[1],dim=-1);ys=torch.tensor(p['y'][si]);yq=torch.tensor(p['y'][qi]);z=sufficient(ss,dd,ys)
                def batchstat(x):return {key:value if key=='design' else value[None] for key,value in core.M.stats(x,dd).items()}
                z['query']=batchstat(qq);z['pool']=batchstat(torch.cat([ss,qq]));z['py']=torch.cat([ys,yq]);z['qy']=yq;a=sufficient(torch.cat([ss,qq]),dd,z['py']);b=sufficient(qq,dd,yq);z['fit_g']=.5*(a['g'][0]+b['g'][0]);z['fit_b']=.5*(a['b'][0]+b['b'][0]);tasks[s,k]=z
        plan=ck['plans']['outer_71'];rng=np.random.default_rng(71);expected=[(rng.choice(list(raw),4,replace=False).tolist(),(1,3)[j%2]) for j in range(160)];assert plan==expected
        g=torch.stack([tasks[s,k]['fit_g'] for ss,k in plan for s in ss]).mean(0);b=torch.stack([tasks[s,k]['fit_b'] for ss,k in plan for s in ss]).mean(0);init=torch.linalg.solve(g+.1*torch.eye(42),b);np.testing.assert_allclose(init.numpy(),ck['initials']['outer_71']['h'].numpy(),atol=1e-5,rtol=1e-4)
        for rule in N.TRAINED:
            actual,trace=N.train(init,tasks,plan,rule,E,core.M);expected=ck['states'][f'outer_71_{rule}'];err=max(float(abs(actual[key]-expected[key]).max()) for key in actual);loss=max(abs(x['loss']-y['loss']) for x,y in zip(trace,ck['traces'][f'outer_71_{rule}']));assert err<.003 and loss<.01
            row=dict(dataset=ds,target=1,seed=71,method=rule,steps=160,max_parameter_error=err,max_loss_error=loss);records.append(row);print('CPU_OPTIMIZER_REPLAY',row,flush=True)
    complete=set(datasets)=={'thielen','cv100'}
    out=dict(status='passed' if complete else 'partial_replay_passed',fits=len(records),records=records,datasets=datasets,scope='outer target1 seed71 all3learned methods; CPU FFT/statistics reconstruction; not all42 optimization',independent_confirmation=False)
    name='training_replay_verification.json' if complete else 'training_replay_'+'_'.join(datasets)+'.json'
    (R/name).write_text(json.dumps(out,indent=2));print(json.dumps(out))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--datasets',nargs='+',choices=('thielen','cv100'),default=['thielen','cv100']);a=p.parse_args()
    with threadpool_limits(limits=1):main(a.datasets)
