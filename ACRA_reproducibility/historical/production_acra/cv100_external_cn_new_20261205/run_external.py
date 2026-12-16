"""Isolated application of unchanged, source-selected paper checkpoints."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse,copy,hashlib,importlib.util,json,sys,time,traceback
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from threadpoolctl import threadpool_limits
R=Path(__file__).resolve().parent;B=Path('/home/cn/chenneng')
BASE=B/'cvep_n3_baseline_nested_20261030';EXT=B/'cvep_n3_baseline_nested_extension_20261101';EXP=B/'cvep_n3_baseline_expansion_20261106';COMP=B/'cvep_tnsre_completion_20261111'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p,n):
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m
def save(p,z):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(z,indent=2));tmp.replace(p)
PROTOCOL=os.environ.get('EXTERNAL_PROTOCOL','within_s2')
def external():
    plan=json.loads((R/'frozen_plan.json').read_text(encoding='utf-8'));role=plan['protocols'][PROTOCOL]
    source=role['support_session'];target=role['query_session']
    for key in (source,target):assert sha(R/f'{key}.npz')==plan['sessions'][key]['processed_sha256']
    with np.load(R/f'{source}.npz') as z:sp={k:z[k] for k in z.files}
    with np.load(R/f'{target}.npz') as z:qp={k:z[k] for k in z.files}
    official=np.load(B/'cvep_cv100_strict_20261029/data/processed/codes.npy')
    np.testing.assert_array_equal(sp['codes'],official);np.testing.assert_array_equal(qp['codes'],official)
    si=np.isin(sp['trial_ids'],role['support_ids']['3']);qi=np.isin(qp['trial_ids'],role['query_ids'])
    return dict(support_X=sp['X'][si],support_y=sp['y'][si],support_ids=sp['trial_ids'][si],query_X=qp['X'][qi],query_y=qp['y'][qi],query_ids=qp['trial_ids'][qi],support_session=source,query_session=target,protocol=PROTOCOL)
def row(k,z,p,si,qi):
    z=np.asarray(z);assert z.shape==(len(qi),4) and np.isfinite(z).all()
    role=json.loads((R/'frozen_plan.json').read_text(encoding='utf-8'))['protocols'][PROTOCOL]
    assert p['query_ids'][qi].tolist()==role['query_ids']
    assert p['support_ids'][si].tolist()==role['support_ids'][str(k)]
    return dict(k=k,scores=z.tolist(),y_pred=z.argmax(-1).tolist(),y_true=p['query_y'][qi].tolist(),support_ids=p['support_ids'][si].tolist(),query_ids=p['query_ids'][qi].tolist(),support_session=p['support_session'],query_session=p['query_session'],protocol=PROTOCOL)
def external_episode(d,p,k,w):
    si=np.arange(4*k);qi=np.arange(len(p['query_X']))
    ss=d.C.norm(p['support_X'][si]) if k else np.empty((0,8,1100))
    aa=np.eye(8) if d.alignment=='none' else d.C.whitening(d.C.covariance(ss)) if k else w
    return np.einsum('dc,nct->ndt',aa,ss).astype('float32'),p['support_y'][si].copy(),np.einsum('dc,nct->ndt',aa,d.C.norm(p['query_X'])).astype('float32'),si,qi
def check_state(before,model):
    after=model.state_dict()
    for key,value in before.items():torch.testing.assert_close(value,after[key].cpu(),atol=0,rtol=0)
def choices_and_checkpoint(a,t):
    if a.model in ('EEGNet_fullFT','HEEGNet','CVEP_EEGNet_LNSE'):
        folder=COMP/'neural/cv100'/a.alignment/a.model/f'seed{a.seed}'/f't{t:02d}'
        result=folder/'result.json';z=json.loads(result.read_text(encoding='utf-8'))
        if a.seed==71:
            if a.model=='EEGNet_fullFT':checkpoint=BASE/'runs/cv100'/a.alignment/'EEGNet'/f't{t:02d}/full/states.pt'
            else:checkpoint=(EXP if a.model=='CVEP_EEGNet_LNSE' else BASE)/'runs/cv100'/a.alignment/a.model/f't{t:02d}/full/states.pt'
        else:checkpoint=folder/'full/states.pt'
    else:
        root=EXT if a.model in ('EEGNeX','CTNet','ATCNet') else BASE if a.model=='TimesNet' else EXP
        folder=root/'runs/cv100'/a.alignment/a.model/f't{t:02d}';result=folder/'result.json';z=json.loads(result.read_text(encoding='utf-8'));checkpoint=folder/'full/states.pt'
    assert z['status']=='complete' and not z.get('engineering_only',False)
    return z['choices'],checkpoint,result,z
def acra(a,p):
    D=load(COMP/'decoder.py','external_authoritative_decoder')
    for t in range(1,13):
        out=R/'results'/PROTOCOL/a.model/a.alignment/f'seed{a.seed}'/f't{t:02d}.json'
        if out.exists():continue
        cp=COMP/f'inference/cv100/t{t:02d}.pt';bundle=torch.load(cp,map_location='cpu',weights_only=False)
        assert bundle['source_ids']==[s for s in range(1,13) if s!=t]
        validation=json.loads(cp.with_name(f't{t:02d}_validation.json').read_text(encoding='utf-8'))
        assert validation['status']=='passed' and validation['state_sha256']==sha(cp) and validation['decoder_sha256']==sha(COMP/'decoder.py')
        rows=[]
        for k in range(4):
            si=np.arange(4*k);qi=np.arange(len(p['query_X']))
            m=D.Decoder(bundle,a.seed,k,'cuda').fit(p['support_X'][si] if k else None,p['support_y'][si] if k else None)
            z=m.score(p['query_X'][qi]);one=m.score(p['query_X'][qi[:1]]);np.testing.assert_allclose(z[:1],one,atol=2e-5,rtol=2e-5)
            rows.append(row(k,z,p,si,qi))
        save(out,dict(status='complete',model=a.model,alignment=a.alignment,seed=a.seed,source_fold=t,source_ids=bundle['source_ids'],rows=rows,choices=bundle['choices'],checkpoint=str(cp),checkpoint_sha256=sha(cp),decoder_sha256=sha(COMP/'decoder.py'),plan_sha256=sha(R/'frozen_plan.json'),query_fit=False))
        print('COMPLETE',a.model,a.alignment,a.seed,t,flush=True)
def neural(a,p):
    if a.model in ('CVEP_EEGNet_LNSE','EEGConformer','Deep4Net','MCBCS'):
        X=load(EXP/'run.py','external_expansion');N=X.N
    else:N=load((EXT if a.model in ('EEGNeX','CTNet','ATCNet') else BASE)/'run.py','external_nested')
    C=None;Siam=None
    if a.model in ('EEGNet_fullFT','MCBCS'):
        sys.path.insert(0,str(EXP))
        if a.model=='EEGNet_fullFT':C=load(EXP/'run_adaptation_controls.py','external_fullft')
        else:Siam=load(EXP/'run_siamese.py','external_siamese')
    d=N.Data('cv100',a.alignment)
    for t in range(1,13):
        out=R/'results'/PROTOCOL/a.model/a.alignment/f'seed{a.seed}'/f't{t:02d}.json'
        if out.exists():continue
        choices,cp,result,old=choices_and_checkpoint(a,t);full=torch.load(cp,map_location='cpu',weights_only=False)
        ids=[s for s in range(1,13) if s!=t];assert full['source']==ids and full['held']==[]
        if 'upstream_sha256' in full:assert sha(full['upstream_file'])==full['upstream_sha256']
        w=d.reference(ids);name='EEGNet' if a.model=='EEGNet_fullFT' else a.model
        if a.model=='HEEGNet':m=N.heeg().construct(d,'cuda')
        elif a.model=='MCBCS':m=torch.nn.ModuleList([Siam.M.Siamese(8,1100).cuda() for _ in range(4)])
        else:m=N.S.construct(name,d)
        rows=[]
        for k in range(4):
            ch=choices[str(k)];st=full['states'][ch['index']]
            if a.model=='MCBCS':
                for member,one in zip(m,st):member.load_state_dict(one)
            else:m.load_state_dict(st)
            ss,yy,qq,si,qi=external_episode(d,p,k,w)
            assert len(ss)==k*4 and len(qq)==len(p['query_X'])
            if a.model=='HEEGNet':
                if k:N.heeg().refit_support(m,ss,'cuda')
                before=N.cloned(m);z=N.heeg().infer(m,qq,'cuda');one=N.heeg().infer(m,qq[:1],'cuda',batch=1);check_state(before,m)
            elif a.model=='EEGNet_fullFT':
                m.eval();steps=ch.get('adaptation_steps',ch.get('steps',0))
                if k:z=C.trajectory(m,ss,yy,qq,ch['configuration'],[steps],True)[0][steps]
                else:z=C.infer(m,qq)
                before=N.cloned(m);one=C.infer(m,qq[:1]) if not k else z[:1];check_state(before,m)
            elif a.model=='MCBCS':
                pt=Siam.proto(ss,yy,4) if k else full['source_templates'];adapted=Siam.adapt(m,ss,yy,pt,ch['adaptation_steps'])
                before=N.cloned(adapted);z=Siam.infer(adapted,qq,pt);one=Siam.infer(adapted,qq[:1],pt);check_state(before,adapted);del adapted
            else:
                adapted=N.S.adapt(m,torch.as_tensor(ss),torch.as_tensor(yy),ch['adaptation_steps'],name)
                before=N.cloned(adapted);z=N.neural_infer(adapted,torch.as_tensor(qq),name);one=N.neural_infer(adapted,torch.as_tensor(qq[:1]),name);check_state(before,adapted);del adapted
            np.testing.assert_allclose(z[:1],one,atol=.002,rtol=.002)
            rows.append(row(k,z,p,si,qi))
        save(out,dict(status='complete',model=a.model,alignment=a.alignment,seed=a.seed,source_fold=t,source_ids=ids,rows=rows,choices=choices,checkpoint=str(cp),checkpoint_sha256=sha(cp),choice_file=str(result),choice_sha256=sha(result),plan_sha256=sha(R/'frozen_plan.json'),query_state_unchanged=True,query_first_prediction_batch_invariant=True))
        del m,full;torch.cuda.empty_cache();print('COMPLETE',a.model,a.alignment,a.seed,t,flush=True)
def main():
    pa=argparse.ArgumentParser();pa.add_argument('--model',required=True);pa.add_argument('--alignment',choices=['EA','none'],required=True);pa.add_argument('--seed',type=int,default=71);a=pa.parse_args()
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    torch.manual_seed(a.seed);np.random.seed(a.seed)
    p=external()
    with threadpool_limits(limits=1):(acra if a.model=='ACRA' else neural)(a,p)
if __name__=='__main__':main()
