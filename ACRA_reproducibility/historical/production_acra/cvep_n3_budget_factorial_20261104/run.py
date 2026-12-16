"""Full outer LOSO factorization of ultra-low-total-budget adaptation."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,hashlib,importlib.util,json,sys,time
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from factorial import FACTORS,make_task,predict,selected
ROOT=Path(__file__).resolve().parent;BASE=Path('/home/cn/chenneng');FAIR=BASE/'cvep_n3_prior_fair_20261030'
sys.path.insert(0,str(FAIR));import model as E
def load(p,n):
    sp=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(sp);sys.modules[n]=m;sp.loader.exec_module(m);return m
R=load(BASE/'cvep_lag_compact_ablation_20261029/run.py','budget_compact_api');U=R.U;M=R.M
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def move(t):return {key:move(value) if isinstance(value,dict) else value.cuda() for key,value in t.items()}
def main(a):
    started=time.time();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.cuda.set_per_process_memory_fraction(.1)
    data=U.Data('thielen') if a.dataset=='thielen' else load(BASE/'cvep_cv100_strict_20261029/dataset.py','budget_cv100').N3Data(alignment='EA')
    result=FAIR/'results'/a.dataset/f't{a.target:02d}.json';cp=FAIR/'checkpoints'/a.dataset/f't{a.target:02d}.pt';old=json.loads(result.read_text())
    assert old['status']=='complete' and all(old['audits'].values()) and sha(cp)==old['checkpoint_sha256']
    ck=torch.load(cp,map_location='cpu',weights_only=False);ids=[s for s in data.ids if s!=a.target];assert ck['role']==dict(train=ids,held=[a.target],target=a.target)
    pack=data.raw[a.target];classes=data.classes;w0=data.reference(ids);ref=move(ck['reference']);qi=data.indices(pack,0)[1]
    arrays={};rows=[];maximum=0.;seeds=(71,) if a.smoke else (71,172,273);b0={}
    with np.load(FAIR/'scores'/a.dataset/f't{a.target:02d}.npz') as archived:
        for budget in sorted(set((0,1,2,classes,2*classes,3*classes))):
            for offset in range(classes if 0<budget<classes else 1):
                si=selected(pack,budget,classes,offset)
                assert len(si)==budget and not set(pack['trial_ids'][si])&set(pack['trial_ids'][qi])
                ts={};diagnostics={}
                for ea in ('source','support'):
                    t,w=make_task(data,a.target,si,ea,w0,U,M);ts[ea]=move(t)
                    diagnostics[ea]=dict(EA_change=float(np.linalg.norm(w-w0)/np.linalg.norm(w0)),support_cov_condition=float(np.linalg.cond(data.C.covariance(data.C.norm(pack['X'][si])))) if budget else None)
                for seed in seeds:
                    st=move(ck['states'][f'{seed}_lag_meta'])
                    for ea,on,metric in FACTORS:
                        with torch.no_grad():z,update=predict(st,ts[ea],ref,budget,on,metric,E,M)
                        score=z[0].cpu().numpy();assert np.isfinite(score).all();key=f'{seed}_B{budget}_o{offset}_{ea}_R{int(on)}_{metric}';arrays[key]=score
                        if budget==0:
                            if seed not in b0:b0[seed]=score
                            np.testing.assert_array_equal(score,b0[seed])
                        if ea=='support' and on and metric=='support' and budget in (0,classes,2*classes,3*classes):
                            expected=archived[f'{seed}_lag_meta_fixed_k{budget//classes}'];np.testing.assert_allclose(score,expected,atol=1e-4,rtol=1e-4);np.testing.assert_array_equal(score.argmax(-1),expected.argmax(-1));maximum=max(maximum,float(abs(score-expected).max()))
                        alt={**ts[ea],'query':{**ts[ea]['query'],'cross':ts[ea]['query']['cross'].clone(),'cov':ts[ea]['query']['cov'].clone()}}
                        alt['query']['cross'][:,1:]*=10;alt['query']['cov'][:,1:]*=100
                        with torch.no_grad():other,_=predict(st,alt,ref,budget,on,metric,E,M)
                        torch.testing.assert_close(z[:,0],other[:,0],atol=0,rtol=0)
                        rows.append(dict(key=key,seed=seed,B=budget,offset=offset,ea=ea,response=on,metric=metric,support_ids=pack['trial_ids'][si].tolist(),support_classes=pack['y'][si].tolist(),query_ids=pack['trial_ids'][qi].tolist(),y_true=pack['y'][qi].tolist(),response_update_norm=update,**diagnostics[ea]))
            print('BUDGET_COMPLETE',a.dataset,a.target,budget,'seconds',round(time.time()-started,1),flush=True)
    prefix='smoke_' if a.smoke else ''
    sp=ROOT/(prefix+'scores')/a.dataset/f't{a.target:02d}.npz';sp.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(sp,**arrays)
    dest=ROOT/(prefix+'results')/a.dataset/f't{a.target:02d}.json';assert not dest.exists();dest.parent.mkdir(parents=True,exist_ok=True)
    out=dict(status='complete',smoke=a.smoke,dataset=a.dataset,target=a.target,seeds=seeds,role=ck['role'],rows=rows,source_checkpoint=str(cp),source_checkpoint_sha256=sha(cp),source_result_sha256=sha(result),scores_sha256=sha(sp),data_sha256=data.manifest_sha,codes_sha256=data.codes_sha,baseline_max_score_error=maximum,
        audits=dict(target_excluded_from_source=True,official_ids=True,support_query_disjoint=True,all_factors_same_support=True,balanced_full_budgets_reproduce_archive=True,k0_factors_identical=True,query_batch_isolation=True),hashes={name:sha(ROOT/name) for name in ('run.py','factorial.py','PROTOCOL.md')},seconds=time.time()-started,peak_gpu_MB=torch.cuda.max_memory_allocated()/1e6)
    tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(out));tmp.replace(dest);print('FOLD_COMPLETE',a.dataset,a.target,len(rows),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=('thielen','cv100'),required=True);p.add_argument('--target',type=int,required=True);p.add_argument('--smoke',action='store_true')
    with threadpool_limits(limits=1):main(p.parse_args())
