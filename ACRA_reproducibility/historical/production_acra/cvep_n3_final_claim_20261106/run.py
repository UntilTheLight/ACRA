"""Fixed final-version deployment interventions; no new source training/search."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
BASE=Path('/home/cn/chenneng')
TEMP=BASE/'cvep_n3_temporal_noise_20261105'
VARIANTS=('prior_diag','prior_residual','response_diag','response_residual',
          'unit_precision','source_ea')
SEEDS=(71,172,273)


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


T=load(TEMP/'run.py','final_claim_temporal_api')
U,M,E=T.U,T.M,T.E


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cpu(value):
    if torch.is_tensor(value):return value.detach().cpu()
    if isinstance(value,dict):return {k:cpu(v) for k,v in value.items()}
    return value


def stats(x,design,labels):
    if len(x)==0:
        return dict(g=torch.zeros(1,42,42,device=x.device),
                    b=torch.zeros(1,42,8,device=x.device),
                    xx=torch.zeros(1,8,8,device=x.device))
    f=design[labels].flatten(0,1);v=x.transpose(1,2).flatten(0,1);n=len(v)
    return dict(g=(f.T@f/n)[None],b=(f.T@v/n)[None],xx=(v.T@v/n)[None])


def qstats(x,design):
    q=M.stats(x,design)
    return {key:value if key=='design' else value[None] for key,value in q.items()}


def fit(st,ss,reference,k,strength,mix,update=True,unit=False):
    precision=torch.eye(42,device='cuda') if unit else E.precision(st['logp'])
    h=E.adapt(st['h'],ss['g'],ss['b'],strength,precision) if k and update else st['h'][None]
    a=E.metric(h,ss if k else reference,st['logw'],mix)
    return h,a


def direct(h,a,design,x):
    dc=design-design.mean(1,keepdim=True)
    templates=dc@h[0];weighted=templates@a[0]
    tn=(templates*weighted).sum((1,2)).clamp_min(1e-10)
    q=x-x.mean(-1,keepdim=True)
    numerator=torch.einsum('nct,ktc->nk',q,weighted)
    qn=torch.einsum('nct,cd,ndt->n',q,a[0],q).clamp_min(1e-10)
    return 10*numerator/torch.sqrt(qn[:,None]*tn[None])


def measure(fn,repeats=5):
    for _ in range(2):fn()
    torch.cuda.synchronize();baseline=torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats();times=[]
    for _ in range(repeats):
        torch.cuda.synchronize();start=time.perf_counter();out=fn();torch.cuda.synchronize()
        times.append(1000*(time.perf_counter()-start));del out
    return dict(median_ms=float(np.median(times)),p10_ms=float(np.percentile(times,10)),
                p90_ms=float(np.percentile(times,90)),samples_ms=times,
                cuda_baseline_bytes=baseline,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                incremental_cuda_bytes=torch.cuda.max_memory_allocated()-baseline,
                peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
                rss_after_bytes=psutil.Process().memory_info().rss)


def main(args):
    started=time.time();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(.12)
    plan=json.loads((ROOT/'frozen_plan.json').read_text())
    assert all(sha(ROOT/name)==value for name,value in plan['files'].items())
    assert all(sha(BASE/name)==value for name,value in plan['dependencies'].items())
    data=U.Data('thielen') if args.dataset=='thielen' else T.R.load(BASE/'cvep_cv100_strict_20261029/dataset.py','final_cv100').N3Data(alignment='EA')
    old,op=T.verified(T.ANGULAR,args.dataset,args.target)
    fair,fp=T.verified(T.FAIR,args.dataset,args.target)
    temporal,tp=T.verified(TEMP,args.dataset,args.target)
    ids=[s for s in data.ids if s!=args.target]
    role=dict(train=ids,held=[args.target],target=args.target)
    assert old['role']==fair['role']==temporal['role']==role
    bank=old['banks']['outer'];operator=temporal['operators']['outer']
    assert bank['ids']==operator['source_ids']==ids
    source_ea=bank['w0'];weight=torch.tensor(operator['weights']['noise'],device='cuda')
    design=T.N.transform(data.d.cuda(),weight,1)
    p=data.raw[args.target]
    # Match the retained stage: each source contributes its own early-Support
    # EA statistics. Reference is reconstructed from source subjects only.
    reference={key:torch.zeros_like(value,device='cuda') for key,value in bank['reference'].items()}
    for source in ids:
        pack=data.raw[source];ix=np.flatnonzero(pack['block']<=3)
        x=data.C.norm(pack['X'][ix]);ea=data.C.whitening(data.C.covariance(x))
        x=torch.tensor(np.einsum('dc,nct->ndt',ea,x).astype('float32'),device='cuda')
        x=T.N.transform(x,weight,-1)
        ss=stats(x,design,torch.tensor(pack['y'][ix],device='cuda'))
        for key in reference:reference[key]+=ss[key]/len(ids)
    seeds=(71,) if args.smoke else SEEDS
    states={seed:{key:value.cuda() for key,value in fair['states'][f'{seed}_lag_meta'].items()} for seed in seeds}
    arrays={};rows=[];statistics={};fits={};costs=[];maximum=0.;cached_maximum=0.
    qi=data.indices(p,0)[1];labels=p['y'][qi]

    def eeg(indices,ea):
        x=data.C.norm(p['X'][indices]);x=np.einsum('dc,nct->ndt',ea,x).astype('float32')
        return T.N.transform(torch.tensor(x,device='cuda'),weight,-1)

    with torch.no_grad(),np.load(TEMP/'scores'/args.dataset/f't{args.target:02d}.npz') as archive:
        for k in range(4):
            si=data.indices(p,k)[0]
            assert not set(p['trial_ids'][si])&set(p['trial_ids'][qi])
            support_ea=data.C.whitening(data.C.covariance(data.C.norm(p['X'][si]))) if k else source_ea
            tasks={};qx={}
            for alignment,ea in [('support',support_ea),('source',source_ea)]:
                x=eeg(si,ea) if k else torch.empty(0,8,design.shape[1],device='cuda')
                ss=stats(x,design,torch.tensor(p['y'][si],device='cuda'))
                xq=eeg(qi,ea);query=qstats(xq,design);qx[alignment]=xq
                tasks[alignment]=dict(**ss,query=query)
                statistics[f'{alignment}_k{k}']=cpu(tasks[alignment])
            for seed,st in states.items():
                task=tasks['support']
                for variant in VARIANTS:
                    update=variant not in ('prior_diag','prior_residual')
                    mix=0. if variant in ('prior_diag','response_diag') else .5
                    tt=tasks['source'] if variant=='source_ea' else task
                    h,a=fit(st,tt,reference,k,.1 if k else None,mix,update,variant=='unit_precision')
                    z=M.scores(h,tt['query'],a)[0]
                    key=f'{seed}_{variant}_k{k}';arrays[key]=z.cpu().numpy()
                    fits[key]=cpu(dict(h=h,a=a))
                    rows.append(dict(key=key,seed=seed,k=k,variant=variant,
                                     support_ids=p['trial_ids'][si].tolist(),query_ids=p['trial_ids'][qi].tolist(),y_true=labels.tolist()))
                # Historical fixed and selected controls are never replaced.
                expected=archive[f'{seed}_noise_cosine_fixed_k{k}']
                actual=arrays[f'{seed}_response_residual_k{k}']
                np.testing.assert_allclose(actual,expected,atol=2e-4,rtol=2e-4)
                np.testing.assert_array_equal(actual.argmax(-1),expected.argmax(-1))
                maximum=max(maximum,float(abs(actual-expected).max()))
                ch=temporal['choices'][f'noise_cosine_k{k}']
                h,a=fit(st,task,reference,k,ch['strength'],ch['mix'])
                selected=M.scores(h,task['query'],a)[0]
                expected=archive[f'{seed}_noise_cosine_selected_k{k}']
                np.testing.assert_allclose(selected.cpu().numpy(),expected,atol=2e-4,rtol=2e-4)
                np.testing.assert_array_equal(selected.argmax(-1).cpu().numpy(),expected.argmax(-1))
                cached=direct(h,a,design,qx['support'])
                torch.testing.assert_close(cached,selected,atol=2e-4,rtol=2e-4)
                torch.testing.assert_close(cached.argmax(-1),selected.argmax(-1),atol=0,rtol=0)
                cached_maximum=max(cached_maximum,float(abs(cached-selected).max()))
                arrays[f'{seed}_retained_selected_k{k}']=selected.cpu().numpy()
                if not k:
                    for first,second in [('prior_diag','response_diag'),('prior_residual','response_residual'),('unit_precision','response_residual'),('source_ea','response_residual')]:
                        np.testing.assert_array_equal(arrays[f'{seed}_{first}_k0'],arrays[f'{seed}_{second}_k0'])
                if seed!=71:continue
                # Source-selected model's full preparation from processed Support.
                def prepare():
                    ea=data.C.whitening(data.C.covariance(data.C.norm(p['X'][si]))) if k else source_ea
                    x=eeg(si,ea) if k else torch.empty(0,8,design.shape[1],device='cuda')
                    ss=stats(x,design,torch.tensor(p['y'][si],device='cuda'))
                    hh,aa=fit(st,ss,reference,k,ch['strength'],ch['mix'])
                    templates=(design-design.mean(1,keepdim=True))@hh[0]
                    weighted_templates=templates@aa[0]
                    norms=(templates*weighted_templates).sum((1,2)).clamp_min(1e-10)
                    return ea,aa,weighted_templates,norms
                ea,aa,templates,norms=prepare()
                def predict(indices):
                    x=eeg(indices,ea);x=x-x.mean(-1,keepdim=True)
                    num=torch.einsum('nct,ktc->nk',x,templates)
                    den=torch.einsum('nct,cd,ndt->n',x,aa[0],x).clamp_min(1e-10)
                    return 10*num/torch.sqrt(den[:,None]*norms[None])
                torch.testing.assert_close(predict(qi),selected,atol=2e-4,rtol=2e-4)
                assert torch.equal(predict(qi[:1]).argmax(-1),selected[:1].argmax(-1))
                count=design.shape[0];times=design.shape[1];channels=8;basis=42
                costs.append(dict(k=k,seed=seed,selection=ch,support_trials=len(si),
                                  calibration_stimulus_seconds=float(len(si)*(4.2 if args.dataset=='thielen' else 2.2)),
                                  prepare=measure(prepare,3),inference_b1=measure(lambda:predict(qi[:1])),
                                  inference_b20=measure(lambda:predict(qi),3),
                                  learned_scalars=sum(v.numel() for v in st.values()),
                                  learned_tensor_bytes=sum(v.numel()*v.element_size() for v in st.values()),
                                  design_bytes=design.numel()*design.element_size(),
                                  weight_bytes=weight.numel()*weight.element_size(),
                                  source_ea_bytes=source_ea.nbytes,
                                  reference_bytes=sum(v.numel()*v.element_size() for v in reference.values()),
                                  template_bytes=templates.numel()*templates.element_size(),
                                  input_b1_bytes=channels*times*4,
                                  inference_dense_MACs_subset=times*(channels*channels+count*channels+channels*channels),
                                  support_dense_MACs_subset=len(si)*times*(channels*channels+basis*basis+basis*channels+channels*channels),
                                  flops_scope='2 per listed MAC; excludes FFT, solve/eigh, normalization and reductions',
                                  process_rss_bytes=psutil.Process().memory_info().rss))
            print('K_COMPLETE',args.dataset,args.target,k,round(time.time()-started,2),flush=True)
        # Poison other query inputs to verify fixed-model batch independence.
        st=states[71];task=tasks['support'];ch=temporal['choices']['noise_cosine_k3']
        h,a=fit(st,task,reference,3,ch['strength'],ch['mix'])
        alt=qx['support'].clone();alt[1:]*=7
        torch.testing.assert_close(direct(h,a,design,alt)[0],direct(h,a,design,qx['support'])[0],atol=0,rtol=0)
    prefix='smoke_' if args.smoke else ''
    paths={name:ROOT/(prefix+name)/args.dataset/f't{args.target:02d}.{ext}' for name,ext in [('results','json'),('scores','npz'),('statistics','pt')]}
    for path in paths.values():path.parent.mkdir(parents=True,exist_ok=True);assert not path.exists()
    torch.save(dict(states=cpu(states),reference=cpu(reference),tasks=statistics,fits=fits),paths['statistics'])
    np.savez_compressed(paths['scores'],**arrays)
    result=dict(status='complete',dataset=args.dataset,target=args.target,smoke=args.smoke,
                seeds=list(seeds),role=role,rows=rows,costs=costs,reused=dict(angular=op,fair=fp,temporal=tp),
                data_sha256=data.manifest_sha,codes_sha256=data.codes_sha,
                scores_sha256=sha(paths['scores']),statistics_sha256=sha(paths['statistics']),
                plan_sha256=sha(ROOT/'frozen_plan.json'),archive_max_score_error=maximum,
                cache_max_score_error=cached_maximum,
                audits=dict(source_target_exclusion=True,unchanged_data=True,no_query_fit=True,
                            historical_selected_and_fixed_replayed=True,k0_invariants=True,
                            query_batch_isolation=True,no_new_selection=True),
                seconds=time.time()-started,hardware=dict(gpu=torch.cuda.get_device_name(0),
                    torch=torch.__version__,cuda=torch.version.cuda,python=sys.version,
                    threads=torch.get_num_threads(),CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES')))
    paths['results'].write_text(json.dumps(result),encoding='utf-8')
    print('FOLD_COMPLETE',args.dataset,args.target,round(time.time()-started,2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--dataset',choices=('thielen','cv100'),required=True)
    parser.add_argument('--target',type=int,required=True);parser.add_argument('--smoke',action='store_true')
    with threadpool_limits(limits=1):main(parser.parse_args())
