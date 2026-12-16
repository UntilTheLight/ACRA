"""Extra post-run numerical audit, fixed target1 subset in both datasets.

All five source-held groups, methods, seeds, budgets and grid points are checked.
Preserves original GPU counts/choices. This is not a new performance experiment.
"""
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

R=Path(__file__).resolve().parent
B=R.parent


def load(p,n):
    s=importlib.util.spec_from_file_location(n,p)
    m=importlib.util.module_from_spec(s)
    sys.modules[n]=m
    s.loader.exec_module(m)
    return m


def main():
    start=time.time()
    torch.set_num_threads(1)
    core=load(B/'n3_core_mechanism_20261029/local_verify.py','inner_rebuild_raw')
    V=load(B/'n3_temporal_noise_20261105/local_verify.py','inner_rebuild_score')
    A=load(R/'local_verify.py','inner_rebuild_helpers')
    groups=0
    differences=[]
    decisions=[]
    for ds in ('thielen','cv100'):
        refdir=B/'n3_core_mechanism_20261029/snapshot/reference'/ds
        design=np.load(refdir/'design.npy').astype(float)
        raw={}
        own={}
        for row in json.loads((refdir/'manifest.json').read_text())['subjects']:
            p=B/('server_n2_public_20261013' if ds=='thielen' else
                 'n3_third_dataset_20261029/snapshot')/row['file']
            assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
            with np.load(p) as z:
                raw[row['subject']]={key:z[key] for key in z.files}
            trial=raw[row['subject']]
            ii=trial['block']<=3
            x=core.C.norm(trial['X'][ii])
            ea=core.C.whitening(core.C.covariance(x))
            own[row['subject']]=np.einsum('dc,nct->ndt',ea,x).astype('float32').astype(float)
        target=1
        ck=torch.load(R/'snapshot/checkpoints'/ds/'t01.pt',map_location='cpu',weights_only=False)
        old=torch.load(B/'n3_zero_angular_20261104/snapshot/checkpoints'/ds/'t01.pt',map_location='cpu',weights_only=False)
        temp=torch.load(B/'n3_temporal_noise_20261105/snapshot/checkpoints'/ds/'t01.pt',map_location='cpu',weights_only=False)
        rebuilt={key:np.zeros_like(val) for key,val in ck['grids'].items()}
        offset=0
        for ir,role in enumerate(ck['inner_roles']):
            ids=role['train']
            assert target not in ids+role['held'] and not set(ids)&set(role['held'])
            name=f'inner{ir}'
            bank=A.npy(old['banks'][name])
            op=temp['operators'][name]
            assert ids==bank['ids']==op['source_ids']
            weight=op['weights']['noise'].astype(float)
            dd=A.filt(design,weight,1)
            parts=[A.sufficient(A.filt(own[s],weight,-1),dd,
                raw[s]['y'][raw[s]['block']<=3]) for s in ids]
            ref={key:np.mean([part[key] for part in parts],axis=0)
                 for key in ('g','b','xx')}
            states={(seed,method):A.npy(ck['states'][f'{name}_{seed}_{method}'])
                    for seed in A.SEEDS for method in A.RECIPES}
            for j,person in enumerate(role['held']):
                p=raw[person]
                qi=np.flatnonzero(p['block']==5 if ds=='thielen' else p['block']>=11)
                for k in range(4):
                    si=np.flatnonzero(p['block']<=k)
                    xs=core.C.norm(p['X'][si]) if k else np.empty((0,8,design.shape[1]))
                    ea=core.C.whitening(core.C.covariance(xs)) if k else bank['w0']
                    ss=np.einsum('dc,nct->ndt',ea,xs).astype('float32').astype(float)
                    qq=np.einsum('dc,nct->ndt',ea,core.C.norm(p['X'][qi])).astype('float32').astype(float)
                    ss=A.filt(ss,weight,-1) if k else ss
                    qq=A.filt(qq,weight,-1)
                    tt=A.sufficient(ss,dd,p['y'][si])
                    qq-=qq.mean(-1,keepdims=True)
                    dc=dd-dd.mean(1,keepdims=True)
                    tt['query']=dict(cross=np.einsum('nct,ktp->nkpc',qq,dc,optimize=True)[None],
                        cov=np.einsum('nct,ndt->ncd',qq,qq,optimize=True)[None],
                        design=dc.swapaxes(-1,-2)@dc)
                    for js,seed in enumerate(A.SEEDS):
                        for method in A.RECIPES:
                            key=f'{method}_k{k}'
                            for ix,ch in enumerate(A.configs(k)):
                                z=V.score(states[seed,method],tt,ref,k,ch,None,False)
                                count=int(sum(z.argmax(-1)==p['y'][qi]))
                                saved=int(ck['grids'][key][offset+j,js,ix])
                                rebuilt[key][offset+j,js,ix]=count
                                groups+=1
                                if count!=saved:
                                    detail=dict(dataset=ds,target=1,inner=ir,
                                        held=person,seed=seed,method=method,k=k,index=ix,
                                        numpy_correct=count,server_correct=saved)
                                    differences.append(detail)
                                    np.savez_compressed(R/f'inner_selection_difference_{len(differences)}.npz',
                                        numpy_scores=z,y_true=p['y'][qi])
                                    print('INNER_COUNT_DIFFERENCE',json.dumps(detail),flush=True)
            offset+=len(role['held'])
            print('INNER_SUBSET_REPLAY',ds,ir,'groups',groups,
                'count_differences',len(differences),'seconds',round(time.time()-start,1),flush=True)
        for key,grid in rebuilt.items():
            total=grid.sum((0,1))
            saved=ck['choices'][key]['index']
            chosen=int(total.argmax())
            decisions.append(dict(dataset=ds,target=1,method_k=key,
                saved_index=saved,numpy_index=chosen,same_index=saved==chosen,
                saved_index_still_maximal=bool(total[saved]==total.max())))
    out=dict(status=('passed' if not differences else 'counts_differ_choices_unchanged')
        if all(x['same_index'] for x in decisions) else 'needs_selection_investigation',
        score_groups=groups,roles=10,target_subset=dict(thielen=[1],cv100=[1]),
        count_differences=differences,decisions=decisions,
        full_inner_replay=False,post_run_engineering_audit=True,
        original_choices_modified=False,independent_confirmation=False)
    (R/'inner_subset_verification.json').write_text(json.dumps(out,indent=2))
    print(json.dumps({k:v for k,v in out.items() if k!='decisions'},indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
