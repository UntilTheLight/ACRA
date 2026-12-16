"""Portable replay of the frozen update-space table; never fits a model.

The contrast implementation preserves analyze_completion.py::contrast's RNG
order, discretization and sign test. Original script SHA256:
5a4ee52bcde63c4df7aeed9cbe6894426a3b6accb695b56f508e7c22e6d81f39.
All runtime inputs are relative to this manuscript package.
"""
from pathlib import Path
import hashlib, itertools, json, re
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/original'
AUDIT=ROOT/'audit'; AUDIT.mkdir(exist_ok=True)

def contrast(a,b):
    delta=np.rint((np.array(a)-np.array(b))*60/100).astype('int64')
    x=delta*100/60; n=len(x); rng=np.random.default_rng(182711)
    boot=x[rng.integers(0,n,size=(20000,n))].mean(1)
    lo,hi=np.percentile(boot,[2.5,97.5]); observed=abs(int(delta.sum()))
    if n<=16:
        signs=np.array(list(itertools.product([-1,1],repeat=n)))
        p=float((abs(signs@delta)>=observed).mean())
    else:
        signs=rng.choice(np.array([-1,1],dtype='int8'),size=(100000,n))
        p=float((1+(abs(signs@delta)>=observed).sum())/100001)
    return dict(difference_pp=float(x.mean()),bootstrap_ci_low=float(lo),
                bootstrap_ci_high=float(hi),p_sign_permutation=p,
                wins=int((delta>0).sum()),ties=int((delta==0).sum()),
                losses=int((delta<0).sum()))

sources={key:DATA/name for key,name in {
    'fixed_people':'subspace_subjects.csv',
    'fixed_contrasts':'subspace_contrasts.csv',
    'selected_people':'selected_subspace_subjects.csv',
    'selected_contrasts':'selected_subspace_contrasts.csv'}.items()}
fixed=pd.read_csv(sources['fixed_people'])
fixed=fixed[fixed.alignment.eq('support')]
selected=pd.read_csv(sources['selected_people'])
fc=pd.read_csv(sources['fixed_contrasts'])
sc=pd.read_csv(sources['selected_contrasts'])
assert len(sc)==18 and not sc.duplicated(['dataset','k','lhs','rhs']).any()

replayed=[]
for row in sc.itertuples():
    q=selected[selected.dataset.eq(row.dataset)&selected.k.eq(row.k)]
    a=q[q.family.eq(row.lhs)].sort_values('subject')
    b=q[q.family.eq(row.rhs)].sort_values('subject')
    n=30 if row.dataset=='thielen' else 12
    assert a.subject.tolist()==b.subject.tolist()==list(range(1,n+1))
    assert a.seeds.eq(3).all() and b.seeds.eq(3).all()
    value=contrast(a.accuracy.to_numpy(),b.accuracy.to_numpy())
    for key in value:
        np.testing.assert_allclose(value[key],getattr(row,key),atol=1e-12,rtol=1e-12)
    replayed.append(value['p_sign_permutation'])
order=np.argsort(replayed,kind='stable')
holm=np.minimum(1,np.maximum.accumulate((18-np.arange(18))*np.array(replayed)[order]))
np.testing.assert_allclose(holm,sc.p_holm.to_numpy()[order],atol=1e-12)

table=(ROOT/'tables/update_space.tex').read_text(encoding='utf8')
printed=[line for line in table.splitlines()
         if line.startswith(('Thielen2021 &','CastillosCVEP100 &'))]
assert len(printed)==6
rows=[]
for ds,n in [('thielen',30),('cv100',12)]:
    for regime,people in [('Fixed',fixed),('Source-selected',selected)]:
        for k in [1,2,3]:
            q=people[people.dataset.eq(ds)&people.k.eq(k)]
            a=q[q.family.eq('full_response')].sort_values('subject')
            b=q[q.family.eq('full_channel')].sort_values('subject')
            assert a.subject.tolist()==b.subject.tolist()==list(range(1,n+1))
            delta=a.accuracy.to_numpy()-b.accuracy.to_numpy()
            if regime=='Fixed':
                half=t.ppf(.975,n-1)*delta.std(ddof=1)/np.sqrt(n)
                lo,hi=delta.mean()-half,delta.mean()+half
                old=fc[fc.dataset.eq(ds)&fc.k.eq(k)&fc.contrast.eq(
                    'support/full_response-support/full_channel')].iloc[0]
                np.testing.assert_allclose([delta.mean(),lo,hi],
                    [old['mean'],old.ci_low,old.ci_high],atol=1e-12)
                ci='paired participant t'; p=None
            else:
                old=sc[sc.dataset.eq(ds)&sc.k.eq(k)&sc.lhs.eq('full_response')&
                       sc.rhs.eq('full_channel')].iloc[0]
                lo,hi=old.bootstrap_ci_low,old.bootstrap_ci_high
                np.testing.assert_allclose(delta.mean(),old.difference_pp,atol=1e-12)
                ci='paired participant bootstrap'; p=float(old.p_holm)
            mean=float(delta.mean())
            if abs(mean)<1e-12: mean=0.
            label='Thielen2021' if ds=='thielen' else 'CastillosCVEP100'
            line=next(x for x in printed if x.startswith(f'{label} & {k} & '))
            parts=line.removesuffix(r' \\').split(' & ')
            assert len(parts)==9
            start=2 if regime=='Fixed' else 5
            expected=[f'{b.accuracy.mean():.2f}',f'{a.accuracy.mean():.2f}',
                      f'${mean:+.2f}$ [{lo:.2f}, {hi:.2f}]']
            assert parts[start:start+3]==expected,(label,k,regime,parts,expected)
            if p is not None: assert parts[8]==f'{p:.3f}'
            rows.append(dict(dataset=ds,regime=regime,k=k,subjects=n,
                channel_accuracy_mean=float(b.accuracy.mean()),
                full_response_accuracy_mean=float(a.accuracy.mean()),
                full_minus_channel_pp=mean,ci_low=float(lo),ci_high=float(hi),
                ci_method=ci,p_holm18=p))
pd.DataFrame(rows).to_csv(AUDIT/'update_space_summary.csv',index=False,float_format='%.15g')
report=dict(status='passed_update_space_checks',new_training=False,
    portable_relative_inputs=True,cohorts={'thielen':30,'cv100':12},
    table_rows_verified=len(printed),table_regime_combinations_verified=len(rows),
    selected_contrasts_replayed=len(sc),
    selected_holm_family_size=18,seed_handling='three seeds averaged within participant',
    fixed_interval='paired participant t; descriptive',
    selected_interval='20000 paired percentile bootstraps; RNG182711, bootstrap before signs',
    sign_test='exact 4096 signs for n12; 100000 draws plus-one rule for n30',
    scope='Replay of existing fitted LOSO outcomes, not independent data confirmation.',
    files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
           for p in [*sources.values(),ROOT/'tables/update_space.tex']})
(AUDIT/'update_space_checks.json').write_text(json.dumps(report,indent=2),encoding='utf8')
print(json.dumps({k:v for k,v in report.items() if k!='files'},indent=2))
