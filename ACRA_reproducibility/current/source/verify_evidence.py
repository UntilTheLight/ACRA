"""Replay registered local evidence checks without training or model selection.

All inputs are frozen inside this draft. Prediction-level checks performed when
freezing the wider research archive are separately recorded, not rerun here.
"""
from pathlib import Path
import hashlib, json, re
import numpy as np
import pandas as pd
from scipy.stats import t

R = Path(__file__).resolve().parents[1]
P = pd.read_csv(R/'data/participants.csv')
S = pd.read_csv(R/'data/summary.csv')
OUR = 'Our (retained temporal-weighted N3)'
keys = ['dataset', 'model', 'alignment', 'k']
assert not P.duplicated(keys+['subject']).any()
assert not S.duplicated(keys).any()
assert len(S) == 324 and len(P) == 6804
replayed = []
for row in S.itertuples():
    mask = np.ones(len(P), dtype=bool)
    for k in keys:
        mask &= P[k].eq(getattr(row,k)).to_numpy()
    g = P.loc[mask].sort_values('subject')
    n = 30 if row.dataset == 'thielen' else 12
    assert g.subject.tolist() == list(range(1,n+1))
    for metric in ['accuracy','macro_f1','itr']:
        m = float(g[metric].mean()); sd = float(g[metric].std(ddof=1))
        half = float(t.ppf(.975,n-1)*sd/np.sqrt(n))
        np.testing.assert_allclose(
            [m,sd,m-half,m+half],
            [getattr(row,metric+s) for s in ['_mean','_sd','_ci_low','_ci_high']],
            atol=1e-10, rtol=1e-12)
    j,dur = (20,4.2) if row.dataset=='thielen' else (4,2.2)
    assert row.support_trials == row.k*j
    np.testing.assert_allclose(row.support_seconds,row.k*j*dur)
    replayed.append(dict(dataset=row.dataset,model=row.model,alignment=row.alignment,k=row.k,n=n))

# Primary response row is not replaced by a maximum across methods/settings.
base = pd.read_csv(R/'data/original/main_subjects.csv')
for ds in ['thielen','cv100']:
    for k in range(4):
        a=P[(P.dataset==ds)&(P.model==OUR)&(P.alignment=='EA')&(P.k==k)].sort_values('subject')
        b=base[(base.dataset==ds)&(base.model==OUR)&(base.alignment=='EA')&(base.k==k)].sort_values('subject')
        np.testing.assert_allclose(a[['accuracy','macro_f1','itr']],b[['accuracy','macro_f1','itr']],atol=1e-12)

# Printed primary-table cells and retained multi-metric row.
table_cell_count = 0
for i,ds in [(1,'thielen'),(2,'cv100')]:
    text=(R/f'tables/table{i}.tex').read_text(encoding='utf8')
    cells=re.findall(r'([0-9]+\.[0-9]{2})\\pm([0-9]+\.[0-9]{2})',text)
    assert len(cells)==28*4
    row_labels={'EEGNet, full FT':'EEGNet (full FT)',
                'c-VEP EEGNet':'CVEP_EEGNet_LNSE',
                'c-VEP EEGNet (LN+SE)':'CVEP_EEGNet_LNSE',
                'ACRA':OUR, 'ACRA-CF':'Ordinary weighted-fit prior ridge (control)',
                'Ours (ACRA)':OUR,
                'Weighted prior ridge':'Ordinary weighted-fit prior ridge (control)',
                'Public TransferLCMV':'Public third-party TransferLCMV',
                'Miao TTCA (SOS wrapper)':'Miao TTCA (SOS numeric wrapper)',
                'Miao TTCA (adapted)':'Miao TTCA (SOS numeric wrapper)',
                'Miao TTCA (protocol-adapted)':'Miao TTCA (SOS numeric wrapper)'}
    for line in text.splitlines():
        if not re.search(r'\d\.\d{2}\\pm\d', line): continue
        parts=line.split(' & ');label=parts[0].removeprefix(r'\quad ')
        model=row_labels.get(label,label)
        for a, fields in [('none',parts[1:5]),('EA',parts[5:9])]:
            row_cells=re.findall(r'([0-9]+\.[0-9]{2})\\pm([0-9]+\.[0-9]{2})',' & '.join(fields))
            actual=S[(S.dataset==ds)&(S.model==model)&(S.alignment==a)].sort_values('k')
            assert actual.k.tolist()==[0,1,2,3],(ds,model,a)
            expected=[(f'{r.accuracy_mean:.2f}',f'{r.accuracy_sd:.2f}') for r in actual.itertuples()]
            assert row_cells==expected,(ds,model,a)
    table_cell_count += len(cells)
t3=(R/'tables/table3.tex').read_text(encoding='utf8')
for row in S[(S.model==OUR)&(S.alignment=='EA')].itertuples():
    line=next(x for x in t3.splitlines() if x.startswith(('Thielen2021' if row.dataset=='thielen' else 'CVEP100')+f' & {row.k} &'))
    expected=[f'{row.accuracy_mean:.2f}', f'{row.accuracy_sd:.2f}',
              f'{row.accuracy_ci_low:.2f}', f'{row.accuracy_ci_high:.2f}',
              f'{row.macro_f1_mean:.2f}', f'{row.itr_mean:.2f}']
    for value in expected: assert value in line,(value,line)

# Resource and mechanism figures are distinct from selected main results.
ablation_summary=pd.read_csv(R/'data/original/ablation.csv')
ablation_people=pd.read_csv(R/'data/original/deployment_subjects.csv')
ablation_labels={'Fixed / diagonal':'prior_diag',
                 'Fixed / residual':'prior_residual',
                 'Updated / diagonal':'response_diag',
                 'Updated / residual':'response_residual'}
ablation_cell_count=0
for number,ds in [(4,'thielen'),(5,'cv100')]:
    text=(R/f'tables/table{number}.tex').read_text(encoding='utf8')
    assert '$k=0$ & $k=1$ & $k=2$ & $k=3$' in text
    n=30 if ds=='thielen' else 12
    for label,variant in ablation_labels.items():
        q=ablation_summary[(ablation_summary.dataset==ds)&
                           (ablation_summary.variant==variant)].sort_values('k')
        assert q.k.tolist()==[0,1,2,3] and q.subjects.eq(n).all()
        line=next(v for v in text.splitlines() if v.startswith(label+' & '))
        cells=re.findall(r'([0-9]+\.[0-9]{2})\\pm([0-9]+\.[0-9]{2})',line)
        expected=[(f'{r.accuracy_mean:.2f}',f'{r.accuracy_sd:.2f}') for r in q.itertuples()]
        assert cells==expected,(ds,variant)
        for row in q.itertuples():
            g=ablation_people[(ablation_people.dataset==ds)&
                              (ablation_people.variant==variant)&
                              (ablation_people.k==row.k)].sort_values('subject')
            assert g.subject.tolist()==list(range(1,n+1))
            np.testing.assert_allclose([g.accuracy.mean(),g.accuracy.std(ddof=1)],
                                      [row.accuracy_mean,row.accuracy_sd],atol=1e-10)
        ablation_cell_count+=len(cells)
    for fixed,updated in [('prior_diag','response_diag'),
                          ('prior_residual','response_residual')]:
        def k0(variant):
            return ablation_people[(ablation_people.dataset==ds)&
                                   (ablation_people.variant==variant)&
                                   (ablation_people.k==0)].sort_values('subject').accuracy.to_numpy()
        np.testing.assert_array_equal(k0(fixed),k0(updated))

cost=pd.read_csv(R/'data/original/costs.csv')
assert len(cost)==8 and cost.learned_scalars.eq(386).all()
assert cost.learned_bytes.eq(1544).all()
combined=(R/'tables/ablation_tnsre.tex').read_text(encoding='utf8')
assert len(re.findall(r'([0-9]+\.[0-9]{2})\\pm([0-9]+\.[0-9]{2})',combined))==32
for ds,title in [('thielen','Thielen2021'),('cv100','CastillosCVEP100')]:
    for label,variant in ablation_labels.items():
        line=next(v for v in combined.splitlines() if v.startswith(title+' & '+label+' & '))
        q=ablation_summary[(ablation_summary.dataset==ds)&(ablation_summary.variant==variant)].sort_values('k')
        assert re.findall(r'([0-9]+\.[0-9]{2})\\pm([0-9]+\.[0-9]{2})',line)==[
            (f'{r.accuracy_mean:.2f}',f'{r.accuracy_sd:.2f}') for r in q.itertuples()]
cost_table=(R/'tables/cost_tnsre.tex').read_text(encoding='utf8')
for r in cost.itertuples():
    title='Thielen2021' if r.dataset=='thielen' else 'CastillosCVEP100'
    line=next(v for v in cost_table.splitlines() if v.startswith(f'{title} & {r.k} & '))
    expected=[f'{r.calibration_stimulus_seconds:.1f}',f'{r.calibration_ms_median_of_subject_medians:.2f}',
              f'{r.b1_ms_median_of_subject_medians:.3f}']
    assert line.split(' & ')[-3:]==expected[:2]+[expected[2]+r' \\']
D=pd.read_csv(R/'data/original/subspace_subjects.csv')
C=pd.read_csv(R/'data/original/subspace_contrasts.csv')
mechanism=[]
for ds in ['thielen','cv100']:
    for k in [1,2,3]:
        def v(f):
            return D[(D.dataset==ds)&(D.alignment=='support')&(D.k==k)&(D.family==f)].sort_values('subject').accuracy.to_numpy()
        delta=v('full_response')-v('full_channel')
        row=C[(C.dataset==ds)&(C.k==k)&(C.contrast=='support/full_response-support/full_channel')].iloc[0]
        half=t.ppf(.975,len(delta)-1)*delta.std(ddof=1)/np.sqrt(len(delta))
        np.testing.assert_allclose([delta.mean(),delta.mean()-half,delta.mean()+half],
                                  [row['mean'],row.ci_low,row.ci_high],atol=1e-10)
        mechanism.append(dict(dataset=ds,k=k,full_response_minus_channel=float(delta.mean())))

settings=pd.read_csv(R/'data/source_selected_settings.csv')
assert len(settings)==42*4 and not settings.duplicated(['dataset','subject','k']).any()
assert settings[settings.k==0].residual_mix.eq(0).all()
assert set(settings.residual_mix)<=set([0.,.5,1.])

tex=(R/'main.tex').read_text(encoding='utf8')
assert not re.search(r'\b(first-ever|unprecedented|first to propose)\b',tex,re.I)
assert 42*8+42+8==386
assert 'ACRA-CF fits $H_0$ in the $L$-weighted domain' in tex
report=dict(status='passed_registered_local_checks',complete_metric_groups=len(S),
            complete_participant_rows=len(P),recomputed_metrics_per_group=12,
            printed_primary_accuracy_cells=table_cell_count,retained_multimetric_rows=8,
            printed_deployment_ablation_cells=ablation_cell_count,
            combined_deployment_table_cells=32,printed_resource_rows=8,
            zero_calibration_ablation_rows=8,k0_response_on_off_identical=True,
            source_selected_settings_rows=len(settings),mechanism_contrasts=mechanism,
            learned_scalars_both_datasets=386,source_training_rerun=False,
            scope='All 324 metric groups, primary printed cells and retained metrics, 32 deployment-ablation cells reaggregated from participant records, k0 response-on/off identity, six named mechanism contrasts, parameter/resource counts, support counts, and selected-settings inventory. This does not rerun training or establish completeness of all prose claims.',
            files={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in [R/'data/participants.csv',R/'data/summary.csv',R/'main.tex']})
(R/'audit/evidence_checks.json').write_text(json.dumps(report,indent=2),encoding='utf8')
print(json.dumps({k:v for k,v in report.items() if k not in ['files','mechanism_contrasts']},indent=2))
