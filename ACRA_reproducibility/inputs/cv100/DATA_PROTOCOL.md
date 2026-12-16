# CastillosCVEP100 full LOSO extension, locked before outer predictions

Selected to contrast standard m-sequence stimulation against Burst, not to
replace any lower-performing dataset. Official original files already exist
on active server, Zenodo8255618 ZIP MD5 51aafc3d0a0a7e91244e2743043c5950.
Use P1..P12_mseq100.set/.fdt only. Same12people as Burst100/CVEP40;
this is a stimulus-condition validation, NOT an independent third cohort.
Thielen2015 was examined but its3fixed trials/class cannot support k3 with
held-out Query under the unchanged per-class calibration definition.

12-fold LOSO, all12targets, all4official labels, k0/1/2/3per class(total0/4/8/12).
Firstk blocks Support; Query blocks11-15 fixed20trials, block10 guard.
Native500Hz,2.2s1100samples,1-60Hz4th-orderButterworth SOS zero-phase
within each cropped trial, no cross-trial filtering; same8channels asBurst:
O1,O2,Oz,Pz,P3,P4,P8,P7. No resampling to512Hz merely for appearance.
Thielen's 4.2s exceeds this dataset's2.2s stimulation; never pad/repeat EEG.
Original annotation suffix1..4 maps0..3; candidate codebook recovered from
public stimulus metadata and checked identical for each official target
across all subjects. Unlike Burst's360-frame annotation, mseq100 annotations
contain exactly132frames. Use those132frames at60Hz; no target-label class permutation,
query-attended code input, latency/window/channel tuning or repeated EEG.

Source-only EA and residuals at k0; Support-only EA/residuals at positivek.
Every Query trial normalized independently. No unused target data/Query
statistics allowed to fit weights, EA, residuals, checkpoint or adaptation.
Full outer target isolation; official unchanged public model architectures
via existing wrappers. EA and noEA branches both retained for baselines.

Matched N3 vs lag-prior N3: three seeds71/172/273, identical source-person
minibatch4 schedules,160updates alternatingk1/3, unchanged loss/optimizer
from full Thielen/Burst lag experiment. Report fixed160/ridge.1/mix.5 AND
five-group source-selected settings, never select the best outer arm/seed.
Selection grid checkpoint0/40/80/120/160,ridgeNone/.01/.1/1/10,mix0/.5/1;
equal held-source-person weighting, seeds averaged within person.

Baseline panel, fixed before CVEP100 outer scores: EEGNet,EEGNeX,CTNet,
ATCNet,HEEGNet,TimesNet; each with and without externalEA. This includes
the strongest neural references from prior datasets, not only weak models.
Retain existing fixed-budget source-validation/adaptation rules, record the
fact N3 uses5source groups while neural baselines use1held source. Do not
claim search budgets identical across architecture families. HEEGNet uses
official unchanged architecture, strict inductive/source-or-support-only
domain statistics; no full-query SFUDA. Original-paper reproducibility is
a separate question. No new rCCA runs requested for this panel.

Report Accuracy,BalancedAccuracy,Macro-F1,stimulusITR(2.2s),ITIinclusive
ITR(2.9s),subjectmean/SD/descriptive95%CI,Supporttrials/time/reduction
relative9availableblocks. N3 average seeds within person, no pseudoN.
Primary four exploratory tests lag-original k1/3 separately for fixed and
source-selected arm, Holm4; repeatedly explored related cohort, no claim
of untouched confirmation. Save full logs/checkpoints/grids/predictions,
audit labels/IDs and exclusion before aggregating complete12subjects.
Retain Thielen,Burst,Ricker and allnegative results. No dataset selection
based on preliminary performance and no automatic expanding search.
