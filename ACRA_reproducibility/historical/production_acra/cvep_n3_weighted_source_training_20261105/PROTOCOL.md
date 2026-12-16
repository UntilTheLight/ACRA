# Matched weighted source fitting, full42 nested LOSO

Exploratory control following completed temporal_training_control. Both cohorts
already explored; no new independent confirmation or new mathematical primitive.
Thielen2021 30 folds/20 classes/2150 samples/512 Hz/1–60 Hz; CVEP100 mseq100
12 folds/4 classes/1100/500 Hz/1–60 Hz; unchanged filters, channels, official codes,
labels, fixed support blocks1..k and Query block5 / blocks11..15. k0123 per class.
Source-only EA/residual at k0, positive k support-only; no Query fit or TTA.

## Difference and question

Prior stage compared all old source recipes under the same inference weights,
but old H0 had been trained in unweighted geometry. This stage fits/trains H0
using the same fixed role-specific noise weight on EEG and D. Known weighted ridge
and ordinary source supervision are required controls. This is a necessary loss
consistency study, not by itself a novel GLS or meta-learning algorithm.

5 methods: archived_lag/noise unchanged; weighted_ridge; weighted_supervised;
weighted_meta (P=I); weighted_lag (learned positive diagonal P). All weights from
verified temporal stage source role, not tuned anew. Recompute source references.

Within each inner/outer training role, fixed seed71/172/273 samples4source subjects
without replacement per step, alternating k1/k3 for160 steps (same old schedule).
Only training-role subjects may supply source support or source query observations.
All new methods initialize H by ordinary weighted ridge with coefficient.1 using
the same schedule-weighted source observation measure: .5(pool sufficient stats
+query sufficient stats), averaged over scheduled observations. ridge and all
trained recipes share that initial state. This initial H need not equal old N3
initial H; new-vs-old is not a pure weighting intervention.
New ridge logw/logp=0. Supervised/meta train H,8logw; lag also42logp.160steps,
AdamW lr.005 weightdecay.001, gradientclip5, penalties.01. Source loss
CE(pool,noresponse)+CE(query,unadapted for supervised, adapted lambda.1 for meta).
Train residual mixing fixed.5; k0 not explicitly included in this new objective.
No best-epoch choice; retain final160, smoke2steps not cohort evidence.

## Equal validation and full production

Five held-source groups per outer, sources/held/target disjoint. Each new method
same lambda[None,.01,.1,1,10] x mix[0,.5,1], k0 only3mixes. Sum integer correct
counts across held subjects and3seeds, first argmax. Selected/fixed(.1,.5) arms.
Choices locked before first target task. Archived_lag must reproduce previous
temporal-stage selected/fixed scores and classes. All42 x5x2x4x3=5040groups.

## Primary analysis fixed before EEG

At k0 weighted_lag minus weighted_supervised and weighted_meta minus
weighted_supervised in each dataset, Holm4. Also retain lag−meta, each new recipe
minus weightedridge and archived_lag, all k, both arms, separate exploratory family.
No renaming whichever outer method wins asOur. Subject-level seed-averaged Acc,
Macro-F1, stimulus-only ITR, SD/95%CI, all adverse cells. Wilcoxon with disclosed
overlapping LOSO training and repeated cohort exploration. Not equivalence tests.

## Audit/readiness

Frozen hashes before launch, all42 or incomplete. Save all trained states/trace,
plans/roles, integergrids/choices, operatorSHA/sourceIDs, trial IDs, source states.
Query isolation for all methods. NumPy outer score replay and local source optimizer
replay for target1/seed71/outer/all3 learned methods (6fits), not allfoldtraining.
Exact temporal estimator audit reused. Local hash backup stage-only.
New training only valuable if it survives matched controls; no novelty certification
from accuracy, source learning alone, known ridge or renaming integrated modules.
