# Equal adaptation-selection budget, exploratory mechanism comparison

Thielen2021 full30 LOSO, 1–60Hz/512Hz/2150samples; CastillosCVEP100 mseq100
full12 LOSO, 1–60Hz/500Hz/1100samples; original eight channels/official labels,
k0/1/2/3 per class and fixed Query trials. Source-only EA/residual at k0,
Support-only EA/residual at positive k; Query never fits/selects parameters.

Reuse immutable audited source states and five held-source grids. Source
training fixed160 steps (no checkpoint search), seeds71/172/273; compare
matched-observation code ridge, source_supervised, n3_meta, lag_meta.
Ridge has no gradient optimization; trained methods share160-step schedule
and observation weighting. Ridge fitting loss/learned channel weights differ:
ridge contrast is NOT a pure meta objective intervention. Source_supervised
vs n3_meta is the matched training-objective comparison.

All methods have identical adaptation-selection budget: strength
[None,.01,.1,1,10] x mix[0,.5,1] for k>0; k0 three mixes only. Average seeds
within held subject, then equal-weight all held sources, deterministic first
tie. No choice uses outer target results. Ridge strength is in response-normal
equation units, same as N3; lag variant additionally has learned precision.
Main arm equal_selected; fixed(.1,.5) sensitivity also retained, no picking
the better arm after seeing results. Source ridge coefficient itself fixed.1.

This compares the multichannel Gaussian/MAP response-prior principle with
N3's training recipes; it is a project mechanism control, NOT an official
PyntBCI or original-paper reproduction. Official CCA also estimates spatial
filters and its basis/centering can differ. No rCCA main performance table.
Check normal equation against an independent numpy solve; preserve official
prior formula attribution rather than call a known solve novel.

Report Accuracy, MacroF1, BA, stimulus/exact/operational ITR, SD/t95%CI,
per-class k and total Support/time/reduction. Thielen operational ITR NA
(ITI unknown); CV100 verified cycle2.9s. Subject is inference unit; average
seeds within subject. Main paired tests n3_meta-source_supervised,
lag_meta-n3_meta, n3_meta-code_ridge, two datasets x fourk x threecontrasts,
Holm24 two-sided Wilcoxon. These are explored cohorts, not untouched tests.
Full42folds required; all hashes, roles, grids, states, predictions saved.
