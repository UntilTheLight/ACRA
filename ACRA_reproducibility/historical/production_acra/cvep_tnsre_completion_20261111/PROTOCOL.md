# Fixed completion protocol — 2026-11-11

This stage adds retrospective robustness checks on already explored cohorts.
It does not constitute independent population confirmation. All historical
code, public upstream implementations and results remain untouched.

## Neural repetitions

Datasets: all 30 Thielen2021 and all 12 CastillosCVEP100 (mseq100) subjects.
Unchanged existing arrays, filters, channels, official labels, trial IDs,
query blocks, k=0/1/2/3 per-class support budgets, five inner source groups,
source-only zero-shot EA and support-only positive-k EA. Report EA and none
separately, never choose between them using outer scores.

Architectures: official HEEGNet, public EEGNet with full-network target
fine-tuning, author c-VEP EEGNet with LN+SE. Base seeds 71,172,273; source
role seed = base + outer target + 1000*role index (full refit index=5).
Seed 71 results are reused only after role/protocol/upstream/checkpoint hash
verification. Seeds 172/273 are trained from scratch. Each seed independently
chooses checkpoints and adaptation settings on all inner held subjects.
HEEGNet uses its existing source epochs [0,10,20,30,50,75,100], official
source/support refit and no target gradient steps. LN+SE uses existing source
updates [0,40,80,120,160,400,800], support steps [0,5,20], lr=1e-4.
EEGNet full fine-tuning uses exactly its archived source schedule and target
steps [0,5,20,50], lr=[1e-4,1e-3], no source anchoring, frozen BN/dropout in
eval mode. Joint selection uses first maximum of held-subject mean accuracy.
Average seeds within each participant before subject-level summaries/tests.
Do not replace other one-seed architecture results with a three-seed label.

## Adaptation-space regularization robustness

Frozen source response/precision/channel weights and temporal-noise operators
from verified archived checkpoints. Families: prior, diagonal_channel,
full_channel, full_response. Common P-metric ridge objective and identical
scoring; only the allowed update subspace differs. For each family and k>0,
select its own strength from [disabled,0.01,0.1,1,10] by summed integer correct
counts over all held source participants and all three seeds. First maximum
wins. k=0 is the shared prior, no target fit. EA is the fixed main arm. Keep
the existing fixed-lambda=0.1 diagnostic separate. Record inner grids,
outer predictions, support SSE and effective df (sum across outputs), hashes,
and query isolation. No outer labels enter selection.

## Delivery and statistics

New formal decoder must use one channel metric A in the template norm,
matching the experimental scorer; the old A-squared historical portable
decoder is retained without changes. Check all 42 folds, actual archived
scores and predicted labels. Export processed-query fixed I/O and source
states with clear preprocessing boundaries.

The subspace inferential family is 3 pairwise comparisons (full_response
versus prior/diagonal_channel/full_channel) x 3 positive k x 2 datasets =18;
report all paired subject differences with Holm-18, exploratory qualification.
Neural repetition family is Ours+EA versus each of the three repeated
architectures, 4 k, 2 datasets, 2 baseline EA arms =48 comparisons, Holm-48.
Preserve the pre-existing expansion Holm-96 family as its own analysis.
Use paired bootstrap 95% intervals and paired sign permutation tests as in
the existing analysis, subjects as the unit; no folds/seeds treated as
independent samples. Report accuracy, macro-F1, SD and stimulus-only ITR.
No new figure is required to launch these experiments.
