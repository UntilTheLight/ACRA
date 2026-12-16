# Repeated-trial temporal noise: locked exploratory mechanism diagnosis

Purpose: test whether time-correlated residual nuisance explains the apparent
benefit of code-induced second-order scoring. Temporal whitening, Welch spectra,
paired differences and GLS are known; no method novelty is claimed for this
diagnosis. No new candidate is called Our. Both cohorts have been explored.

Keep Thielen2021 all30 LOSO, 4.2s/512Hz/1–60Hz/8ch/20 official classes;
CVEP100 mseq100 all12 LOSO, 2.2s/500Hz/1–60Hz/8ch/4 official classes.
Same Support blocks1..k, fixed Query block5 or11..15, guard4/10, k0123 perclass.
EA is performed on the same original protocol inputs: source-only k0, support-only
positive k. Additional temporal weighting is a declared MODEL metric applied
equally to design, support and individual query, not a changed preprocessing
passband or extra target-fitted normalization. Query never fits a parameter.

Reuse immutable lag_meta160 states, old seeds71/172/273, and exact five inner
roles. Actual inner held and outer target excluded from every fitted noise
operator, reference, source bank and source model. No new gradient training.

Estimate one frequency weight per training role, shared across channels and
seeds. For source block1/2, class-index match official labels, normalize epochs
with the original scalar transform, use the role's COMMON source EA w0, and
collect same-class pairs. Average one-sided Hann-periodogram power of
(Xa-Xb)/sqrt(2) across sources/classes/channels. Pooled control uses average
power of Xa/Xb; signal control uses (Xa+Xb)/sqrt(2), so its overall scale is
irrelevant after normalization. Periodogram length equals full epoch, smoothing
is a fixed triangular +/-2Hz window using reflecting boundaries. Positive floor
is 10% of mean power within1..60Hz; numerator scale cancels after design energy
normalization. W(f) = [0.9 P(f)+0.1 mean_band(P)]^(-1/2).
Normalize each temporal operator so the summed centered-code design energy
equals the original design energy; this avoids a pure change of ridge units.

Methods: identity_cosine (exact matched old model), noise_cosine (primary
diagnostic), pooled_cosine, signal_cosine, scrambled_noise_cosine (same weights
permuted among1..60Hz bins with RNG seed914, other bins unchanged),
identity_repeat (exact previous fixed repeat-kernel comparator), noise_repeat.
For all transformed branches, transform X and D with the SAME deterministic
frequency operator, keep original H0/P/logw, recompute all G/B/XX and query
cross/design/covariance statistics. Source reference uses transformed support3
in each source's existing ownSupportEA, as in the old model. Source response
bank coefficients unchanged: they describe the same stimulus response model;
the score geometry changes. This is not GLS re-estimation of source H0 and not
a new trained model. Disclose this limitation.

All methods receive the same source-only selection budget: k0 mix0/.5/1 x
beta0/.5/1; positive k additionally lambdaNone/.01/.1/1/10. Cosine ignores beta
and duplicate entries are retained to preserve first-index ties. Only repeat
branches use beta. Integer correct counts, first argmax. A separate fixed arm
lambda.1/mix.5/beta.5 (cosine beta0) is fully reported, not selected by outer
accuracy. Choices are saved before constructing outer target tasks.

Two dataset primary k0 contrasts noise_cosine - identity_cosine (Holm2).
Mechanism: noise vs pooled/signal/scrambled on both datasets (Holm6). Report
noise_repeat-identity_repeat at allk descriptively, accuracy/F1/stimulusITR,
subject SD/CI, exact total support/time. No improvement from a known whitening
operator by itself establishes a new method. All folds mandatory. Do not change
smoothing, floor, band, epoch, checkpoints or lists based on outcomes.

Synthetic verification: FFT-statistic score versus dense transformed data,
identity exactness, frequency permutation, positive finite weights, design energy,
query-batch isolation. Then two subject1 engineering smokes (seed71, no
performance threshold), then full42fold/three seeds. Identity comparator checked
against archived selected/fixed scores. Independent local replay after download.
