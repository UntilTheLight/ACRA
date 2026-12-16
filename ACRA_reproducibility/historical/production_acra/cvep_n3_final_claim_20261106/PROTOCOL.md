# Final-claim consolidation: locked deployment ablations and actual runtime cost

This is a bounded closure of existing exploratory work, not a new algorithm,
new cohort, preregistration, or search for a better Our. The retained method
remains temporal/noise_cosine/selected/EA. All original stage files remain intact.

## Claim and retained experiment

The candidate paper concerns compact code-response transfer under limited
calibration, with evidence about response-update freedom and matching geometry.
Meta-training, delay precision, whitening, residual covariance and a closed-form
ridge solver are not individually claimed as inventions. Transactions remains
a target, conditional on a clear, substantive contribution relative to prior work.

Thielen2021: full 30 LOSO, 20 classes, 2150 samples, 512 Hz, nominal 4.2 s,
original 1–60 Hz filter, official labels and unchanged channels.
CastillosCVEP100/mseq100: full 12 LOSO, 4 classes, 1100 samples, 500 Hz,
2.2 s, original 1–60 Hz filter, official labels and unchanged channels.
Not Burst100. Same original Support blocks 1..k, Query block 5 / 11..15,
guard 4 / 10, all k=0/1/2/3 per class. Seeds 71/172/273. Five held-source
roles and source-only original selection are reused without change. This stage
does not refit source models, add a validation grid, or retune from target scores.

## Four-row mechanism experiment

All four use exactly the same retained H0, learned P, learned channel weights,
source temporal operator, and positive-k support-only EA. Fixed lambda=.1;
residual mix=.5 when on and 0 when off. At k0 all fitted statistics are source-only.

1. prior_diag: H=H0; keep learned diagonal channel metric.
2. prior_residual: H=H0; compute residual metric about this same H0.
3. response_diag: closed-form Support H update; diagonal channel metric.
4. response_residual: Support H update; recompute residual metric about Hs.

This is a two-factor deployment intervention, response update x residual metric.
It measures their conditional inference effects, not independently retrained
optimal ablations. Source training is held fixed. Prior rows still receive
positive-k Support EA and residual rows may receive Support statistics; they are
NOT zero-calibration baselines. Diagonal metric retains learned channel weights.
At k0 response-on/off and learned-P/unit-P results must be identical respectively.

Two secondary controls: unit_precision (replace learned P by I only at deployment,
same H0/weights) and source_ea (retain source EA for every k, update from Support).
The no-temporal-weight fixed control is reused from the verified temporal stage.
No comparison uses wrong label-to-code permutations as a purported baseline.

Every fixed branch is separately labeled. Its result may NOT replace a cell in
the source-selected main table. Exact source-selected and fixed retained scores
must reproduce the previous archives. Subspace diagnostics and matched training
controls remain in their own tables; different source states/objectives are not
combined into one pretend ablation.

## Minimal paper evidence

Main table: retained method, official EEGNet/HEEGNet/TimesNet with alignment
identity disclosed; public third-party TransferLCMV; adapted author Miao models
with numerical/protocol qualifications; ordinary weighted-prior ridge control.
All k, datasets and participants retained. No per-cell EA or model-version picking.
Nearest algorithms are discussed even when omitted from the performance table.
The main table has unequal neural/model seeds and search budgets; this stage
does not claim to fix that or call it an equal-budget comparison.

Mechanism table: four-factor rows above. Main contrasts in positive k are
response_residual-prior_residual, response_residual-response_diag, and
(response_residual-response_diag)-(prior_residual-prior_diag).
Both datasets x 3 k x 3 contrasts = 18 exploratory comparisons, one Holm family.
Secondary unit-P/source-EA comparisons descriptive. Subjects, not seeds, are units;
seed metrics average within participant first. All effects, including negative,
reported. Nonsignificance is not equivalence or lack of all possible usefulness.

Report Acc, Macro-F1, stimulus-only ITR, subject SD/t-based 95% CI, paired effects,
total calibration trials and nominal stimulus time. Actual bits/min omit ISI,
feedback, calibration and computation and are not online throughput.

## Cost and verification

Same final selected model; no historical cost relabeled as current. Per-fold
cost is measured on seed71 with k0123 (one actual deployment, not a three-seed
ensemble). Timing excludes dataset/checkpoint loading and source fitting.
Full target-calibration timing starts from processed EEG Support and includes
normalization, Support EA, temporal weighting, sufficient statistics, solve and
metric/template construction. At k0 source preparation is separately measurable.
Inference includes per-trial normalization, fixed EA, temporal FFT weighting and
direct cached-template scoring. Dataset bandpass/resampling are excluded and
disclosed. Record b1/b20 latency, peak allocated/reserved CUDA memory, process RSS,
source learned scalars/bytes, design/operator/reference/template/input bytes.
An analytic MAC count covers named dense operations only; FFT, eigensolve, solver,
normalization etc. are excluded, not presented as total MFLOPs.

Archive original path scores; cached path uses the same quadratic normalization
and must match scores/top1 within stated tolerance. At near ties fail rather than
quietly replace historical predictions. Check no-query-fit and query batch
isolation. Independent NumPy replay checks all fixed new fits/scores from saved
sufficient statistics; prior processed-EEG/EA/operator audits are reused and
explicitly not relabeled as fresh from-raw reconstruction.

New outputs live only under /data/cn/cvep_n3_final_claim_20261106, with a symlink
at /home/cn/chenneng/cvep_n3_final_claim_20261106. Memory-admitted GPU execution,
smoke then all42, no idle-GPU requirement and no performance-based stopping.
Hash dependencies and save source roles, input IDs, selected parameters, scores,
small sufficient stats and audit records. Download and SHA-check this stage.
No independent population confirmation is claimed. No extra model search.
