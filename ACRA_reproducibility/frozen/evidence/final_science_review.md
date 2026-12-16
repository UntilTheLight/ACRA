# Read-only scientific review of proposed revision

Reviewed 2026-11-15 by a role-separated assistant. This is an internal consistency
review, not independent peer review, a new experiment, or a literature-priority
verification. Neither the emitted patch nor the manuscript was edited by this
reviewer.

## Checks against actual code

- `n3_lag_loso_20261029/snapshot/screen.py:22–43,63–65`: initialization,
  raw channel/delay logits, two CE terms with coefficients one, tensor-wise
  mean-square regularizers, AdamW settings, clipping, 160 updates, and the
  fixed-seed participant/1-or-3 schedule agree with replacement B0041.
- `n3_lag_ablation_20261029/snapshot/model.py:24–58`: channel logits map through
  softmax, raw delay logits map through `2*tanh` before the centered exponential,
  target response updates use the prior-centered solve, and scoring recomputes
  residual covariance around the response being scored. Regularization is on
  the raw logits, not the transformed delay vector.
- `server_n3_ablation_20261019/run.py:38–73` and
  `n3_third_dataset_20261029/snapshot/dataset.py:16–19,42–69`: early initialization
  blocks, support/query-role observations and per-person EA agree with the
  source recipe. Castillos block 4 is part of the early 1–9 initialization;
  Castillos guard block is 10, whereas Thielen guard block is 4.
- `n3_weighted_source_training_20261105/run.py:17–58` and `model.py:4–28`:
  the ridge control fits in weighted geometry from half-pool/half-query moments
  averaged over the participant/task schedule. Main ACRA retains the archived
  pre-weighting source state. Only the separate four refitted branches share
  their weighted initialization. B0056 correctly distinguishes these comparisons.
- `n3_temporal_noise_20261105/snapshot/run.py:33–65,86–118`: source spectral
  pairing and recomputed source residual moments use their stated observations;
  the query scoring stage follows held-source setting selection. No new
  exclusion violation was identified in these inspected operations.
- `tnsre_completion_20261111/analyze_completion.py:17–25` matches the proposed
  bootstrap-first RNG stream, integer-count sign statistic, exact 12-person
  signs, 100,000 sampled 30-person signs, ties and plus-one convention.
- `n3_final_claim_20261106/run.py:77–95` matches two warm-ups, synchronized
  timing, repeat counts, absolute RSS and incremental CUDA allocation semantics.

## Three small precision improvements sent to the writer

1. Source loss invokes the score definition written using L. State explicitly
   that the retained source fit uses L=I; its spectral operator is introduced
   afterward. During its query CE, Eq. (4)'s anchor is the current trainable H,
   rather than the fixed initializer or final deployed H0.
2. Replace shorthand “guard blocks 4/10” with “Thielen block 4 and Castillos
   block 10” to avoid implying that Castillos block 4 is excluded.
3. In timing, say “application of L,” not simply “includes L”: the source
   spectrum/operator is already fitted, while the timed code applies its FFT
   transform to processed inputs.

These are notation/reporting clarifications, not reasons to retrain or change
accuracy values.

## Contribution and evidence scope

The revised contributions describe a compact response-transfer formulation and
the calibrated update-space analysis. They do not claim that ridge, EA,
reconvolution, a differentiable solve, or episodic training itself is new.
The existing four complete matched source-fitting branches already address the
source-objective alternative. Since a separate advantage of learned delay
precision or meta-training is not claimed, a further whole-cohort training run
is not needed to fix the identified reporting errors.

The comparison paragraph and retained paired ridge intervals prevent the main
recipe contrast from being misread as a single-module effect or a demonstrated
significant advantage over ridge. Failure to reject is not treated as
equivalence. Zero-calibration results are retained without claiming superiority
over the Castillos HEEGNet no-external-EA result.

The Major concerns about the previously opaque source recipe and the ridge
operation are addressed by the proposed exact recipe, loss and contrast
definition, with the new source reconstruction/statistical audits as supporting
evidence. This judgment is limited to those corrections. Public release
availability and real author declarations remain submission preparation items;
new-population confirmation cannot be inferred from audits of development
cohorts.
