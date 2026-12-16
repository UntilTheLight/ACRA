# ACRA-CF and local-device diagnostics

This supplement accompanies the December 14, 2026 manuscript. It carries the
original Castillos source-selection receipts, frozen inference state for both
ACRA variants, and the archived paired 50 Hz notch results. The primary
evaluation uses the original bandpass only. The notch experiment is an
exploratory replay with the same support/query splits and frozen settings.

## Check the archived results

From the unpacked archive root, run:

```sh
python local_diagnostics/verify_local_diagnostics.py
```

This standard-library Python check recomputes the joint `(lambda, mu)`
frequencies across all 12 Castillos outer source folds for both variants and all
four budgets. It verifies source receipt and checkpoint hashes, checks the learned
arm against the manuscript settings CSV, recomputes ten-session and S8--S10 means
from session aggregates, and matches all eight original-bandpass means to the
manuscript local results CSV. No original local trial data are needed for this
check.

- `frozen_castillos_settings.json` also records the earlier audit of agreement
  with 2,880 local result receipts. The full audit script
  `audit_frozen_settings.py` is preserved for the original workspace layout.
- `notch_summary.json` gives per-session and grouped accuracy, counts and hashes
  from the frozen paired replay.
- `notch_power.json` gives measured 48--52 Hz power fractions under the two
  preprocessing conditions.
- `results/cv100/`, `checkpoints/cv100/` and `inference/cv100/` contain
  source-fold receipts and public-trained model states. ACRA-CF corresponds to
  the archived `weighted_ridge` source-arm key and `Weighted_prior_ridge`
  local result key.

## Rerun inference with the original local inputs

The direct replay uses the archived `diagnose_notch.py` and a path adapter.
Use Python 3.12, NumPy 2.5.2, SciPy 1.18.1, PyTorch 2.6.0 with CUDA 12.4 and
an RTX 4090 for parity with the original GPU replay.

```sh
python local_diagnostics/replay_50hz.py --inputs /path/to/authorized-inputs --output /path/to/new-replay
```

The input tree contains the 10 raw epoched `epochs_500Hz.npz` files at the
relative paths enumerated in `RAW_EPOCHS` in the archived script. It also
contains the original `cv100_external_cn_leaveblock_20261204`,
`cv100_external_cn_new_20261204`, and `cv100_external_cn_new_20261205`
evaluation folders, each with its `frozen_plan.json`, processed session NPZs,
and per-context original prediction receipts under
`results/<context>/<arm>/EA/seed<seed>/t<fold>.json`.

Use the archived inputs: stored digest and metadata checks bind the original
epochs, baseline processed arrays, split plans, decoder and checkpoints.
Preprocessing applies a forward/backward IIR notch (50 Hz, Q=30) before the
original forward/backward 1--60 Hz Butterworth bandpass at 500 Hz. Baseline
score and label agreement are tested before the paired results are written.
The supplied model states were fitted to the public Castillos cohort. The
self-recorded epochs and trial-level local predicted scores are kept outside
this release. The included aggregate checks do not rerun private-epoch
inference.
