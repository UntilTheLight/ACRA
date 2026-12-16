# No-external-EA reproduction

## Public cohorts

```sh
python no_external_ea/verify_archived_results.py
python no_external_ea/replay_examples.py
```

This verifies the saved public scores, class labels, support/query identities,
selected settings, and recorded model-state hashes. It recomputes accuracy,
macro-F1 and stimulus-only ITR and matches the manuscript participant records
for 30 Thielen2021 and 12 CastillosCVEP100 folds. The local check uses ten
session aggregates per model and budget.

The inference replay uses the bundled processed examples from the first
held-out fold of each dataset. It verifies scores and predicted labels for both
variants, all three seeds and all four calibration budgets. The examples run
on CPU without a full EEG download.

```sh
python no_external_ea/refit.py --dataset cv100 --input-dir generated/cv100 --target 1 --output new_run/noea-cv100-t01
python no_external_ea/refit.py --dataset thielen --input-dir generated/thielen --target 1 --output new_run/noea-thielen-t01
```

Prepare inputs with [the original public EEG instructions](../preprocessing/README.md).
The refit uses the saved five inner source groups, a fresh all-source fit,
both ACRA variants and three seeds. Use targets 1–12 or 1–30 and a distinct
output directory per fold. It reports choice parity, changed predicted labels
and maximum score errors against the frozen fold. The portable wrapper was
tested on one complete target-1 refit per cohort. Both refits matched all
selected settings and labels. The maximum absolute score errors were
`5.48e-6` for Thielen2021 and `5.01e-6` for CastillosCVEP100.
See [the refit record](refit_validation.json).

## Archived server runs

`code/` contains the original ACRA/ACRA-CF runner and audit, baseline runners,
local replay scripts, source settings and summaries. The original no-EA run uses
`code/run_acra.py --dataset cv100 --target 1 --alignment none --device cpu
--output NEW_RUN` inside its historical Linux workspace. Some scripts read
absolute server paths, including archived EA reference receipts, source
observations, third-party baseline code and self-recorded input trees.
`requirements-original-server.txt` records the original core environment.
Use `refit.py` for a portable ACRA/ACRA-CF refit.

- `acra_public/` includes both variants' no-EA fitted states, prediction scores,
  fold receipts and summaries. `acra_ea_parity/` includes the two EA parity folds.
- `transfer/` and `server_reference/cvep_n3_miao_sos_20261105/` include public
  TransferLCMV and TTCA/TTstCCA archived scores, receipts and experiment code.
  Full baseline model objects and TransferLCMV source-moment caches are outside
  this release. Obtain external implementations using [UPSTREAM.md](../UPSTREAM.md).
- Local source-to-device tests use all ten original sessions. Raw recording and
  original trial-level local inputs are private. Included session summaries
  support reaggregation of the reported results.

## Original experiment record

- The TTCA rows in Tables II and III reuse the 42 complete public folds
  from the SOS portability audit. Positions, predictions, and summaries
  were bound to the receipts listed in public_miao_audit.json.
- The Public TransferLCMV rows use the original source observation banks,
  trial normalization, class templates, Ledoit–Wolf covariance, and
  pseudo-count four, with the external channel transform set to identity.
  The run used the upstream CPU float64 solve. The run and receipt hashes
  are recorded in run_public_beam_noea.py and public_beam_audit.json.
- ACRA and ACRA-CF use the same observed trials, five held-source groups,
  three seeds, fitting schedules, and selection grids as the EA runs.
  Source responses, temporal weights, residual moments, and selected
  settings were recomputed in the unaligned channel coordinates.
  public_acra_verification.json records score and selection parity for the
  EA companion checks and complete coverage of the new public arms.
- Table VI reuses all 600 trials from the ten local sessions and the three
  original frozen local plans. All 15 blocks per session are tested. At
  each budget, labeled support excludes the test block. Accuracy and F1
  are first computed from the 60 concatenated predictions per public
  source fold and seed, then averaged before the session summary.

The 50 Hz notch results elsewhere in the manuscript use the original EA
settings and the same original sessions. The additional Table VI arms use
the primary bandpass preprocessing.
