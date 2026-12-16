# No-external-EA comparisons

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
