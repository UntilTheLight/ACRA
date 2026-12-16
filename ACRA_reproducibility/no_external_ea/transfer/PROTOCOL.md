# TransferLCMV without external Euclidean alignment

Evaluate the frozen third-party TransferLCMV estimator with identity spatial
alignment for all source, support, and query inputs. Retain per-trial temporal
centering and scalar normalization, the original preprocessed inputs, the
published constructor (`tau=4`), Ledoit–Wolf shrinkage, and the original
float32 source-covariance convention.

Each public LOSO fold omits its target participant from the source moments.
Training-source observations use Thielen blocks 1–3 and 5 or Castillos blocks
1–9 and 11–15. Calibration and test IDs are checked against the existing
externally aligned TransferLCMV records for every budget. Use the same 20 test
trials in each fold. No hyperparameter is selected for this fixed estimator.

Use the archived public `SubjectStats` and `TransferLCMV` without editing them.
The native NumPy float64 dense solve is used for the extension. First reproduce
the archived externally aligned scores on target 1 of each cohort. For every
new fold, verify the unit-gain and normal-equation conditions, query-batch
independence, and support/query separation before saving final predictions.
Retain the Castillos source means and covariance if requested for transfer to
the same ten local sessions. Store all new artifacts separately.
