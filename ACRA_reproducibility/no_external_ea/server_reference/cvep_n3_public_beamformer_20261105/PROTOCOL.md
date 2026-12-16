# Public covariance beamformer: locked comparison v1

Written before this run's EEG scoring. Existing cohorts remain exploratory; this is not independent cohort confirmation.

## Data and roles (immutable)
Thielen2021: all 30 subjects, 30-fold LOSO, official 20 labels, 8 channels, 2150 samples/512 Hz/4.2 s/1–60 Hz.
CastillosCVEP100 (mseq100): all 12 subjects, 12-fold LOSO, official 4 labels, 8 channels, 1100 samples/500 Hz/2.2 s/1–60 Hz.
Use existing audited manifests and bytes, not upstream loaders (their default 100 Hz/1–40 Hz differs).
Allowed source training pool: Thielen blocks 1–3 AND 5; CV100 blocks 1–9 AND 11–15 (all except guard), the UNION of existing N3 source initialization and source meta-training exposure. This prevents starving the beamformer of source trials seen by N3 meta-training. A source person's query-role trials are permitted ONLY while that person is a training source, never when held/outer target.
Source EA/reference fitting pool remains Thielen blocks 1–3 / CV100 blocks 1–9, exactly existing N3 EA reference. Fit this whitening once per source and apply it to its allowed source training trials.
Target support: blocks 1…k; target query: Thielen block 5, CV100 blocks 11–15. Guard block 4/10 never used here.
k=0,1,2,3 means trials PER CLASS. Query set fixed across k. No discarded subject/fold/trial.
Per-trial demeaning and scalar normalization exactly existing loader.
Source EA fits each source training pool; target k0 EA uses source-only reference; target positive k EA uses support only.
No target query fit, covariance, EA, pseudo-label, or hyperparameter choice.
Five source-only nested roles recorded, outer target excluded throughout. No baseline candidate selection: all baseline settings fixed a priori.

## Public methods and portability boundary
Public MIT source: rahimipour-meysam-NeurIPS/cvep-calibration-free-transfer, commit in upstream_manifest.json.
This is third-party cVEP code, NOT official 2017/2022 paper code, NOT established peer-reviewed SOTA (README: submitted ESANN2027).
decoders.py bytes are unmodified. No new data is downloaded. Original loaders and results are not used.
1. public_lcmv_calibration: public LCMVBeamformer; k0 fits pooled aligned source trials, positive k fits target support only.
2. public_lcmv_pooled: public LCMVBeamformer; all k fit aligned source pool plus target support when available. This pooling policy is OUR protocol wrapper.
3. public_transfer_lcmv_tau4 (primary beamformer comparator): public SubjectStats and TransferLCMV, mean source class patterns and mean source LW covariance, fixed tau=4 at every k and fold. Support-only target EA; k0 EA source-only (differs from repository's transductive zero-label reference).
No tau tuning, channel selection, time crop, or shrinkage modification. Automatic Ledoit–Wolf shrinkage remains upstream.
All public model fit/decision_function calls unchanged. An ndarray subclass dispatches np.linalg.solve to float64 torch.linalg.solve on GPU for TransferLCMV's dense system only. This numerical backend wrapper is disclosed, not an algorithmic modification.
Upstream means/covariances including SubjectStats float32 storage preserved. No Woodbury approximation of rounded source covariance.
Dense CPU/GPU equivalence on synthetic cases, actual covariance residuals, unit-gain constraints and query batch independence required.

## Comparator lock and reporting
N3 matched cosine and repeat_kernel ONLY from n3_kernel_unified_20261104/count_confirmation/selected; all k use that same frozen branch and old seeds 71/172/273. No fixed/selected cell picking or old table mixing.
A deterministic public method has one score set, not three artificial seed replications.
Report subject mean/SD/95% t CI, Macro-F1, stimulus-only ITR (4.2/2.2 s), calibration counts and seconds. ITR excludes cue/feedback, therefore upper-bound reporting.
Paired subject differences: repeat_kernel minus primary TransferLCMV, 2 cohorts ×4 k, one Holm-8 family; Wilcoxon and paired t CI, exploratory due reused cohorts/overlapping LOSO training.
Calibration/pooled controls descriptive, no best-arm replacement. Report failed folds; no partial means labeled full-cohort.
Independent NumPy audit recomputes all saved public filters/predictions from raw data and checks official IDs, support/query records, source hashes and role exclusion.

## Run gate
Freeze SHA256 of protocol, source manifest, runner/backend/report/audit/scheduler and confirmation plan BEFORE EEG scoring. Mathematical smoke first, then 2-fold pipeline smoke, then all 42 folds. Smoke results never used to change parameters. Failed engineering checks may be fixed with explicit revision record, never tuned by accuracy.
