# Statistical, baseline-provenance and resource audit

This is an evidence audit for the 2026-11-15 revision. It reads existing archived records and writes only into this revision directory. No predictions, fitted model, original script, manuscript value, or historical review was changed.

## Verified output

- All **48** current three-seed neural paired contrasts reproduce the saved mean differences, bootstrap limits and raw permutation p-values to numerical precision; the 48-test Holm adjustment also reproduces.
- All **18** separate regularization contrasts and all **18** fixed-intervention Wilcoxon contrasts reproduce their stored intervals, raw p-values and respective Holm corrections. The audit therefore covers **84** declared tests in total, without merging the three families.
- All **168** retained-model cost rows (42 participants × four budgets) agree with the current manuscript cost CSV. Every raw timing record has the declared number of repetitions.
- Initial local metadata yielded **1,332 record pointers** and **5,328 per-budget selections**. A subsequent targeted read-only server retrieval completed the metadata: **1,848 pointers**, **7,392 per-budget selections**, and full target/upstream-identity coverage for all **72** expected dataset/model/alignment/seed groups. These are pointers, not unique experiments; original/reused duplicates remain explicit.
- Machine-readable statistical/resource and initial local-metadata verification: `stats_resources_verification.json`. Reproduction command: `python tnsre_revision_20261115/evidence/extract_stats_resources.py`. Final server-completed metadata coverage is separately verified in `complete_baseline_provenance_verification.json`; reproduce the merge with `python tnsre_revision_20261115/evidence/merge_baseline_provenance.py`. The initial report retains its original 1,332-pointer local-only scope.

## R1-W3: precise statistical convention

The actual analysis function is `tnsre_completion_20261111/analyze_completion.py:17–25`; the neural analysis imports it. Seed-level metrics are averaged within participant before paired inference; there is no prediction ensemble. Accuracy differences are represented as integer differences out of 60 (three seeds × 20 queries). This removes floating-point ambiguity in tied permutation statistics; it does not alter the reported accuracy values.

For each contrast, `np.random.default_rng(182711)` is reset. The code first makes 20,000 paired participant bootstrap resamples and uses percentile limits 2.5 and 97.5. The two-sided permutation statistic is the absolute sum of paired count differences (equivalently, absolute mean accuracy difference). A tie is counted in the upper tail (`>=`). For 12 participants, all 4,096 sign vectors are enumerated and the exact tail fraction is used. For 30 participants, 100,000 sign vectors are sampled **after the bootstrap has consumed the same RNG stream**; the p-value is `(1 + number of sampled statistics >= observed)/100001`. The observed arrangement is therefore included by the plus-one convention. Holm stepdown uses all 48 predeclared key-baseline contrasts together.

The regularization family has a separate 18-test Holm correction. The fixed response/metric intervention family uses another 18 tests: two-sided `scipy.stats.wilcoxon`, `zero_method='wilcox'`, on participant effects after three-seed metric averaging, rounded to 10 decimals; an all-zero effect receives p=1. Its plotted intervals are descriptive Student-t intervals using sample SD (`ddof=1`), not the paired bootstrap intervals. Source: `n3_final_claim_20261106/report.py:96–123`.

These uncertainty calculations resample the saved participant-level LOSO outcomes. They do not refit overlapping source cohorts in each bootstrap draw and are not a new-population confirmation experiment. The paper can state this compactly as a scope of its uncertainty calculation, without weakening the directly observed paired effects.

## R1-W4: baseline audit trail

`neural_available_job_manifest.csv` identifies the available result path, dataset/model/alignment/target/seed, upstream path and SHA-256, wrapper/data/protocol hashes where directly recorded, reuse source pointer/hash, and checkpoint-file manifests. `neural_available_selected_settings.csv` gives the actually selected checkpoint, support-update steps, source-validation mean, and adaptation configuration for every available result×k. `neural_manifest_coverage.csv` exposes available cohort coverage and original/reused metadata separately. `neural_expected_manifest_coverage.csv` additionally enumerates expected model/alignment/seed groups, including wholly absent local groups, so that absence is not hidden by grouping only available records.

The original local-only extraction exposed missing metadata for TimesNet,
Thielen EEGNeX/CTNet/ATCNet, and seed-71 HEEGNet/full-FT EEGNet reused pointers.
These gaps were subsequently closed by executing
`remote_get_baseline_manifest.py` through the current authorized SSH host.
It read 432 explicitly named result paths and 84 declared base-result pointers,
with no traversal, model import, refitting, or parameter selection. All 516
original JSONs were retrieved. `merge_baseline_provenance.py` verified 516
source/held roles, 1,032 recorded wrapper/protocol hashes, 168 reused-original
SHA bindings, and 1,056 single-seed accuracy cells against the frozen main
participant table; all passed. No upstream source hash differed from its saved
record. The final `neural_complete_*` CSVs and
`complete_baseline_provenance_verification.json` supersede the initial
local-only coverage inventory, which remains available for provenance.

The original three-seed completion runner additionally verifies source,
checkpoint and label hashes before reuse
(`tnsre_completion_20261111/run_neural.py:35–50`). This revision records the
checkpoint-file manifests; it does not claim to have reread every large
checkpoint's bytes in the metadata retrieval. A copied upstream tree lacking
`.git` is pinned by its actual file SHA, not an invented commit hash.

Common neural checkpoint selection is five held-source groups, equal participant weighting, first maximum in fixed grid order, independently per k, followed by a fresh all-source refit. The target does not select settings. k=0 uses no target adaptation. At positive k, HEEGNet performs its official support-domain statistic refit even though `adaptation_steps=0`; that zero is a gradient-step count, not absence of adaptation.

Concrete recipes and identities are in `baseline_recipe_manifest.md`. No statement of unchanged public architecture should be extended to MCBCS (independent paper reconstruction), TTCA (protocol transfer with SOS arithmetic), or TransferLCMV (public third-party implementation).

## R2-W2: Miao TTCA identity

Use **Miao TTCA (protocol-adapted, SOS)** in tables and describe the input transfer once in the method text. Author repository: `https://github.com/Miao-yining/few-shot-c-VEP-BCI`, commit `8bbd0574efd8ac41541d76d0af4d7c734034ec13`. Upstream `fewshotWN.py` SHA-256 is `c511d1c4d3a77efbd9af5e279b5757de9d89b4fca18a6c021d55cac5f713170e`; SOS wrapper SHA-256 is `97a2d7c15fb45ed56fc6c33a2dcb4b24ccad7a40fd2baeafb38d5e071e19c03f`.

The wrapper substitutes available repeated-code observations for original separate white-noise calibration. It uses fixed `tmax=.16, alpha=.9, n_band=2, bandmethod=3, jitter=1, filterlearn=False`, an internal 0.14-s discard and internal filtering. At k=0 it pools only early source observations; at positive k it uses only target support. SOS uses the same Chebyshev design in a numerically stable evaluation form. This is neither byte-for-byte unchanged execution nor an original-paper performance replication. Evidence: `n3_miao_strict_20261105/{PROTOCOL.md,source_provenance.json,portability/PROTOCOL.md,portability/frozen_plan.json}`.

## R3-W1: actual timing protocol

The main cost table comes from the **all-42-fold** records of `n3_final_claim_20261106/run.py`, not the later three-fold `n3_spectral_copula_20261105/cost_probe.py` probe. Costs use retained selected seed 71 and its actual per-k source-selected settings.

- Hardware/runtime: NVIDIA RTX 4090; PyTorch 2.6.0+cu124; CUDA 12.4; Python 3.12.0. One PyTorch CPU thread; deterministic algorithms; synchronized GPU timings.
- Each measurement performs two warm-up calls. Preparation uses three timed calls, B1 query inference five, and B20 inference three. Each call is timed by `perf_counter` with CUDA synchronization immediately before and after. Reported cohort values are the median of participant medians.
- Timed input begins with already filtered/resampled EEG in CPU NumPy arrays. Preparation includes per-trial normalization, support EA covariance/eigendecomposition, CPU→GPU copying, temporal FFT transform, sufficient statistics, the response solve, residual metric and cached templates. k=0 retains the existing source EA/reference and has no support acquisition.
- Query timing includes CPU normalization and EA application, float32 conversion, **CPU→GPU transfer**, the temporal transform and template matching. It does not time raw I/O, filtering/resampling or source fitting. Template/design/source-state tensors are already resident on the GPU.
- GPU model/design/template arithmetic is float32. NumPy EA/covariance steps use their recorded CPU precision; do not label the whole pipeline float32.
- The listed dense MAC/MFLOP count is explicitly a subset: `T(C²+KC+C²)` MACs, two FLOPs per listed MAC. FFT, solves/eigendecomposition, normalization and reductions are excluded. It is not total pipeline FLOPs.

Evidence: `n3_final_claim_20261106/run.py:77–95,125–127,175–206`, all raw `snapshot/results/{thielen,cv100}/tNN.json`, and `timing_settings_verified.csv`.

## R3-W2: process memory versus model state

The benchmark process sampled RSS after B20; this is an **absolute RSS sample**, not a process peak or baseline-subtracted decoder memory. It includes runtime, input/cache data and other held benchmark state. Its participant medians range 1.236–1.255 GiB on Thielen2021 and 1.060–1.069 GiB on CastillosCVEP100.

B1 incremental peak CUDA allocation (peak allocated minus allocated baseline) is 1.379 MiB on Thielen2021 and 0.168 MiB on CastillosCVEP100 at all budgets. Its allocated baseline is 45.142–48.452 MiB and 34.491–34.895 MiB, respectively. Peak reserved allocator memory is 138–140 MiB and 60–62 MiB, but includes the existing allocator cache and must not be described as isolated decoder memory. Complete values and participant ranges are in `memory_summary_existing_records.csv`.

The 1,544-byte learned float32 state is still correct (386 scalars). Dense designs, cached templates, processed EEG, sufficient statistics and runtime allocations are additional. Recommend a short explicit statement of the above scopes in the paper, retaining detailed records with source code. No measured neural-model runtime-memory comparison exists in this audit, so do not claim memory superiority from unlike measurements. No retiming is required merely to correct these definitions.
