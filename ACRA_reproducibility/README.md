# ARCA — ACRA c-VEP paper reproducibility package

This release incorporates the latest manuscript tables, validated no-external-EA
results, and the December 14 preprocessing, training and local-device package.
The GitHub repository is named ARCA. Algorithm names in the paper are ACRA and
ACRA-CF.

## Setup and verification

Use Python 3.12 from the unpacked package root.

```sh
python -m pip install -r requirements.txt
python verify_package.py --report verification_report.json
python verify_current_tables.py
python no_external_ea/verify_archived_results.py
python no_external_ea/replay_examples.py
python local_diagnostics/verify_local_diagnostics.py
```

CPU is sufficient for these checks. The historical verification command replays
two held-out public folds, three seeds and four budgets (24 groups). The current
table check reaggregates participant and session metrics. The new no-EA check
reads the archived scores and predictions for ACRA, ACRA-CF, TransferLCMV and
TTCA and checks them against the latest public participant records and local
session summaries. Each method covers all 42 public LOSO folds.
The inference example replays both no-EA ACRA variants on one public test fold
per dataset, with three seeds and four calibration budgets (48 groups total).

## Contents by task

| Task | Entry point |
| --- | --- |
| Download and convert original public EEG | [preprocessing/README.md](preprocessing/README.md) |
| Refit ACRA with external EA | [training/run_nested.py](training/run_nested.py) |
| Refit ACRA and ACRA-CF without external EA | [no_external_ea/README.md](no_external_ea/README.md) |
| Inspect latest public and local tables | `current/tables/` and `current/data/` |
| Read or compile the accompanying manuscript | `current/main.pdf` and `current/main.tex` |
| Inspect original algorithm code | `historical/production_acra/` |
| Check local-device and 50 Hz notch results | [local_diagnostics/README.md](local_diagnostics/README.md) |
| Recreate historical baselines | [UPSTREAM.md](UPSTREAM.md) and `current/evidence/baseline_recipe_manifest.md` |

The archive includes the 42 no-EA fit-state files, fold receipts and score
arrays for both ACRA variants, plus retained TransferLCMV and TTCA prediction
evidence. Full raw EEG is obtained from the public dataset owners.
Self-recorded EEG and the original private evaluation inputs are held
separately. Original server-only scripts and third-party baselines can require
historical dependencies and inputs. See the per-experiment instructions.

To compile the manuscript, enter `current/` and run
`latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex` using a TeX
installation with the packages imported in `main.tex`. The IEEE class and
bibliography style, figure PDFs, references and table sources are included.

## Original reproduction instructions

The December 14 reviewer package incorporated the verified November 18 public benchmark pipeline and the [local-device diagnostics](local_diagnostics/README.md). The earlier manuscript under `frozen/` documents those frozen public analyses.

Current raw-data conversion and input checks are in
[`preprocessing/README.md`](preprocessing/README.md). Historical protocol files
under `inputs/` are retained for provenance; the current entry supersedes their
older preprocessing/selection wording.

## First run: reproduce predictions and reported numbers

Create Python 3.12 environment and install `requirements.txt` (CPU PyTorch is
sufficient). From this directory run:

```sh
python verify_package.py --report verification_report.json
python deployment/decoder.py --state deployment/cv100/t01.pt --input deployment/cv100/t01_inputs.npz --seed 71 --k 0 --output prediction.json
```

The frozen server timing records used PyTorch 2.6.0+cu124 on RTX 4090; this
artifact's local engineering verification uses Python 3.12.5 and PyTorch
2.11.0+cpu. Its newer CPU environment is not presented as the original timing
environment or as a cross-environment full-cohort retraining replication.

The checker verifies copied-source hashes, replays **two real outer folds × three
seeds × four budgets** against archived scores, checks query-batch isolation and
unchanged source state, and recomputes 300 metric groups from 6300 participant
records plus the update-space table. These two prediction examples are not a new
complete-cohort result. Frozen metrics do cover the full cohorts.

`deployment/decoder.py` is the formal single-A scoring implementation used by the
verified export. It accepts already filtered/resampled/epoched EEG; it performs
trial normalization, source-only EA at k=0, support-only EA at positive k, closed
form support response update and query scoring. It never estimates state from
query trials. The bundled `.pt` files are trusted research exports; load only
files whose package hashes have been verified.

## Refit source models and perform nested selection

`training/run_nested.py` is a new portability wrapper, separate from historical
scripts. The response equations, metric/statistic functions and source training
bodies are preserved exactly from the archived experiment. It implements the
fixed 160-update source objective, seeds 71/172/273, five ordered held-source
groups, participant-equal first-argmax selection, source noise operator and fresh
all-source refit, then fixed-query evaluation for k=0/1/2/3.

The loader takes protocol-processed participant NPZs. An executable entry now
converts the original public GDF/SET/FDT files and checks exact historical arrays;
see `preprocessing/README.md` for downloads, pinned dependencies and raw-to-NPZ
commands. The fixed design, official labels/IDs, original file digests and a
canonical array reference are included; full cohort EEG is not redistributed.

For freshly regenerated containers, explicitly use exact array verification:

```sh
python training/run_nested.py --dataset cv100 --input-dir generated/cv100 --input-verification array-exact --target 1 --output-dir new_run/cv100/t01 --device cpu
python training/run_nested.py --dataset thielen --input-dir generated/thielen --input-verification array-exact --target 1 --output-dir new_run/thielen/t01 --device cuda
```

The default remains `historical-file`, which requires the original compressed
file SHA256. The explicit alternative requires every array key/dtype/shape/byte,
official label/block/trial ID and design to match; it is not a relaxed tolerance.

Repeat targets 1–12 or 1–30 for the complete outer LOSO. Every target gets a new
directory. This wrapper is supplied for portability; a new fit from it must be
reported as a new run, not silently substituted into the frozen manuscript.
`verify_package.py --cv100-processed /path/to/processed` additionally replays one
full outer source fit (all 11 permitted source participants, three seeds, 160
updates each) as an engineering parity check. This optional check does not rerun
the five inner fits or produce replacement performance results.

## Baselines and provenance

`frozen/evidence/baseline_recipe_manifest.md` gives architecture-specific training,
adaptation and source roles. The exhaustive CSVs contain 1848 saved record
pointers and 7392 per-budget selections, including declared duplicate/reuse
pointers, not 1848 unique experiments. EA and no-EA remain distinct. The 72
dataset/model/alignment/seed groups have full outer target coverage.

`historical/baselines/` preserves the actual nested, extension, three-seed,
fine-tuning, Siamese, TTCA and TransferLCMV wrappers unchanged, with hashes in
`ORIGIN_MANIFEST.json`. They retain historical absolute server paths and are
**not a self-contained baseline training installation**. Upstream versions and
retrieval identities are in `UPSTREAM.md` and the frozen recipe manifest. No
model source is mislabeled as our original work, and no license is invented for
repositories without a verified redistributable license. Baseline source setup
remains a separate dependency installation step. The complete source archive
must be arranged as those wrappers expect to execute them directly.

## Historical archive scope

No credentials, SSH configuration, raw full-cohort recordings or large neural
checkpoints are included. `ORIGIN_MANIFEST.json` traces copied files and exact
function extractions; `PACKAGE_MANIFEST.json` hashes delivered files. Historical
paths in evidence describe provenance, not external access.
