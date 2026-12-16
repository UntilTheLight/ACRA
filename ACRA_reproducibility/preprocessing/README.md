# Current raw EEG → ACRA training-input entry (20261118)

This entry supersedes the historical preparation prose in
`inputs/*/DATA_PROTOCOL.md`. Those files remain byte-identical evidence of older
experiments, including older selection wording; they are **not the current
selection or preprocessing instructions**. Current source selection is defined by
`training/run_nested.py` and the manuscript: five held-source groups, source-only
selection, fresh all-source training, fixed outer query sets, k=0/1/2/3.

## Install and acquire the original data

Use Python 3.12 and run from the package root:

```sh
python -m pip install -r requirements-preprocessing-linux.txt
python preprocessing/download_raw.py --dataset thielen --output-dir raw/thielen
python preprocessing/download_raw.py --dataset cv100 --output-dir raw/castillos
```

The recommended exact CVEP100 conversion path is Linux. The executed receipts
record Python3.12.0, NumPy2.5.2, SciPy1.18.1, MNE1.12.1 and pymatreader1.3.1;
`requirements-preprocessing-linux.txt` pins those preprocessing packages without
requiring PyTorch. Install `requirements.txt` separately for training. The
Windows Thielen validation used Python3.12.5 and pymatreader1.2.3 with the same
NumPy/SciPy/MNE versions; `requirements-preprocessing.txt` retains that alternate
combined installation. Exact input verification remains mandatory on either
platform.

The Thielen entry uses the original V3 public records at
https://public.data.ru.nl/dcc/DSC_2018.00122_448_v3/ (dataset DOI
https://doi.org/10.34973/9txv-z787), and requires every GDF and label-file SHA256
already recorded in the frozen processed manifest. The CVEP100 entry downloads
https://zenodo.org/records/8255618/files/4Class-CVEP.zip, requires the recorded MD5
`51aafc3d0a0a7e91244e2743043c5950`, then extracts only the named mseq100 SET/FDT
members. The converter independently checks each extracted SET/FDT SHA256. The
original resources are obtained from their owners, not redistributed here.
Existing downloads are used only after checksum verification.

For a short engineering run, append `--subjects 1` to both acquisition and
conversion commands. Partial cohorts are explicitly marked and **cannot be used
by the nested training loader**.

## Convert and verify

```sh
python preprocessing/raw_to_npz.py --dataset thielen --raw-root raw/thielen --output-dir generated/thielen
python preprocessing/raw_to_npz.py --dataset cv100 --raw-root raw/castillos/4Class-CVEP --output-dir generated/cv100
python preprocessing/verify_inputs.py --dataset thielen --input-dir generated/thielen --mode array-exact --report thielen_inputs.json
python preprocessing/verify_inputs.py --dataset cv100 --input-dir generated/cv100 --mode array-exact --report cv100_inputs.json
```

Output directories must be new. The converter writes participant NPZs and a
separate `preprocessing_receipt.json`; it copies the unchanged historical
`processed_manifest.json` and fixed `design.npy` as identity references. It never
rewrites a frozen historical SHA256 to make a new output appear historical.
Preprocessing fails unless **every** output array has the exact historical
shape, dtype and decompressed byte digest. A differing numerical environment is
not silently accepted using a tolerance. Review the mismatch and install the
pinned environment before proceeding.

For CVEP100, use **Linux** with the pinned numerical environment for the exact
historical handoff. A separate Windows subject1 check found a maximum float32
EEG difference of1.9073486328125e-6 microvolts despite matching metadata/codes;
the exact validator correctly rejected that output. The successful all12-person
raw validation was on Linux. No cross-platform tolerance exception is provided.

The fixed event-delay design is supplied as `design.npy` and bound by its SHA256;
this is a model input, not an estimated target-subject feature. No EA, source
training, trial normalization or query fitting is performed in raw conversion.
Those operations remain in the role-aware training/deployment entry points.

| Dataset | Exactly preserved raw conversion |
|---|---|
| Thielen2021 | 30 subjects; all five official GDF blocks,20 trials/block; official `trainlabels.mat` labels0–19; original trigger grouping15/16 code-cycle events per trial; channels Fpz,T7,O1,POz,Oz,Iz,O2,T8;512Hz; continuous-block1–60Hz MNE1.12.1 FIR,1691taps,Hamming/firwin,zero phase,1/15Hz transitions,reflect_limited padding; crop first2150samples; float32,raw MNE voltage units retained. |
| CastillosCVEP100 | 12 subjects; mseq100 only;60 original trials,15blocks×4; official annotation suffix labels0–3;8channels O1,O2,Oz,Pz,P3,P4,P8,P7;500Hz; crop1100samples; fourth-order Butterworth1–60Hz SOS forward/backward independently within each trial; multiply by1e6 then float32; original annotations/code labels retained. |

For CVEP100 P6, the original SET metadata incorrectly names a P13 FDT. MNE1.12.1
uses the same-basename P6 FDT fallback; the actual P6 FDT SHA256 is checked, and
warnings are recorded. Neither the original SET nor its annotations are edited.

## Explicit handoff to the training loader

```sh
python training/run_nested.py --dataset cv100 --input-dir generated/cv100 --input-verification array-exact --target 1 --output-dir new_run/cv100/t01 --device cpu
python training/run_nested.py --dataset thielen --input-dir generated/thielen --input-verification array-exact --target 1 --output-dir new_run/thielen/t01 --device cuda
```

`--input-verification historical-file` is the **default**. It retains the original
compressed-NPZ SHA256 check. The explicit `array-exact` mode permits a different
ZIP/compression container only when every key, dtype, shape and decompressed byte
matches the shipped canonical digest, and the official labels/block IDs/trial
IDs and design also match. Both modes require all30 or all12 participants. No
per-subject or per-fold best-result selection is introduced.

`array_reference.json` was generated using `build_array_reference.py` only after
**all42 original participant NPZ files passed their historical file SHA256**.
Canonical arrays use SHA256 over exact contiguous C-order bytes; dtype and shape
are separately bound. These hashes identify data, not new outcome measurements.
The manifest is not a numerical tolerance certificate.

## Executed validation and its bounds

Delivered validation receipts in `preprocessing/validation/` record:

- Thielen subject1: all five original GDF blocks →100trials, exact historical
  X/labels/block/trial-ID array identity. This is one raw participant validation,
  not a claim that all30 raw participants were regenerated.
- CVEP100: all12 original SET/FDT pairs →720trials, every output array exact.
- Both full cohorts:30/12 inputs accepted by the actual training loader;
  re-encoded uncompressed NPZ rejected by default historical-file mode but
  accepted by exact-array mode; one-ULP EEG corruption rejected in exact-array
  mode. These checks used server MNE1.12.1,numpy2.5.2,scipy1.18.1.

The local Thielen conversion used the versions recorded in its receipt. The
receipts are input/pipeline engineering checks. No full LOSO retraining, new
independent participant confirmation, or replacement of reported metrics is
claimed. The source archive and original preparation implementations are
preserved; the new wrapper is a portability addition.
