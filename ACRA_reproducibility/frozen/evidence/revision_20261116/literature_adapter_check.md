# Literature and adapter clarification audit

Scope: REV-R2-W1, REV-R2-W2, and REV-R1-W2 from
`reviewer_full_20261116/REVISION_ROADMAP.md`. This is a factual clarification
audit. It does not change an upstream model, a result, or a protocol.

## 1. Miao: TTCA is not the transfer branch

Author README, archived as
`paper_readiness_20261106/sources/miao_author.txt`:

- Line 11: the study proposes a Linear-Modeling method and a Transfer-Learning
  method.
- Line 65: "the abbreviation 'TTCA' serves as the linear-modeling method,
  'TTstCCA' serves as the transfer-learning method".
- Line 66: `classification_recon.py` contains reconstruction-based methods;
  `classification_transfer.py` contains template-transfer-based methods.

The current manuscript's introductory reference to both branches is substantively
reasonable but should name the branches. The Discussion sentence "TTCA combines
response reconstruction and transfer" conflates the study with one algorithm.
Replace it with an attribution to Miao et al.'s study and identify the actual
table row as protocol-adapted **TTCA**, the reconstruction branch. Do not rename
that result TTstCCA or imply that TTstCCA was evaluated.

Existing citation key: `miao2024`.

## 2. Original zero-training reconvolution versus inductive zero calibration

Publisher full text, archived as
`n3_efficiency_20261030/literature/thielen2021_publisher.txt`, Section 2.8.4
"0-train", journal page 7, text lines 956-1018:

- Lines 960-964: "To classify an unknown single trial, an encoding model is fit
  for each possible class"; the following equation optimizes class-specific
  CCAs using that current trial and each candidate code structure matrix.
- Lines 1012-1018: subsequent trials use previously classified trials as training
  information, assume previous classifications are correct, and combine
  previous trials with the current trial.

The original method needs no labeled calibration but can fit using the current
unlabeled target trial and accumulate earlier target trials. In the present
study, `k=0` instead forbids fitting target-derived state; the fitted state is
source-derived, while queries undergo the fixed forward transform and scoring.
The distinction concerns target-data permissions, not the validity of the
original zero-training protocol.

Existing citation key: `thielen2021`.

## 3. HEEGNet is an explicit adaptation exception

Cross-checks:

- `tnsre_revision_20261115/evidence/baseline_recipe_manifest.md`, HEEGNet row.
- `n3_baseline_nested_20261030/run.py`, lines 69-82, 90-92, and 140-142.
- `tnsre_completion_20261111/run_neural.py`, lines 77 and 86-91.

Verified operations:

1. Official trainer and Riemannian optimizer; float64; SWD weight 0.5;
   batch size 50 with two domains per batch; official BN scheduler with
   90-epoch schedule.
2. Source checkpoints at **0/10/20/30/50/75/100 epochs**, not the generic
   update-count checkpoints used for the other raw-EEG models.
3. Source-domain moments are refitted for source snapshots. At `k=0` these
   source-derived moments are retained.
4. At positive `k`, the wrapper calls `refit_support` using support only;
   adaptation-step candidates are `[0]`. This is a support-domain moment refit,
   **not target-gradient fine-tuning**.
5. Query scoring is followed by an equality check on model state in the outer
   evaluation runner. No query-time fitting is authorized.

Upstream identity in the manifest:
`https://github.com/fightlesliefigt/HEEGNet`, commit
`5ad0df23f802db8402b734ff2cd4f2a4ab4c93b9`;
`model.py` SHA256
`1e58322508078aea40cf06e1fe9225cf414280ec4bcabd8013669a42648537a6`.

Interpretation remains a common-protocol architecture transfer, not a new claim
of original-paper data/protocol replication.

## Revision disposition

All three issues are resolved by precise attribution and recipe description.
They do not identify a defect in saved predictions and do not justify new
training. Preserve reported numerical values. Proposed English text is in
`literature_adapter_replacements.tex`; the parent revision process owns the
anchored manuscript patch.

## Source identity hashes

| File | SHA256 |
|---|---|
| `paper_readiness_20261106/sources/miao_author.txt` | `9dd448068b71811ebf185dd812f76bcea37377eaa8ea2837a6ad265edb8a42f7` |
| `n3_efficiency_20261030/literature/thielen2021_publisher.txt` | `5fe986d58f2e3892a616f17e4da7827d6c605488640fcd34e497d8b6f476dad0` |
| `n3_baseline_nested_20261030/run.py` | `697487100f1e2175db131edbe9242b521781d7fd8e3a1abc5c07a12ae06e45cc` |
| `tnsre_completion_20261111/run_neural.py` | `3d600b8163334b75dbf48b2f7e207446572268b91c6bb9dbabe19915eb2f8860` |
