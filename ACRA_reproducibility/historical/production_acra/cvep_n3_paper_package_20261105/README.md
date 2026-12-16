# Retained c-VEP decoder — local scientific review bundle

This is a saved-state inference/review package. It is not a claim of a new
solver, a complete clean training distribution, a public data release or an
independent confirmation study. Original experiments and all failed candidates
remain in their separately hashed stage archives.

## Retained recipe and complete data

Exactly `temporal/noise_cosine/selected/EA`, with seeds 71/172/273 and every
30 Thielen / 12 CVEP100 LOSO fold. No new candidate or best fold is substituted.
The reported three-seed result averages metrics within person; it is not an
ensemble of logits. The CLI therefore requires an explicit seed.

Thielen: 20 classes, 8 channels `Fpz,T7,O1,POz,Oz,Iz,O2,T8`, 2150 samples,
512 Hz, nominal 4.2 s. Archived continuous zero-phase Hamming FIR 1–60 Hz.
CVEP100 is the four-class mseq100 condition (not Burst100), 8 channels
`O1,O2,Oz,Pz,P3,P4,P8,P7`, 1100 samples, 500 Hz, 2.2 s; archived fourth-order
Butterworth SOS 1–60 Hz within trial, forward/backward.

The input must already follow that preprocessing and exact class/channel order.
This bundle intentionally does not apply a second bandpass or guess a codebook.
Known designs are exported byte-for-byte from the verified representation.

## Run without the historical workspace, PyTorch, GPU or SSH

```text
python -m pip install -r requirements.txt
python predict.py --dataset thielen --fold 1 --seed 71 --k 0 --input input.npz --output predictions.npz
```

`input.npz`: `query` of shape trials × 8 × samples. At k>0 also supply
`support` and integer `support_labels` (0-based official class order). k means
labeled trials per class, so k1 is 20 total trials on Thielen and 4 on CVEP100.
The benchmark uses first-k blocks for support and fixed query block 5 or
blocks 11–15; guard blocks 4/10 remain excluded. The CLI checks class counts,
but the caller remains responsible for distinct trial IDs and official labels.

k0 never fits target EA/covariance/BN/pseudolabels. Positive k fits only support.
Query processing is per-trial centering/scalar scaling and fixed scoring.
One fold state is legal only for its excluded participant or a genuinely new
participant; do not use a state whose source IDs contain the target.

## Actual verification

`deployment_verification.json` records a complete replay after reloading these
exported states: 504 seed/budget score groups and 10080 trial predictions.
All predicted classes match the retained archive. Batch-vs-single scores and
state immutability are checked. Raw EEG is not bundled. The export program in
the stage directory traces every source state and original score file by SHA256.

`bundle_inventory.json` identifies all delivered files. No passwords or remote
connection settings are necessary or included. Local review does not assign a
new license to third-party datasets/code or publish the files externally.

## Paper evidence and boundaries

The main table includes EA and no-EA neural recipes separately, plus ordinary
weighted regression and the public third-party TransferLCMV implementation.
Miao results use an explicitly named SOS numerical/protocol wrapper and do not
reproduce the paper's separate white-noise protocol. rCCA is omitted from the
main performance table by the user's preference; relevant prior code is still
acknowledged in the contribution audit.

`manuscript_evidence_v11.md` is a bounded exploratory draft; `贡献与证据.md`
separates established performance from unsupported new-method claims.
Both cohorts were repeatedly explored. Numerical agreement does not supply
independent population confirmation, original-paper performance reproduction,
new physiological interpretation or IEEE Transactions acceptance.
