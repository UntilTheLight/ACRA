# Baseline recipe manifest for revision

All models retain separate external-EA and no-external-EA arms. All neural setting selection uses five held-source groups, participant-equal means, first-grid tie breaking, separate k selection, and a fresh all-source fit. Source observations are Thielen blocks 1–3 and 5 (80/source); CastillosCVEP100 blocks 1–9 and 11–15 (56/source). Target query blocks never fit a target model. Specific source recipes for response controls are audited separately.

The final exhaustive result pointers, code/checkpoint hashes and selected settings
are `neural_complete_job_manifest.csv`, `neural_complete_selected_settings.csv`,
and `neural_complete_manifest_coverage.csv`. The earlier `neural_available_*`
files preserve the initial local-only snapshot. The complete release contains
1,848 record pointers and 7,392 per-budget selections; these include duplicate
original/reuse pointers, not that many unique experiments. All 72 expected
dataset/model/alignment/seed groups have complete target coverage and upstream
source identities. See `complete_baseline_provenance_verification.json`.
Hash values identify inspected evidence, not identities inferred from a name.

| Family/row | Source implementation identity | Source training and selection | Positive-budget target adaptation | Interpretation |
|---|---|---|---|---|
| EEGNet full FT | Braindecode 1.8.1 public EEGNet; exact file hash per original/new result | AdamW lr .001, decay .001, batch32, clip5; checkpoints 0/40/80/120/160/400/800 updates | Full network, eval mode; lr {.0001,.001}, steps {0,5,20,50}, same source validation; frozen BN/dropout off | Common-protocol architecture transfer; seeds 71/172/273 |
| EEGNeX, CTNet, ATCNet | Braindecode 1.8.1; model source files unchanged | Same AdamW/checkpoint recipe above | Eval-mode support CE; AdamW lr .0001, decay .001; steps {0,5,20} | Common-protocol architecture transfer; seed71 |
| TimesNet | Public thuml/Time-Series-Library source; `models/TimesNet.py` SHA `fcccb0a4558eb967d760f357fa7541b38d473e3bb3ba31fd3306f1c78d5b15a3` verified against all original results; copied vendor lacks `.git`, so no commit is invented | Same AdamW/checkpoint recipe | Eval-mode support CE; lr .0001, steps {0,5,20}; every held/query prediction uses batch1 because public forward selects periods across a batch | Common-protocol architecture transfer; seed71 |
| HEEGNet | https://github.com/fightlesliefigt/HEEGNet, commit `5ad0df23f802db8402b734ff2cd4f2a4ab4c93b9`; `model.py` SHA `1e58322508078aea40cf06e1fe9225cf414280ec4bcabd8013669a42648537a6` | Official trainer/Riemannian optimizer; float64, SWD .5, batch50, two domains/batch; source checkpoints 0/10/20/30/50/75/100 epochs; official BN scheduler90 | Official support-domain moment refit, no target gradient updates; source domain moments at k0 | Common-protocol architecture transfer, not original-paper data replication; seeds71/172/273 |
| c-VEP EEGNet LN+SE | https://github.com/Hazarzi/cvep_eegnet, `ba11d69b60f76064edea4e4613c79f2ebea27ad4`; source SHA `6adddcbb7faf362ba3f9b667e00756ef7726bff97cf3c1d372009d1fa09b6fcc` | Author architecture, both LN/SE enabled; common AdamW/checkpoint recipe above | Support CE lr .0001, steps {0,5,20} | Author architecture transfer; seeds71/172/273 |
| Deep4Net | Braindecode 1.8.1; SHA `a12da9d1ced545536fc21c68b24f319a70d8ded8b50c63b144a174a965d43c77` | Common AdamW/checkpoint recipe | Support CE lr .0001, steps {0,5,20} | Public architecture transfer; seed71 |
| EEGConformer | Braindecode 1.8.1; SHA `ef69f40e1c300857188711cb74b6b0e0b840a16f976513b9b7b3751250d6a08a` | Common AdamW/checkpoint recipe | Support CE lr .0001, steps {0,5,20} | Public architecture transfer; seed71 |
| GREEN | https://github.com/Roche/neuro-green, `b9c2a90b8ec62127ab264f44a74f3c91bd4933dd`; `pl_utils.py` SHA `9cd29092a9bf5c5c8d4de4e13cb7d9a0bb45a4b2914914c90dd20cbe92b71b1a` | Public architecture: five wavelets, 8 channels, .4-s kernel, hidden[32], BiMap[8]; common AdamW/checkpoint recipe | Support CE lr .0001, steps {0,5,20} | Architecture transfer from biomarker task; seed71 |
| SPDNet | https://github.com/sebVelut/Protheus_PHD, `56f447e30ccbabc7c3e79301ba710c2c0dfb6f96`; SHA `d9ddcf1dc37f2f45c3246dd60c1101b08b7b517a71ccef86c03847a6fc70f9f7` | Author SPDNet_Module [8,6,4], trace-scaled 1% ridge covariance; author RiemannianAdam lr .001/decay .001; same checkpoints | Author optimizer lr .0001; steps {0,5,20} | Author architecture transfer; no verified full original-paper recipe; seed71 |
| MCBCS | Independent reconstruction `cvep_siamese_20261020/models.py`, SHA `4ebdb5e80f087dcc4a241b42aa58f3e0d2121a7960985bbd9611f2369e8734a6` | Per-class binary twin encoder, 63-d embedding, absolute difference/scalar BCE; 256 pairs/batch, Adam .001; checkpoints10/20/30 epochs | Target support class-mean prototypes and optional support BCE Adam .0001, steps {0,5,20} | Independent paper reconstruction and protocol transfer, not author network code; seed71 |
| Miao TTCA (protocol-adapted, SOS) | https://github.com/Miao-yining/few-shot-c-VEP-BCI, `8bbd0574efd8ac41541d76d0af4d7c734034ec13`; upstream SHA `c511d1c4d3a77efbd9af5e279b5757de9d89b4fca18a6c021d55cac5f713170e` | Fixed author settings; repeated-code source bank substitutes for separate original white-noise calibration; internal filtering/0.14-s discard | Target support only; tmax .16, alpha .9, bands2, bandmethod3, jitter1, filterlearnFalse; SOS numerical wrapper | Protocol-adapted author implementation, not original-paper performance replication |
| Public TransferLCMV | https://github.com/rahimipour-meysam-NeurIPS/cvep-calibration-free-transfer, `0b609a179c80b9584dcbda96cb3890caf3da1fc9` | Public third-party decoder; Ledoit–Wolf covariance, pseudo-count4 | Source/support-only wrapper, identity external alignment parameter after common EA, GPU float64 solve | Third-party public comparator; not original-author beamformer replication; repository submission status is not acceptance |

EEGNet head-only/source-anchored variants use the same source checkpoints as full FT. Anchored adaptation searches coefficients {.01,.1} with tensor-wise mean-square departure from source parameters; these are adaptation controls, not additional backbone families.

Wrapper source identities: original neural nested runner `n3_baseline_nested_20261030/run.py`; extension runner `n3_baseline_nested_extension_20261101/run.py`; expansion `n3_baseline_expansion_20261106/run.py`, MCBCS `run_siamese.py`, FT `run_adaptation_controls.py`; three-seed completion `tnsre_completion_20261111/run_neural.py` (SHA `3d600b8163334b75dbf48b2f7e207446572268b91c6bb9dbabe19915eb2f8860`). Per-result upstream and wrapper hashes take precedence over descriptive names.

Selection grids/source exposures differ by architecture. Common source validation and target permissions do not imply equal source compute, candidate counts, or original-paper optimization recipes. Adaptation step zero may be the valid source-selected optimum; source-only selection should not be replaced by choosing a higher target score.

## Nonmonotonic calibration: MCBCS and TTCA

MCBCS changes its matching reference at positive k: k=0 uses class templates
averaged over the permitted source participants, whereas k>0 uses target-support
class means and a source-selected optional binary-network update. These are not
guaranteed to improve one another as k grows. In the saved Thielen EA choices,
all 30 folds select 20 adaptation steps at every positive budget. The 20/30-epoch
checkpoint counts are 12/18 at k=1, 23/7 at k=2, and 24/6 at k=3; k=0 selects
20/30 epochs in 4/26 folds. Thus the k=1 drop is associated with the actual
transition to one-example target prototypes and the independently selected
positive-budget recipe. It is not evidence that Query labels selected a harmful
checkpoint, nor a demonstrated isolated causal effect of the gradient update.
See `neural_complete_selected_settings.csv` and the archived
`n3_baseline_expansion_20261106/run_siamese.py` (`templates`, `proto`, `adapt`,
and the selection/outer loop).

Protocol-adapted TTCA has one fixed author constructor rather than a checkpoint
search. At k=0 it fits permitted early source observations; positive budgets fit
only the new participant's support. The smaller one-trial reconstruction can
therefore score worse than the source-fitted model. Its internal filtering and
0.14-s discard remain active. This explains the different amount and origin of
fitting information; the saved scores do not isolate which of these operations
causes a particular accuracy difference. The unchanged k=1 result is reported,
not replaced by target-selected settings.
