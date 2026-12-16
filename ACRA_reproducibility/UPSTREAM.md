# Upstream identities and setup

The frozen per-result hashes take precedence over current GitHub default branches.
No internet retrieval or upstream editing was performed in this artifact build.

| Comparator | Identity used in archived experiments | Setup boundary |
|---|---|---|
| EEGNet, EEGNeX, CTNet, ATCNet, Deep4Net, EEGConformer | Braindecode 1.8.1, exact model file hashes in frozen/evidence/neural_complete_job_manifest.csv | Install matching package; use preserved common-protocol wrappers |
| HEEGNet | https://github.com/fightlesliefigt/HEEGNet commit 5ad0df23f802db8402b734ff2cd4f2a4ab4c93b9; model.py SHA256 1e58322508078aea40cf06e1fe9225cf414280ec4bcabd8013669a42648537a6 | Original trainer, Lorentz layers, geoopt and DSMDBN; support moment refit, not generic gradient adaptation |
| c-VEP EEGNet LN+SE | https://github.com/Hazarzi/cvep_eegnet commit ba11d69b60f76064edea4e4613c79f2ebea27ad4 | Both LN and SE flags enabled |
| TimesNet | https://github.com/thuml/Time-Series-Library; archived models/TimesNet.py SHA256 fcccb0a4558eb967d760f357fa7541b38d473e3bb3ba31fd3306f1c78d5b15a3; commit unavailable | A different local vendor copy has another hash and is intentionally not substituted. Use exact archived source. Query inference batch 1 |
| GREEN | https://github.com/Roche/neuro-green commit b9c2a90b8ec62127ab264f44a74f3c91bd4933dd | Architecture transfer from different task |
| SPDNet | https://github.com/sebVelut/Protheus_PHD commit 56f447e30ccbabc7c3e79301ba710c2c0dfb6f96 | Author RiemannianAdam and trace-ridged covariance |
| MCBCS | Independent reconstruction, historical/baselines/siamese.py and recorded model SHA256 4ebdb5e80f087dcc4a241b42aa58f3e0d2121a7960985bbd9611f2369e8734a6 | Not author-released network code or original-paper replication |
| Miao TTCA | https://github.com/Miao-yining/few-shot-c-VEP-BCI commit 8bbd0574efd8ac41541d76d0af4d7c734034ec13 | Protocol-adapted repeated-code source calibration and SOS wrapper; not TTstCCA |
| TransferLCMV | https://github.com/rahimipour-meysam-NeurIPS/cvep-calibration-free-transfer commit 0b609a179c80b9584dcbda96cb3890caf3da1fc9 | Third-party public implementation; submission naming is not acceptance |

All upstream copyright and license terms continue to apply. This package does
not relicense third-party software. Original wrapper identities and settings are
included; unresolved historical-path dependency setup is explicitly documented.
