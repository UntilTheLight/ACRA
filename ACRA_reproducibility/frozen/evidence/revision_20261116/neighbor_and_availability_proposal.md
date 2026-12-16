# Closest-method comparison and availability proposal

Prepared for REV-EIC-W1 and REV-EIC-W3 of the 2026-11-16 review. This document proposes reporting changes; it does not change results, launch experiments, or establish a public release.

## Evidence inspected

- `tnsre_revision_20261115/manuscript/main.tex`: Introduction, Eqs. (2)–(7), comparison-model definitions, response-update experiments, and Discussion.
- `tnsre_revision_20261115/evidence/ridge_increment_audit.md` and `ridge_increment_evidence.json`: main ACRA–ridge recipe differences and the separately matched source-fitting controls.
- `tnsre_revision_20261115/evidence/baseline_recipe_manifest.md`: original software versus protocol wrappers and reconstruction provenance.
- `paper_readiness_20261106/sources/miao_author.txt`, line 65: “In the codes, the abbreviation 'TTCA' serves as the linear-modeling method, 'TTstCCA' serves as the transfer-learning method, and 'TTfbCCA' serves as the linear-modeling based SSVEP decoding method.”
- `tnsre_revision_20261115/manuscript/REPRODUCIBILITY.md`: explicitly describes a local package, rather than a public repository or DOI, and leaves a stable public deposit as a submission item.

## W1: Recommended operational distinction

Use the following paragraph in Discussion in place of the current shorthand “TTCA combines response reconstruction and transfer.” The other literature-verification task should confirm the exact wording about TTstCCA before insertion.

> The transferred quantity in ACRA is one multichannel event response shared by all candidate codes. Reconvolution provides the event-response representation \cite{thielen2015,thielen2021}; Miao et al.'s study contains distinct response-reconstruction (TTCA) and source-template-transfer (TTstCCA) methods \cite{miao2024}. ACRA uses the source response unchanged at zero calibration, then updates its coefficients from labeled support through (\ref{eq:4}) and regenerates every candidate as $LD_cH_s$. The query supplies only the fixed forward transformation and score in (\ref{eq:7}), rather than fitting statistics. The update-space controls test what this correction adds beyond channel gains and source-channel recombination, and how that advantage changes with regularization. Weighted prior ridge shares the same anchoring mechanism; its comparison examines source-fitting recipes, while the separate weighted-refit controls isolate source objectives under matched initialization and schedules.

This paragraph makes four inspectable distinctions without claiming a new elementary ridge estimator:

| Question | ACRA operation | Evidence |
|---|---|---|
| What is corrected? | The $R\times C$ response coefficients, rather than only channel gains or an $8\times8$ channel recombination. | Eq. (4); fixed-penalty and separately regularized update-space controls. |
| What is shared across classes? | One $H_s$ generates all candidate waveforms through the known code designs $D_c$. | Template definition; Eqs. (4), (7). |
| Which target observations fit state? | None at $k=0$; labeled support only at positive $k$; query observations are scored. | Support statistics in Eq. (2); experimental observation roles and nested source selection. |
| What has the controlled evidence established? | Response correction supplies the principal observed adaptation gain; useful update freedom depends on calibration and regularization. | Response/metric interventions and update-space comparisons. |

The comparison should identify shared machinery, not imply that class-shared response reconstruction or regenerating candidate templates is unprecedented. The supported increment is the specified inductive transfer design and its characterized adaptation behavior.

### Main ridge comparison: facts to retain

Both main rows share the event-delay designs, source temporal operator, source/support EA permissions, statistical preparation recipe, scoring function, and deployment-selection grids. They do **not** share weighted initialization:

- ACRA retains its response learned before temporal weighting, learned positive diagonal precision, and learned channel weights.
- Main weighted prior ridge fits its source response in weighted geometry, with identity precision and unit channel weights. Its source estimate averages half-pool/half-query regression moments across the common 160-step source schedule; it is not a simple equally pooled-trial OLS fit.
- The four separately matched weighted-refit controls share weighted initialization, source observations, schedules, seeds, and selection. Those are the appropriate source-objective comparison.
- All eight main ACRA-minus-ridge paired 95% intervals contain zero. This does not establish equivalence, resolved superiority, or a separate learned-precision gain.

No additional training is needed for W1. The revision should not convert an operational clarification into an unsupported claim that meta-training is the primary contribution.

## W3: Accurate availability statement and remaining action

No verified public repository or DOI for **this study** was found in the inspected manuscript or reproducibility entry point. Dataset and upstream-code links are not a release of this study's wrappers, frozen settings, or participant outputs. No corresponding-author arrangement has been established for an “available on request” statement, and no author-approved future-release promise is recorded.

### Honest wording for the present working draft

> **Code and data availability:** The source recordings are publicly distributed by the original dataset providers \cite{thielen2021,castillos2023}. A versioned reproducibility package for this study preserves upstream and wrapper identities, source-role lists, selected deployment settings, participant-level metrics, and verification scripts. The package is currently local; a public release location has not yet been assigned.

This accurately reports the present state but does **not** close the reader-accessibility requirement. Keep W3 marked partially addressed / pending public deposit, rather than treating manuscript wording as publication of the artifact.

### Final statement after a real deposit exists

Use the same first sentence, then identify the actual verified repository/release URL and version, and list package contents in one sentence. Insert only a real supplied or created location. Do not manufacture a DOI, expose local server access, reuse an upstream repository as this study's release, or imply that preservation on the local machine is public access.

The unresolved submission action is to choose and actually deposit the distributable study package, preserving dataset-license boundaries and pinned upstream provenance. Author names, affiliation, correspondence, funding, and conflicts remain pending by the author's prior instruction; they need not obstruct the scientific revision or compilation.
