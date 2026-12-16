# Update-space table audit

Generated from existing full-cohort participant records; no fitting, selection or new experiment.
The table has all 12 combinations of dataset, penalty regime and k=1/2/3.
Accuracy columns show participant means; paired delta intervals are not intervals around either mean.

Fixed penalty uses support EA, fixed response penalty 0.1, and the saved matched update-space diagnostic.
Its intervals are descriptive paired-participant t intervals. No p-value was introduced for these rows.
Source-selected penalty selects regularization separately by update family and calibration budget from held-source predictions.
Its intervals are 20,000 paired bootstrap intervals; p-values are sign-permutation tests adjusted across the complete declared Holm-18 family.
All 18 stored comparisons, confidence endpoints, raw p-values and adjusted p-values replayed exactly.
The two interval methods must be named explicitly in nearby body text. Do not compare interval widths as though the methods were identical.

Suggested body sentence:
“Table~\ref{tab:update_space} contrasts fixed-penalty diagnostics with family-specific source selection. Fixed-penalty intervals are descriptive paired-participant t intervals; source-selected intervals use the paired bootstrap and Holm-18 sign-permutation analysis. The table uses existing three-seed participant averages and is separate from the primary selected decoder.”

No source-selected channel/full contrast survives Holm-18. Full response correction therefore cannot be described as uniformly superior to channel mapping after separate regularization.
The fixed diagnostic demonstrates a larger Thielen difference; Castillos favors channel recombination at k=1 under both regimes.
Source paths and SHA-256 hashes are in update_space_audit.json. The script is reproducible and does not import training modules.
