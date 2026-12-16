# SOS numeric-portability confirmation, separate from raw-author execution

All datasets, acquired windows, processed EEG, source observations, outer42,
EA/none, target k0123 support/query, constructors and no-selection recipes
identical to parent protocol. Parent official code remains byte-identical.

This experiment fixes one identified numerical defect: direct-form Chebyshev
coefficients are replaced with second-order-section evaluation of the SAME
cheb1ord/cheby1 design. Do not call this an unchanged implementation. Name rows
"Miao TTCA/TTstCCA (official + SOS numeric wrapper)". It is not a new model or
novelty evidence; no learned decision rule, bands, sampling rate or latency
changes. Both estimators evaluated so direct/SOS sensitivity remains visible.

Entire source-run protocol in PARENT_PROTOCOL.md is normative, except the explicit
numerical backend change and interpreter recorded here. Source revision from
the parent remains8bbd0574efd8ac41541d76d0af4d7c734034ec13.

Before EEG evaluation, synthetic250Hz raw-author versus SOS full fits/predictions
must agree in labels and scores within1e-4. Test every native band at250/500/512Hz
and require SOS gains<10. No full EEG resampling. Then two smoke folds and all42,
no accuracy stop. Inspect actual fitted arrays for nonfinite values.

Supplementary descriptive comparisons preserve same28 family; this is a new
declared portability family, not independent population confirmation, not a
smaller family chosen after excluding adverse raw results. No winner selection
between direct andSOS by outer mean: raw instability excludes directTTstCCA,
and SOS remains explicitly labeled regardless of whether it improves accuracy.

The parent scoring audit and compact serialization apply unchanged; only the
import/class names and entrypoint location change. Full fit objects preserved;
compact models independently reproduce every query prediction before backup.

Conclusion allowed: same mathematical author model evaluated through a disclosed
numerically stable filter wrapper under our cross-dataset protocol. Never:
originalWN paper reproduced; novel algorithm; official source unchanged execution.
