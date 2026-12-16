# Final PDF and revised-method QA

Inspected the compiled manuscript on 2026-11-15. PDF SHA256:
`89a2af298380f1378c9886f83c23194854dd2d0ecdeb2878fd560fe37f47f5e9`.
This is an internal role-separated quality check, not independent peer review.
No manuscript, figure, table value, or original evidence was modified by this
check.

## Visual inspection

- Viewed rendered pages 3, 4, 5 and 10 at readable resolution, and the two main
  result-table pages 7 and 8. The method figure, protocol figure, equations,
  tables and captions are readable, with no observed overlap or clipping.
- The complete source loss is equation (8). Both lines fit within the column;
  the equation number remains beside the equation, unlike the discarded first
  layout trial. The definition of the mean-square penalty precedes it and the
  entry-count convention follows it. The introductory sentence continues across
  pages 3 and 4 through ordinary two-column page flow.
- The two primary result tables retain centered budget columns, include all
  k=0/1/2/3 columns, and display TTCA as `protocol-adapted`. Table IV similarly
  retains readable, centered numeric columns and all four budgets.
- The existing TNSRE color hierarchy, figures and caption style are preserved.
  The 11-page file has body/conclusion/acknowledgment ending on page 10;
  references start on page 10 and continue on page 11.

## Final precision checks

The final projected `main.tex` explicitly states all three requested scientific
clarifications: source classification fitting uses L=I; query adaptation during
source training anchors to the current trainable H; and guard blocks are
Thielen block 4 and Castillos block 10. The timing paragraph says that it applies
L rather than estimating the source operator within the timed region.

The comparison definition now distinguishes the pre-weighting retained ACRA
source state from the weighted-domain ridge control. Only the separate matched
refits are said to share weighted initialization and schedule. This addresses
the identified operational ambiguity without changing accuracy or claiming a
single-component performance effect.

The final source recipe supplies initialization blocks, per-source EA,
participant sampling, fixed episode queries, full scalar loss, optimizer and
160-update final-state rule. The statistical paragraph supplies the RNG,
bootstrap-first ordering, permutation statistic/ties and plus-one convention.
Together with the existing evidence audits, these concretely address the source
recipe and nearest-control reporting concerns. They do not establish a new
independent meta-training advantage or new-population confirmation.

## Machine checks consulted

`manuscript/audit/revision_checks.json` reports 119 original archived files
unchanged, numeric tables preserved, all 40 bibliography keys used, ten equations,
no overfull/undefined/missing-character log findings, and no text outside page
bounds. `manuscript/audit/pdf_links.json` verifies 40 bibliography anchors,
nine float destinations, ten equation destinations and 59 internal links.

Author names and institutional declarations remain pending at the author's
request; public code/result deposit is still a submission-preparation item.
No additional layout or scientific-correction blocker was found in this bounded
inspection.
