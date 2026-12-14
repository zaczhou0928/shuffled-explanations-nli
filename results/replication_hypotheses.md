# Hypotheses fixed before running replication seeds 5-9

Written 2026-12-13 20:47 EST, after analysing seeds 0-4 of conditions A, B, C, D and before any run
with seeds 5-9 was started. Seeds 0-4 are exploratory: we compared several condition pairs on many
metrics, so some of the intervals that exclude zero may be chance. The four effects below are the ones
we take forward. Seeds 5-9 of A, B and C test them on fresh runs; each is a directional prediction for
the mean within-seed difference.

| # | Prediction | Seeds 0-4 (mean difference, 95% CI, seeds in predicted direction) |
|---|---|---|
| H1 | C has a lower hypothesis-shuffle flip rate than A | -4.04 pp [-5.87, -2.21], 5/5 |
| H2 | C has lower HANS lexical-overlap AUC than A, and B has higher than C | C-A -1.07 [-1.42, -0.72], 5/5; B-C +1.01 [0.34, 1.68], 5/5 |
| H3 | B has higher overall HANS AUC than A | +0.85 [0.58, 1.12], 5/5 |
| H4 | C has higher Breaking NLI entailment/contradiction recall than A | +2.36 pp [0.63, 4.09], 5/5 |

Not predicted to differ (seeds 0-4 show no effect): SNLI test and SNLI-hard accuracy for any pair.
