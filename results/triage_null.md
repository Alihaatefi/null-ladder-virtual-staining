# Staining-triage enrichment, with its null

n = 120,924 held-out cells. High expressers = top quartile of REAL
own-marker positivity. The BF-only ranking uses the same design matrix as the
paper's label-free baseline, in two variants: cross-fitted under the same
replicate-swap protocol as the model (the fair comparison), and fitted in
sample as r2_extra2 reports it (generous to the null).

| ranking | top 10% | top 20% | top 30% | AUC |
|---|---|---|---|---|
| model | 0.310 | 0.539 | 0.702 | 0.771 |
| bf_only_crossfit | 0.275 | 0.489 | 0.658 | 0.746 |
| bf_only_insample | 0.285 | 0.499 | 0.667 | 0.750 |
| random | 0.100 | 0.200 | 0.300 | 0.500 |

## The margin that matters

At the paper's operating point (stain 20%), the model captures 53.9% against 48.9% for a brightfield/size-only
ranking and 20% for random. So of the +1.7x lift over random, the part not already
available from cell size and brightfield statistics is +0.050 in absolute capture
(+0.17 of the baseline's own margin over random).

AUC: model 0.771, BF-only 0.746, random 0.500.

The cross-fitted baseline is the protocol-matched one: the model's
predictions are out of sample under replicate swap, so the baseline is fitted
on the other replicate too. The in-sample row is kept because it is what the
paper's own R^2 reports, and it bounds how much of the margin is an artifact
of giving the null its best case.
