# Statistical treatment of the ladder

n = 120,924 cells in 18 strata (replicate x lineage x time point).
Computed from the frozen per-cell table; no inference.

## 1. Averaging convention: arithmetic vs Fisher z

| rung | arithmetic mean | Fisher-z mean | median | z - arithmetic |
|---|---|---|---|---|
| model | 0.8908 | 0.9160 | 0.9125 | +0.0253 |
| shuffled | 0.4175 | 0.4626 | 0.4477 | +0.0451 |
| population-template | 0.5654 | 0.6180 | 0.6098 | +0.0526 |
| mask-prior | 0.6881 | 0.7106 | 0.7104 | +0.0225 |
| BF-identity | -0.2490 | -0.2760 | -0.3058 | -0.0270 |

| gap | arithmetic | Fisher z |
|---|---|---|
| Delta_spec | +0.4733 | +0.4535 |
| Delta_shape | +0.2027 | +0.2055 |

Largest disagreement between the two conventions on any rung: 0.0526.

Both gaps agree to within 0.02 under the two conventions, so the reported
values are not an artefact of averaging r rather than z.

## 2. Paired per-cell evidence

- matched beats its own shuffled partner in **98.5%** of cells
- matched beats the shape prior in **97.9%** of cells
- paired difference (matched - shuffled): mean +0.4733, median +0.4408, IQR [+0.2647, +0.6529]

A difference of means cannot show this: the gap holds cell by cell, not only
on average.

## 3. Clustered uncertainty

Resampling the 18 strata with replacement, rather than the cells, respects the
dependence the manuscript itself describes (sibling cells from one dish are
near-duplicates). 95% intervals:

| quantity | point | clustered 95% CI |
|---|---|---|
| own-marker rho | 0.8908 | [0.8768, 0.9027] |
| Delta_spec | +0.4733 | [+0.4574, +0.4871] |
| Delta_shape | +0.2027 | [+0.1805, +0.2293] |

These are wider than a cell-level bootstrap, which is the point: the cell-level
interval understates the uncertainty because it treats correlated cells as
independent draws. The manuscript quotes the clustered interval throughout.
