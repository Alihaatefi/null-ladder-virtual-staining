# Null ladder on the independent-inducer cells

Frozen stage1_f{0,1} checkpoints, inference only. Nulls defined exactly as in
`scripts/null_ladder.py`; stratum is (inducer, time_label) and scoring
is per channel, because these cultures have no own-marker channel and Olig2 is
not acquired for them.

Delta_spec = model - shuffled. Delta_shape = model - mask-prior.

## GFAP (pooled over both folds, n = 173,264 cell-passes)

| rung | rho |
|---|---|
| model | 0.883 |
| mask-prior | 0.772 |
| shuffled | 0.495 |

Delta_shape = +0.111, Delta_spec = +0.388

Per inducer:

| inducer | n | model | mask-prior | shuffled | d_shape | d_spec |
|---|---|---|---|---|---|---|
| cntf | 22532 | 0.828 | 0.729 | 0.549 | +0.099 | +0.280 |
| ln | 41602 | 0.906 | 0.803 | 0.449 | +0.103 | +0.457 |
| mt | 22302 | 0.844 | 0.763 | 0.564 | +0.082 | +0.281 |
| ngf | 21384 | 0.858 | 0.759 | 0.579 | +0.099 | +0.280 |
| nt3 | 57008 | 0.916 | 0.773 | 0.436 | +0.143 | +0.480 |
| nt4 | 8436 | 0.853 | 0.778 | 0.590 | +0.075 | +0.264 |

## NEUN (pooled over both folds, n = 173,264 cell-passes)

| rung | rho |
|---|---|
| model | 0.805 |
| mask-prior | 0.723 |
| shuffled | 0.486 |

Delta_shape = +0.082, Delta_spec = +0.319

Per inducer:

| inducer | n | model | mask-prior | shuffled | d_shape | d_spec |
|---|---|---|---|---|---|---|
| cntf | 22532 | 0.680 | 0.781 | 0.490 | -0.101 | +0.191 |
| ln | 41602 | 0.872 | 0.696 | 0.458 | +0.176 | +0.414 |
| mt | 22302 | 0.709 | 0.764 | 0.507 | -0.055 | +0.202 |
| ngf | 21384 | 0.675 | 0.746 | 0.497 | -0.072 | +0.178 |
| nt3 | 57008 | 0.893 | 0.689 | 0.479 | +0.204 | +0.414 |
| nt4 | 8436 | 0.799 | 0.771 | 0.570 | +0.028 | +0.230 |

## In-distribution reference (own-marker, metrics.json r2.ladder_means)

| rung | rho |
|---|---|
| model | 0.891 |
| mask-prior | 0.688 |
| shuffled | 0.417 |

Note: the reference is own-marker and these are per-channel, so the two
ladders are not directly comparable rung for rung. What IS comparable is the
sign and size of each gap: whether the model still clears its own nulls
out of distribution.
