# The null ladder applied to the learned baselines

Same rungs as the main ladder, imported from `null_ladder.py`. Pooled over both
folds, weighted by cell count.

| method | own rho | shuffled | Delta_spec | shape prior | Delta_shape |
|---|---|---|---|---|---|
| ours (own-channel) | 0.8908 | 0.4175 | +0.4733 | 0.6881 | +0.2027 |
| regression | 0.8867 | 0.4143 | +0.4724 | 0.6881 | +0.1986 |
| pix2pix | 0.8757 | 0.4081 | +0.4677 | 0.6881 | +0.1876 |

## Does the ladder separate what rho ties?

Ranking by raw rho:        ours (own-channel) > regression > pix2pix

Ranking by Delta_spec:     ours (own-channel) > regression > pix2pix

Spread in raw rho:        0.0150
Spread in Delta_spec:     0.0056

The ranking is unchanged and the spreads are comparable. On this evidence
the ladder is an interpretive device (it tells you where a score sits
between floor and ceiling) rather than a model-selection device. That is a
narrower claim than 'the ladder changes conclusions' and the manuscript
should be worded accordingly.

Note that Delta_shape cannot separate anything raw rho does not: the shape
prior is a fixed predictor on fixed cells, so it is model-independent and
shifts every method by the same constant. Only Delta_spec is model-dependent.
