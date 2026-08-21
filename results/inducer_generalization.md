# Generalization to independent inducers (inference only)

The stainer was trained only on the lineage-directed cultures (astrocyte /
oligodendrocyte / neuron media). The dataset also includes cells differentiated by
six **independent chemical inducers** that never appear in training. Running the
frozen model on them (no retraining, no tuning) tests transfer to genuinely
different differentiation drivers, not just to unseen time points.

These conditions carry brightfield, GFAP (Ch2) and NeuN (Ch11) but **not** Olig2
(Ch3), so only GFAP and NeuN are scored, per-channel, as within-cell Pearson.

## Pooled (86,632 held-out cells)

| Channel | Inducer cells | In-distribution | Delta |
| --- | --- | --- | --- |
| GFAP | 0.883 | 0.885 | -0.002 |
| NeuN | 0.805 | 0.856 | -0.051 |

GFAP transfers essentially unchanged; NeuN drops only modestly. Consistent across
the two cross-validation stainers (fold 0: 0.886 / 0.80; fold 1: 0.880 / 0.81).

## Per inducer

| Inducer | Cells | GFAP Pearson | NeuN Pearson |
| --- | --- | --- | --- |
| NT-3 | 28,504 | 0.916 | 0.893 |
| LN   | 20,801 | 0.906 | 0.872 |
| NT-4 | 4,218  | 0.853 | 0.799 |
| MT   | 11,151 | 0.844 | 0.709 |
| CNTF | 11,266 | 0.828 | 0.680 |
| NGF  | 10,692 | 0.858 | 0.675 |

Fidelity is heterogeneous: NT-3 and LN reconstruct at or above the in-distribution
level, while CNTF, NGF and MT are weaker on NeuN, consistent with the different
marker-expression profiles these inducers drive.

## Caveats

- Olig2 has no ground truth in these conditions and is not evaluated.
- This is the same imaging platform as the training data, so it probes biological
  (different-inducer) generalization, not cross-instrument generalization.

Produced by `scripts/eval_inducer.py` (inference only; loads the frozen
cross-validation stainers, never trains). Full dataset required (not redistributed).
