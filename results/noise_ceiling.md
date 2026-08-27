# Noise ceiling for the null ladder

n = 120,924 test cells (both folds). All quantities on the per-cell
normalized maps, so directly comparable with the reported Pearson.

| quantity | value |
|---|---|
| mean in-mask std of the real own-marker map | 0.3170 |
| mean background std (noise estimate) | 0.0511 |
| **rho_ceiling** | **0.969** |
| model | 0.891 |
| shape prior | 0.688 |

Per lineage:

| lineage | rho_ceiling |
|---|---|
| a | 0.990 |
| n | 0.927 |
| o | 0.985 |

## Reading

The reachable range is not [0.688, 1.000] but roughly [0.688, 0.969].
The model at 0.891 therefore closes 72% of the distance between the
shape-prior floor and the noise ceiling, rather than the 65% that a ceiling of 1.0 would imply.

Caveats, which matter for how hard this number should be pushed:

1. It assumes additive, signal-independent noise. Fluorescence noise is partly
   shot noise and grows with intensity, so in-mask noise is probably larger than
   this background estimate and the true ceiling is at or below the value above.
   The direction is conservative: the model is at least as close to the ceiling
   as reported, not further.
2. It bounds correlation with the NOISY target, which is what the paper scores.
   It says nothing about recovering the underlying biology.
3. The background region is signal-free by construction (outside the outer
   ellipse), but it is also outside the cell, so it does not capture any
   cell-dependent component of the noise.
