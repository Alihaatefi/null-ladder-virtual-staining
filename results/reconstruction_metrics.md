# Reconstruction metrics by lineage

Replicate-swap cross-validation (train on one biological replicate, test on the
other), pooled over both folds. n = 120,924 single cells.

| Metric | Astrocyte | Neuron | Oligodendrocyte | Overall |
| --- | --- | --- | --- | --- |
| Cells (n) | 55,466 | 37,771 | 27,687 | 120,924 |
| Own-marker Pearson (higher better) | 0.909 | 0.878 | 0.873 | 0.891 |
| Cell-specificity gain, Delta_spec (higher better) | 0.487 | 0.441 | 0.492 | 0.473 |
| Shape-controlled gain over blurred mask (higher better) | 0.175 | 0.273 | 0.161 | 0.203 |
| Positivity r (higher better) | 0.739 | 0.835 | 0.784 | 0.800 |
| Central-fraction r (higher better) | 0.974 | 0.979 | 0.979 | 0.977 |
| Marker agreement (higher better) | 0.414 | 0.650 | 0.217 | 0.443 |
| Color angular error, degrees (lower better) | 10.8 | 14.7 | 17.5 | 13.6 |

Notes:

- Cell-specificity gain (Delta_spec) is the own-marker Pearson minus a
  shuffled-pairing null that scores each prediction against a different cell of
  the same lineage and time. A positive value means the reconstruction is
  specific to the individual cell, not a shared template.
- Shape-controlled gain is measured against a blurred cell-mask predictor, so it
  isolates the signal the model adds beyond cell outline alone.
- Marker agreement compares the dominant predicted marker with the dominant real
  one. The correct reference is the 0.41 majority-class baseline, not 1/3; the
  overall Cohen's kappa is 0.13. Oligodendrocytes are weakest here, consistent
  with their being the least represented lineage.
- Central-fraction r is dominated by cell size; within-stratum, its honest gain
  over a size-and-lineage-matched null is +0.11.
- Color angular error beats a constant-color predictor (18.0 degrees) and a
  shuffled null (22.1 degrees), but the false-color map is partly degenerate, so
  the composite is a spatial illustration rather than a colorimetric claim.
