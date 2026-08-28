# Frozen results

Every table the paper reports, at the values it reports, so that a rerun can be
diffed against them. The clustered-bootstrap file is kept separate as
`ladder_statistics.md` because that is the one analysis that reruns on a bare
clone. `metrics.json` is the source of record.


---

## Reconstruction fidelity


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

---

## Noise ceiling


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

### Reading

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

---

## Shape-prior sensitivity to the blur width


n = 120,924 in-distribution test cells, both folds. The rung is the
Gaussian-blurred binary brightfield mask scored within that mask against the
real own-marker map, exactly as in `null_ladder.py`. No model inference.

| sigma (px) | shape-prior rho | model - prior |
|---|---|---|
| 1.0 | 0.544 | +0.347 |
| 1.5 | 0.632 | +0.259 |
| 2.0  **(reported)** | 0.688 | +0.203 |
| 2.5 | 0.721 | +0.170 |
| 3.0 | 0.738 | +0.153 |
| 4.0 | 0.748 | +0.143 |

### Reading

Across sigma from 1.0 to 4.0 px the rung moves between 0.544 and 0.748, a range of 0.204.
At the reported sigma = 2 it is 0.688, which reproduces the frozen 0.688.
The model-minus-prior gap therefore ranges from +0.143 to +0.347, and stays positive throughout,
so the in-distribution conclusion that the model clears the shape prior does
not depend on the choice of sigma.

Note that sigma = 2 is not the choice that flatters the model: the rung is
not the lowest in this range, so the
reported gap is not obtained by picking a weak blur.

---

## The ladder applied to the learned baselines


Same rungs as the main ladder, imported from `null_ladder.py`. Pooled over both
folds, weighted by cell count.

| method | own rho | shuffled | Delta_spec | shape prior | Delta_shape |
|---|---|---|---|---|---|
| ours (own-channel) | 0.8908 | 0.4175 | +0.4733 | 0.6881 | +0.2027 |
| regression | 0.8867 | 0.4143 | +0.4724 | 0.6881 | +0.1986 |
| pix2pix | 0.8757 | 0.4081 | +0.4677 | 0.6881 | +0.1876 |

### Does the ladder separate what rho ties?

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

---

## Generalization to unseen inducers


The stainer was trained only on the lineage-directed cultures (astrocyte /
oligodendrocyte / neuron media). The dataset also includes cells differentiated by
six **independent chemical inducers** that never appear in training. Running the
frozen model on them (no retraining, no tuning) tests transfer to genuinely
different differentiation drivers, not just to unseen time points.

These conditions carry brightfield, GFAP (Ch2) and NeuN (Ch11) but **not** Olig2
(Ch3), so only GFAP and NeuN are scored, per-channel, as within-cell Pearson.

### Pooled (86,632 held-out cells)

| Channel | Inducer cells | In-distribution | Delta |
| --- | --- | --- | --- |
| GFAP | 0.883 | 0.885 | -0.002 |
| NeuN | 0.805 | 0.856 | -0.051 |

GFAP transfers essentially unchanged; NeuN drops only modestly. Consistent across
the two cross-validation stainers (fold 0: 0.886 / 0.80; fold 1: 0.880 / 0.81).

### Per inducer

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

### Caveats

- Olig2 has no ground truth in these conditions and is not evaluated.
- This is the same imaging platform as the training data, so it probes biological
  (different-inducer) generalization, not cross-instrument generalization.

Produced by the inducer evaluation in the archival deposit (inference only; loads the frozen
cross-validation stainers, never trains). Full dataset required (not redistributed).

---

## The same cells, scored against the ladder


Frozen model_fold{0,1} checkpoints, inference only. Nulls defined exactly as in
`src/null_ladder.py`; stratum is (inducer, time_label) and scoring
is per channel, because these cultures have no own-marker channel and Olig2 is
not acquired for them.

Delta_spec = model - shuffled. Delta_shape = model - mask-prior.

### GFAP (pooled over both folds, n = 173,264 cell-passes)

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

### NEUN (pooled over both folds, n = 173,264 cell-passes)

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

### In-distribution reference (own-marker, metrics.json r2.ladder_means)

| rung | rho |
|---|---|
| model | 0.891 |
| mask-prior | 0.688 |
| shuffled | 0.417 |

Note: the reference is own-marker and these are per-channel, so the two
ladders are not directly comparable rung for rung. What IS comparable is the
sign and size of each gap: whether the model still clears its own nulls
out of distribution.

---

## Staining triage against its null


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

### The margin that matters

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

---

## Checkpoint-selection control


Does the ours-vs-regression margin depend on the selection criterion?
The last-epoch column is a criterion-free choice, so comparing it with the
best-val-L1 column isolates the effect of selection.

| variant | own_rho | GFAP | Olig2 | NeuN | angular | MAE_own |
|---|---|---|---|---|---|---|
| ours (composite-loss sel.) | 0.8908 | 0.8851 |  |  |  | 0.1087 |
| regression (val-L1 sel.) | 0.8867 | 0.8862 |  |  |  | 0.1092 |
| regression (last epoch) | 0.8862 | 0.8861 | 0.8766 | 0.8598 | 11.4473 | 0.1096 |

### Reading

- ours (composite selection):        own rho = 0.8908
- regression, selected on val L1:    own rho = 0.8867   (margin +0.0041)
- regression, last epoch, no sel.:   own rho = 0.8862   (margin +0.0046)
- selection moves regression by 0.0005, against a margin of 0.0041.

Selection is therefore not what produces the margin: giving regression a
criterion-free checkpoint changes its Pearson by less than half the margin.

---

## Own- versus all-channel supervision, three seeds


| model | metric | mean | std | seed42 | seed123 | seed456 |
|---|---|---|---|---|---|---|
| own | own_rho | 0.8901 | 0.0010 | 0.8908 | 0.8890 | 0.8905 |
| own | angular | 13.6078 | 0.0507 | 13.5500 | 13.6288 | 13.6446 |
| own | kappa | 0.1129 | 0.0059 | 0.1110 | 0.1082 | 0.1195 |
| own | agree | 0.5333 | 0.0090 | 0.5437 | 0.5275 | 0.5288 |
| allch | own_rho | 0.8914 | 0.0003 | 0.8917 | 0.8914 | 0.8911 |
| allch | angular | 11.3724 | 0.0388 | 11.4026 | 11.3286 | 11.3859 |
| allch | kappa | 0.3293 | 0.0080 | 0.3208 | 0.3304 | 0.3367 |
| allch | agree | 0.6506 | 0.0006 | 0.6499 | 0.6509 | 0.6509 |

---

## The ladder on another group's published result

Ounkomol et al., Nat. Methods 15:917-920 (2018), on their released data under
their preprocessing and their metric. Their network is never run.

Their Fig. 1c plots each model's image-wise Pearson r against C_max, a
theoretical ceiling. It carries no lower reference. This supplies one, computed
from their own released data (30 train / 20 test z-stacks (Supplementary Table 1)) under their own preprocessing
(per-image z-score) and their own metric (whole-image Pearson, no mask).

Their network is never run. Every rung below comes from their target images
alone, which is what makes it checkable by anyone with the download -- and is
why no reproduction of their model is claimed or needed.

| rung | mean r | median | 10th-90th pct |
|---|---|---|---|
| **shuffled pairing** (target i vs target j) | **0.036** | 0.036 | 0.002 to 0.063 |
| **population template** (leave-one-out) | **0.087** | 0.088 | 0.072 to 0.105 |
| constant | 0.000 | -- | -- |

8 acquisitions, 56 ordered pairs. 3500001432_100X_20171020_4-Scene-11-P46-F06.czi, 3500001494_100X_20171103_3-Scene-06-P46-F04.czi, 3500001538_100X_20171114_1-Scene-04-P4-E04.czi, 3500001539_100X_20171114_5-Scene-3-P18-E08.czi, 3500001541_100X_20171114_2-Scene-21-P40-F07.czi, 3500001543_10X_20171114_2-Scene-09-P39-F05.czi, 3500001549_100X_20171117_2r-Scene-06-P47-E05.czi, 3500001560_100X_20171120_1r-Scene-03-P8-E04.czi

One bias worth stating. Their own template, had they built one, would have
come from 30 training z-stacks; ours is a leave-one-out mean over 7. A
smaller pool leaves each template slightly closer to the volume it is scored
against, so the rung below is if anything an over-estimate of the floor, not
an under-estimate.

### What is deliberately absent

**Their r.** The numeric values appear nowhere in the paper or its supplement;
Fig. 1c is a box plot. Quoting a figure-read number to three decimals beside
our own would be the practice this paper argues against, so we report the floor
and leave the comparison to the reader with the figure in front of them.

**Their C_max.** Recomputing it needs the SNR estimate from their acquisition.
Our attempt from the released volumes alone returned 0.999, which is not
credible, so we cite their ceiling rather than publish a number we cannot
stand behind.

### Reading

Both rungs sit near zero: shuffled pairing 0.036, population template
0.087. On this data the ladder finds no floor to speak of, and the
result plotted in their Fig. 1c is not inflated by either confound the rungs
test for. Applied to another group's published work, the instrument returned
that their number is sound.

That is worth stating plainly, because a protocol that only ever deflates
results would be a rhetorical device rather than a measurement.

### Why their floor is low and ours is high

The contrast with our own cells is large and it is not a difference in model
quality. Our ladder floor is 0.688 for the shape prior and 0.565 for the
population template; theirs is under 0.09 for both. The reason is the setting.

We score segmented single cells: each crop is centred on one cell, so every
target has its signal in the middle of the frame and any two targets already
share that layout. Their metric runs over whole fields of view of dense
colonies, where cells fall wherever they fall, so averaging their targets
cancels rather than accumulates and two fields share no common geometry.

This is direct external evidence for the premise of this paper. The inflation
we describe is a property of the segmented-object setting rather than of
label-free reconstruction in general, and it is now measured on both sides of
that boundary: 0.688 with segmentation, 0.087 without. A field-of-view study
needs the ladder less than a single-cell study does, and neither can know which
it is without scoring it.
