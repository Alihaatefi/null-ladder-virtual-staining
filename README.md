# Label-Free Reconstruction of Lineage-Specific Fluorescence Markers from Brightfield Images of Neural Stem Cells

A deep-learning model that reconstructs lineage-specific fluorescence marker maps (GFAP, Olig2, NeuN) directly from label-free brightfield microscopy of neural stem cells.

<p align="center"><img src="figures/pipeline.png" width="94%" alt="Pipeline overview"></p>
<p align="center"><sub><em>A single brightfield image is preprocessed and mapped by a U-Net to three grayscale fluorescence marker maps. Each cell is supervised only on the marker matching its culture condition, and the model is evaluated by training on one biological replicate and testing on the other.</em></sub></p>

## Motivation

Immunofluorescence staining is the standard way to read a cell's lineage identity, but it is costly and slow. It consumes antibodies and reagents, requires trained personnel and a careful protocol, and usually fixes or kills the cells so they cannot be followed over time. Fluorescence imaging also depends on specialized hardware: excitation sources, matched filter sets, and confocal or high-content systems.

Brightfield microscopy is the opposite. It exists in essentially every cell-biology lab, needs no stains, dyes, or special optics, is inexpensive, and images living cells without harming them. This project measures how much of the fluorescence readout can be recovered from a plain brightfield image with a compact model, so that a routine, low-cost acquisition can stand in for an expensive stain.

## What the model does

A lightweight U-Net (about 3.3M parameters) maps a single brightfield image to three grayscale fluorescence marker maps (GFAP, Olig2, NeuN). Each cell is supervised only on the marker channel matching its culture condition (own-channel supervision), which is the biologically informative signal for that cell.

### Preprocessing

- Per-image z-score of the brightfield channel, which removes dish-to-dish brightness differences (a batch effect the model could otherwise exploit).
- Robust [1, 99]% to [0, 1] normalization of the marker channels.
- Otsu cell mask computed from brightfield alone.
- Reflect padding to 64x64.

<p align="center"><img src="figures/fig_raw_3x3.png" width="88%" alt="Raw brightfield inputs"></p>
<p align="center"><sub><em>Input, before preprocessing. One representative cell per lineage (rows) and time point, on a shared display scale, so the dish-to-dish brightness differences are real.</em></sub></p>

<p align="center"><img src="figures/fig_preprocessed_3x3.png" width="88%" alt="Preprocessed brightfield inputs"></p>
<p align="center"><sub><em>The same cells, after per-image z-score. The brightness differences are removed while the spatial structure is preserved, so the network cannot rely on exposure as a shortcut.</em></sub></p>

### Architecture

<p align="center"><img src="figures/architecture.png" width="92%" alt="U-Net architecture"></p>
<p align="center"><sub><em>The U-Net: an encoder (32 to 256 channels) with 2x2 max-pooling, a bottleneck, and a decoder with bilinear upsampling and skip connections. About 3.3M trainable parameters.</em></sub></p>

### Objective

`L = 0.5 * L1 + 0.5 * (1 - SSIM) + 2.0 * (1 - Pearson)`, with the background down-weighted. Optimizer: Adam, learning rate 1e-3, batch size 64.

### Evaluation

Replicate-swap cross-validation across the two biological replicates: train on one replicate, test on the other. Sibling cells from the same dish never appear in both train and test, so the reported numbers are not inflated by near-duplicate leakage.

## Results

Dataset: 120,924 single-cell crops across 3 lineages and 3 time points, from 2 biological replicates.

<p align="center"><img src="figures/predicted_markers_grayscale.png" width="94%" alt="Predicted grayscale marker maps"></p>
<p align="center"><sub><em>The reconstruction itself, on held-out cells: the brightfield input, the three predicted marker maps in grayscale, and the three real maps. The red outline marks each cell's own (supervised) channel; the predictions place each marker on the correct cell body and are visibly cleaner than the noisy real captures. Intensities are the robust-normalized maps, identical for predicted and real; colorization is only ever a fixed, display-only step and is not used to score the model.</em></sub></p>

Reconstruction fidelity:

| Metric | Value |
| --- | --- |
| Own-marker Pearson correlation (overall) | 0.891 |
| Per-channel Pearson, GFAP / Olig2 / NeuN | 0.885 / 0.873 / 0.856 |
| Cell-specificity gain over a shuffled-pairing null | +0.47 |
| Gain over the strongest shape-only baseline (blurred mask) | +0.20 |

Beyond raw correlation, the reconstruction is checked against a ladder of null baselines and characterized honestly:

- **Cell-specific, not a template.** The own-marker correlation exceeds a size- and stratum-matched shuffled-pairing null by +0.47, and a blurred-mask shape prior by +0.20. Brightfield used directly as a stain anti-correlates (-0.25). So the model reconstructs *this* cell rather than a shared shape.
- **Extent calibrated; intensity compressed (denoising).** Marker extent (the positive fraction) is recovered with regression slope 0.97, while per-pixel intensity is compressed (slope 0.68). That compression is a denoising: the predicted maps carry less background noise and less high-frequency energy than the raw captures.
- **A cautionary control.** A commonly reported localization statistic (central-signal fraction) correlates at r = 0.98, but a stratum decomposition shows it is 84% predictable from cell size alone, with no model. Summary correlations for segmented cells need explicit null baselines.

<p align="center"><img src="figures/recon_quality.png" width="94%" alt="Intensity calibration and denoising"></p>
<p align="center"><sub><em>(a) Marker extent is calibrated (fit slope 0.97) while per-pixel intensity is compressed (slope 0.68, below the identity line). (b, c) The predicted maps have lower background noise and less high-frequency energy than the real captures, the signature of that compression.</em></sub></p>

Per-lineage metric tables are in [results/reconstruction_metrics.md](results/reconstruction_metrics.md).

### Comparison with learned baselines

Same U-Net backbone, identical replicate-swap protocol and metrics:

| Method | Own-marker Pearson | GFAP / Olig2 / NeuN | MAE |
| --- | --- | --- | --- |
| Ours (own-channel) | 0.891 | 0.885 / 0.873 / 0.856 | 0.109 |
| Regression (all-channel, L1) | 0.887 | 0.886 / 0.877 / 0.861 | 0.109 |
| pix2pix (conditional GAN) | 0.876 | 0.879 / 0.867 / 0.846 | 0.115 |

Own-channel supervision matches an all-channel regression on fidelity while supervising a single channel per cell, and both beat the adversarial pix2pix on every fidelity measure (adversarial realism is not the same as null-controlled fidelity).

## Generalization

The stainer transfers well beyond the exact conditions it was trained on.

- **Across differentiation stage.** Retraining on the two earlier time points per lineage and testing on the held-out latest stage (43,373 unseen late cells) gives own-marker Pearson 0.897, against 0.909 for the model that did train on the late stage — a drop of only 0.012.
- **Across independent inducers.** The frozen model was run (inference only, no retraining) on 86,632 cells differentiated by six independent chemical inducers (CNTF, LN, MT, NGF, NT-3, NT-4) that never appear in training. GFAP reconstruction is essentially unchanged from the in-distribution value (0.883 vs 0.885), and NeuN drops only modestly (0.805 vs 0.856). These conditions carry brightfield, GFAP and NeuN but not Olig2, so only GFAP and NeuN are scored.

<p align="center"><img src="figures/inducer_generalization.png" width="92%" alt="Generalization to independent inducers"></p>
<p align="center"><sub><em>Per-inducer GFAP and NeuN within-cell Pearson on 86,632 cells from six inducers absent from training (frozen model, inference only). Dashed lines mark the in-distribution per-channel values. See <a href="results/inducer_generalization.md">results/inducer_generalization.md</a>.</em></sub></p>

## Where the reconstruction is useful

Because brightfield is non-destructive, the predicted marker signal can **track a known marker in living cells over time**, and it can **pre-screen which cells merit an actual stain**.

<p align="center"><img src="figures/utility.png" width="88%" alt="Utility: tracking and triage"></p>
<p align="center"><sub><em>(a) The predicted per-lineage marker positivity follows the real developmental trajectory over the time course. (b) Ranking held-out cells by the brightfield-only predicted signal: staining the top 20% of cells recovers 54% of the true high-expressers, 2.7x the random rate.</em></sub></p>

## Limitations

The reconstruction is strong on the spatial pattern and intensity of a given marker, and weak on **color** — the relative amplitude across channels. The convention-independent angular error of the marker triplet is 13.6 degrees, close to the 18.0 degrees of a constant-color predictor, and the false-color composite map is partly degenerate (a single color can come from different marker mixtures). The composite is therefore an illustration, not colorimetric evidence, and calibrated color is left as future work. All results also come from a single imaging platform; transfer to other microscopes and instruments is untested.

## Repository layout

```
src/           model, dataset, preprocessing, staining loss, training, marker visualization
scripts/       training entry point, preprocessing-figure generator, and the inducer-generalization eval
tests/         smoke tests for data, model, staining loss, transforms, and the training loop
checkpoints/   trained weights: the two cross-validation stainers and the loss/supervision ablations
figures/       pipeline, preprocessing, architecture, grayscale reconstruction, quality, generalization, and utility figures
results/       reconstruction metric tables and the inducer-generalization summary
data_samples/  a few example cells (four channels each) for illustration
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # or use conda
pip install -r requirements.txt
```

## Running

The full dataset is not redistributed here (see Data). With the images in place:

```bash
python scripts/run_stage1_medium.py          # train the virtual stainer
python scripts/make_preprocessing_figures.py # regenerate the before/after figures
python scripts/eval_inducer.py               # inducer-generalization eval (inference only)
```

## Data

The images come from the neural-stem-cell differentiation dataset of Zhu et al., "Deep learning-based predictive identification of neural stem cell differentiation," *Nature Communications* 12:2614 (2021), doi:10.1038/s41467-021-22758-0. A small number of sample crops are included under `data_samples/` for illustration only; the full dataset should be obtained from the original source. Channel key: Ch1 brightfield, Ch2 GFAP, Ch3 Olig2, Ch11 NeuN.

## Author

Ali Hatefi
