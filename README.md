# Label-Free Reconstruction of Lineage-Specific Fluorescence Markers from Brightfield Images of Neural Stem Cells

A deep-learning model that predicts lineage-specific fluorescence markers (GFAP, Olig2, NeuN) directly from label-free brightfield microscopy of neural stem cells.

<p align="center"><img src="figures/pipeline.png" width="92%" alt="Pipeline overview"></p>
<p align="center"><sub><em>A single brightfield image is preprocessed, mapped by a U-Net to three fluorescence marker maps, and merged into a false-color composite for display. Each cell is supervised only on the marker matching its culture condition, and the model is evaluated by training on one biological replicate and testing on the other.</em></sub></p>

## Motivation

Immunofluorescence staining is the standard way to read a cell's lineage identity, but it is costly and slow. It consumes antibodies and reagents, requires trained personnel and a careful protocol, and usually fixes or kills the cells so they cannot be followed over time. Fluorescence imaging also depends on specialized hardware: excitation sources, matched filter sets, and confocal or high-content systems.

Brightfield microscopy is the opposite. It exists in essentially every cell-biology lab, needs no stains, dyes, or special optics, is inexpensive, and images living cells without harming them. This project measures how much of the fluorescence readout can be recovered from a plain brightfield image with a compact model, so that a routine, low-cost acquisition can stand in for an expensive stain.

## What the model does

A lightweight U-Net (about 3.3M parameters) maps a single brightfield image to three fluorescence marker maps (GFAP, Olig2, NeuN). Each cell is supervised only on the marker channel matching its culture condition (own-channel supervision), which is the biologically informative signal for that cell.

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

<p align="center"><img src="figures/stage1_panels_final.png" width="46%" alt="Virtual staining results"></p>
<p align="center"><sub><em>Brightfield input, predicted marker composite, and the real (ground-truth) composite. The predictions recover cell position, extent, and the balance between markers, and are cleaner than the raw captures.</em></sub></p>

Reconstruction fidelity:

| Metric | Value |
| --- | --- |
| Own-marker Pearson correlation (overall) | 0.89 |
| Per-channel Pearson, GFAP / Olig2 / NeuN | 0.885 / 0.873 / 0.856 |
| Cell-specificity gain over a shuffled-pairing null | +0.47 |

Two diagnostics beyond raw correlation:

- Marker specificity. Taking the dominant predicted marker against the dominant real one, agreement is 0.44 (Cohen's kappa 0.13 against a 0.41 majority baseline): the reconstruction carries real, if modest, marker-identity information rather than a shared template.
- Color fidelity. The convention-independent angular error of the marker triplet is 13.6 degrees, against 18.0 degrees for a constant-color predictor and 22.1 degrees for a shuffled null. The composite is spatially accurate but only weakly colorimetric, because the false-color map is partly degenerate.

<p align="center"><img src="figures/staining_montage.png" width="80%" alt="Virtual staining montage"></p>
<p align="center"><sub><em>Additional virtual-staining examples across lineages and time points.</em></sub></p>

Per-lineage metric tables are in [results/reconstruction_metrics.md](results/reconstruction_metrics.md).

## Repository layout

```
src/           model, dataset, preprocessing, staining loss, training, marker visualization
scripts/       training entry point and the preprocessing-figure generator
tests/         smoke tests for data, model, staining loss, transforms, and the training loop
checkpoints/   trained weights: the two cross-validation stainers and the loss/supervision ablations
figures/       pipeline, preprocessing, architecture, and virtual-staining figures
results/       reconstruction metric tables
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
```

## Data

The images come from the neural-stem-cell differentiation dataset of Zhu et al., "Deep learning-based predictive identification of neural stem cell differentiation," *Nature Communications* 12:2614 (2021), doi:10.1038/s41467-021-22758-0. A small number of sample crops are included under `data_samples/` for illustration only; the full dataset should be obtained from the original source. Channel key: Ch1 brightfield, Ch2 GFAP, Ch3 Olig2, Ch11 NeuN.

## Author

Ali Hatefi
