# A Null Ladder for Label-Free Marker Reconstruction

Reconstructing lineage-specific fluorescence marker maps (GFAP, Olig2, NeuN) from
label-free brightfield microscopy of neural stem cells, and a protocol for deciding
what such a reconstruction is worth.

A high predicted-versus-real correlation is the standard way to report label-free
stain prediction, and on its own it is hard to read. Segmented single cells are
centred and roughly convex, so a predictor that emits a generic blob, knowing nothing
about which cell it was given, already scores well. The **null ladder** is a set of
predictors carrying no cell-specific information, scored under one metric on the same
cells and closed at the top by a noise ceiling estimated from the targets, so a
reported correlation sits on a bounded scale instead of against an implicit 1.0.

<p align="center"><img src="figures/pipeline.png" width="94%" alt="Pipeline overview"></p>
<p align="center"><sub><em>A single brightfield image is preprocessed and mapped by a U-Net to three grayscale fluorescence marker maps. Each cell is supervised only on the marker matching its culture condition, and the model is evaluated by training on one biological replicate and testing on the other.</em></sub></p>

## Motivation

Immunofluorescence staining is the standard way to read a cell's lineage identity, but it is costly and slow. It consumes antibodies and reagents, requires trained personnel and a careful protocol, and usually fixes or kills the cells so they cannot be followed over time. Fluorescence imaging also depends on specialized hardware: excitation sources, matched filter sets, and confocal or high-content systems.

Brightfield microscopy is the opposite. It exists in essentially every cell-biology lab, needs no stains, dyes, or special optics, is inexpensive, and does not harm the cells it images. This project measures how much of the fluorescence readout can be recovered from a plain brightfield image with a compact model, so that a routine, low-cost acquisition can stand in for an expensive stain.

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

Every score is reported beside the null ladder measured on the same cells, and against
a noise ceiling estimated from the targets, so that the number can be read as a
position on a bounded scale.

### What the images are

The source images are of **fixed, immunostained** cells: the fluorescence had to exist
in order to be a target, so brightfield and marker are co-registered planes of the same
fixed sample. Nothing here was trained or evaluated on live cells. That matters for two
claims below. The trained model is a function of a brightfield image and can in
principle be applied to a live one, but this repository does not demonstrate that
transfer, and fixation changes brightfield appearance. Read the time-course and triage
results as evidence about the reconstruction, and as a *motivation* for the live-cell
application rather than a measurement of it.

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

### The ladder, closed at both ends

The rungs, all scored under the same within-cell Pearson on the same 120,924 cells:

| rung | rho |
| --- | --- |
| model | 0.891 |
| shape prior (blurred Otsu mask) | 0.688 |
| population template | 0.565 |
| shuffled pairing | 0.417 |
| brightfield identity | -0.249 |
| constant | 0.000 |
| **noise ceiling** | **0.969** |

The ceiling is estimated from the targets themselves: writing the real map as signal
plus additive acquisition noise, even a perfect predictor of the signal correlates
with the *observed* map at only `sqrt(1 - s_n^2 / s_obs^2)`. So the reachable range is
about [0.688, 0.969] rather than [0.688, 1], and the model closes 72% of it.

Three things are worth stating plainly:

- **The gap holds cell by cell, not just on average.** The matched score beats its own
  shuffled partner for 98.5% of cells and the shape prior for 97.9%.
- **Uncertainty is clustered, not per-cell.** Sibling cells from one dish are
  near-duplicates, so intervals come from resampling the 18 replicate x lineage x time
  strata: rho = 0.891 [0.877, 0.903], about 26x wider than a cell-level bootstrap.
- **The ladder interprets, it does not rank models.** Run on the three learned methods,
  Delta_spec is 0.473 / 0.472 / 0.468 -- the same order as raw correlation, with a
  *narrower* spread. The shuffled score tracks the matched score at r = 0.997, so the
  subtraction removes most of what distinguishes the methods. Use the raw metric to
  rank; use the ladder to say what a difference is worth.

Details in [results/ladder_statistics.md](results/ladder_statistics.md),
[results/noise_ceiling.md](results/noise_ceiling.md) and
[results/ladder_baselines.md](results/ladder_baselines.md). The shape prior's blur
sigma is a free parameter, so its sensitivity is reported too
([results/sigma_sensitivity.md](results/sigma_sensitivity.md)): across sigma 1 to 4 px
the rung moves 0.544 to 0.748 and the model clears it throughout.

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
- **Across independent inducers, but not uniformly.** The frozen model was run (inference only, no retraining) on 86,632 cells differentiated by six independent chemical inducers (CNTF, LN, MT, NGF, NT-3, NT-4) that never appear in training. Under a bare correlation the transfer looks clean: GFAP 0.883 against 0.885 in distribution, NeuN 0.805 against 0.856. Scored against the ladder it splits by channel. **GFAP clears the shape prior on all six inducers; NeuN clears it on three and falls *below* it on CNTF (-0.101), NGF (-0.072) and MT (-0.055)** -- conditions covering 66,218 of the 173,264 cell-passes, where a Gaussian-blurred silhouette reconstructs NeuN more faithfully than the trained model does. Both channels stay cell-specific throughout (Delta_spec +0.18 to +0.48).

  The floor also moves: the same shape prior sits at 0.688 in distribution and rises to 0.772 (GFAP) and 0.723 (NeuN) on these cells. A correlation is therefore not comparable across populations without its ladder. Per-inducer table in [results/inducer_nulls.md](results/inducer_nulls.md).

  These conditions carry brightfield, GFAP and NeuN but not Olig2, so only GFAP and NeuN are scored.

<p align="center"><img src="figures/inducer_generalization.png" width="92%" alt="Generalization to independent inducers"></p>
<p align="center"><sub><em>Per-inducer GFAP and NeuN within-cell Pearson on 86,632 cells from six inducers absent from training (frozen model, inference only). Dashed lines mark the in-distribution per-channel values. See <a href="results/inducer_generalization.md">results/inducer_generalization.md</a>.</em></sub></p>

## Where the reconstruction is useful

Because brightfield is non-destructive, a reconstruction of this kind is aimed at two
uses: **tracking a known marker over time without consuming the sample**, and
**pre-screening which cells merit an actual stain**. Both are evaluated here on fixed
cells (see *What the images are*), so what follows measures the reconstruction, not a
live-cell deployment.

<p align="center"><img src="figures/utility.png" width="88%" alt="Utility: tracking and triage"></p>
<p align="center"><sub><em>(a) The predicted per-lineage marker positivity follows the real developmental trajectory. (b) Staining triage against its null: staining the top 20% by predicted signal recovers 53.9% of true high-expressers, against 48.9% for a cross-fitted brightfield-and-size ranking and 20% for random.</em></sub></p>

The 2.7x lift over random is the wrong comparison. Most of it is available without a
model: a linear predictor using only cell size and brightfield intensity statistics
reaches 48.9% at the same operating point. The margin the model itself contributes is
**+5.0 points of capture and +0.025 of AUC** -- a modest but real gain over a trivial
baseline, not a large gain over chance. Curves in
[results/triage_null.md](results/triage_null.md).

## Limitations

The reconstruction is strong on the spatial pattern and intensity of a given marker, and weak on **color** — the relative amplitude across channels. The convention-independent angular error of the marker triplet is 13.6 degrees, close to the 18.0 degrees of a constant-color predictor, and the false-color composite map is partly degenerate (a single color can come from different marker mixtures). The composite is therefore an illustration, not colorimetric evidence, and calibrated color is left as future work. All results also come from a single imaging platform and a single dataset; transfer to
other microscopes, cell types and instruments is untested.

Two limits belong to the ladder rather than to the model. It is a tool for
*interpreting* a score, not for ranking models: on the three learned methods here the
null-corrected margin reproduces the raw ranking with a narrower spread (above), so it
adds interpretation, not discrimination. And the shape prior depends on a segmentation
mask and a blur width, both of which are choices; the sweep in
[results/sigma_sensitivity.md](results/sigma_sensitivity.md) shows how much the rung
moves when the width changes.

## Repository layout

```
src/           model, dataset, preprocessing, staining loss, training, marker visualization
scripts/       training entry point, figure generators, and every analysis in the paper
               reconstruction_fidelity.py         headline fidelity; produces the per-cell tables
               null_ladder.py            reference implementation of every rung
               leakage_ladder.py .. colour_nulls_and_supervision.py   the remaining paper analyses
               triage_null.py     triage enrichment against its brightfield-only null
               noise_ceiling.py   noise ceiling from replicate structure
               shape_prior_sigma_sensitivity.py   shape-prior blur sweep
               ladder_on_baselines.py    ladder applied to the learned baselines
               ladder_statistics.py   clustered bootstrap, Fisher z, paired test
               eval_inducer_nulls.py      ladder on the unseen-inducer cells
               eval_selection_sensitivity.py  checkpoint-selection control
tests/         smoke tests for data, model, staining loss, transforms, and the training loop
checkpoints/   trained weights: the two cross-validation stainers and the loss/supervision ablations
figures/       pipeline, preprocessing, architecture, grayscale reconstruction, quality, generalization, and utility figures
results/       metrics.json (the source of record) and one markdown summary per analysis
outputs/paper_recon/percell/   the per-cell prediction tables every ladder rung,
               the clustered bootstrap and the triage curve are computed from (46 MB)
survey/        the null-baseline reporting survey: protocol, search record, per-paper verdicts
data_samples/  a few example cells (four channels each) for illustration
```

## Where each number comes from

| claim | source |
| --- | --- |
| own-marker rho = 0.891 | `results/metrics.json` -> `r1.pearson_own.overall` |
| ladder rungs 0.891 / 0.688 / 0.565 / 0.417 / -0.249 | `results/metrics.json` -> `r2.ladder_means` |
| clustered CI, Fisher-z check, 98.5% paired | [results/ladder_statistics.md](results/ladder_statistics.md) |
| noise ceiling 0.969, per-lineage 0.990 / 0.927 / 0.985 | [results/noise_ceiling.md](results/noise_ceiling.md) |
| shape-prior sigma sweep | [results/sigma_sensitivity.md](results/sigma_sensitivity.md) |
| inducer ladder, per channel and inducer | [results/inducer_nulls.md](results/inducer_nulls.md) |
| triage 53.9% vs 48.9% at the 20% point | [results/triage_null.md](results/triage_null.md) |
| ladder on learned baselines (negative result) | [results/ladder_baselines.md](results/ladder_baselines.md) |
| checkpoint-selection test | [results/selection_sensitivity.md](results/selection_sensitivity.md) |
| own- vs all-channel supervision, 3 seeds | [results/multiseed_eval.md](results/multiseed_eval.md) |
| null-baseline reporting survey | [survey/](survey/) |

`results/metrics.json` is the source of record: every headline number traces to it or
to one of the markdown files above.

Its top-level keys are the phase labels the analyses were written under, kept as they
are so the file stays byte-identical to the one the paper was written from:
`r1` fidelity, `r2` the null ladder, `r3` leakage, `r4`/`r4b`/`r4c` marker specificity,
`r5` positivity, `r6` denoising, `r7`/`r7b` ablations, `r10`/`r10b` colour.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # or use conda
pip install -r requirements.txt
```

Python 3.13. `requirements.txt` pins `pandas<3` and `scikit-learn<1.7`; both bounds are
load-bearing. Install PyTorch from the official CUDA index, not plain PyPI.

`tests/` are standalone scripts, not a pytest suite. `python tests/smoke_model.py` runs
without the dataset; the rest read real images.

### Loading the frozen checkpoints

`checkpoints/stage1_f0_best.pt` and `stage1_f1_best.pt` are the two replicate-swap
folds. Both were saved by a training script that also carried three auxiliary
classification heads, which the reconstruction task never uses and which are not part
of the model here, so `strict=True` on the raw state dict fails on their keys. Filter
to the encoder and decoder and it loads exactly:

```python
import torch
from src.model import StemCellNet
from src.config import Config

model = StemCellNet(Config()).eval()
ckpt  = torch.load("checkpoints/stage1_f0_best.pt", map_location="cpu")
state = {k: v for k, v in ckpt["model_state_dict"].items()
         if k.startswith(("encoder.", "decoder."))}
model.load_state_dict(state, strict=True)          # no missing keys

out = model(torch.randn(2, 1, 64, 64))["staining"]  # (2, 3, 64, 64), in [0, 1]
```

The checkpoint also carries `epoch` and `val_loss` (fold 0 stopped at epoch 50, fold 1
at 48). Parameter count reproduces the paper: encoder 2,353,312 plus decoder 996,451,
3,349,763 in total.

## Running

The full dataset is not redistributed here (see Data). With the images in place:

```bash
python scripts/run_stage1_medium.py          # train the virtual stainer
python scripts/make_preprocessing_figures.py # regenerate the before/after figures
python scripts/eval_inducer.py               # inducer-generalization eval (inference only)
```

The ladder analyses are inference-only and never retrain.

**One runs on a bare clone.** No images, no GPU, no model -- it reads only the shipped
per-cell table:

```bash
python scripts/ladder_statistics.py   # clustered bootstrap, Fisher z, paired test
diff outputs/ladder_stats/ladder_statistics.md results/ladder_statistics.md
```

That diff is empty: the run reproduces the frozen file the paper's interval
`rho = 0.891 [0.877, 0.903]` is quoted from. It is the cheapest way to confirm the
repository is the one behind the numbers.

**The rest need the images** (see Data), because they either build the null predictors
from the brightfield mask or run the model:

```bash
python scripts/reconstruction_fidelity.py                # headline fidelity; produces r1_f{0,1}
python scripts/null_ladder.py                   # the ladder itself; needs r1_f{0,1}
python scripts/triage_null.py            # triage enrichment and its null
python scripts/noise_ceiling.py          # noise ceiling
python scripts/shape_prior_sigma_sensitivity.py      # shape-prior sigma sweep
python scripts/eval_inducer_nulls.py         # ladder on the unseen-inducer cells
python scripts/ladder_on_baselines.py       # ladder on the learned baselines
python scripts/eval_selection_sensitivity.py # checkpoint-selection control
```

Each writes its summary under `outputs/<name>/`. The copies in `results/` are those
summaries frozen at the values the paper reports, so any rerun can be diffed against
them. `ladder_on_baselines.py` and `eval_selection_sensitivity.py` additionally need
the baseline checkpoints from the archival deposit.

`scripts/null_ladder.py` is the reference implementation of every rung; the other analyses
import their nulls from it rather than redefining them.

## Using the ladder on your own data

Four of the five rungs need only predictions and targets, and transfer to whole-slide
or volumetric settings unchanged: the **constant** predictor, the **population
template**, **input identity**, and **shuffled pairing** (score a prediction against a
*different* item's target, drawn from the same stratum and matched on size).

Two elements assume segmented objects: the **shape prior** (Gaussian blur, sigma = 2 px,
of the brightfield Otsu mask) and the size-and-stratum matching that makes the shuffle
demanding rather than trivial. In a field-of-view setting the shuffle is still easy;
the mask-derived prior needs a different construction, which we have not developed.

## Why a ladder is needed: a survey

The premise is that reporting a bare correlation is common practice, not a strawman, so
it was measured rather than asserted. Thirteen papers that reconstruct a fluorescent or
stained target from a label-free input were scored against a criterion written down
before any paper was read: does the paper report at least one predictor carrying no
input-specific information, scored under the same metric on the same data?

**None of the thirteen does.** Five compare against another *trained* method, which
establishes relative ranking but not an absolute floor; the rest report the metric
alone. With 0 of 13, the rule of three puts the rate in the wider literature at roughly
23% or below.

The protocol, the search record and the per-paper verdicts with the exact sentence each
verdict rests on are in [survey/](survey/), so a reader who disagrees with a call can
check it against the source. Thirteen papers is a sample, not a census: it bounds the
practice loosely and is offered as evidence that the gap is real, not as a measurement
of its exact size.

## Data

The images come from the neural-stem-cell differentiation dataset of Zhu et al., "Deep learning-based predictive identification of neural stem cell differentiation," *Nature Communications* 12:2614 (2021), doi:10.1038/s41467-021-22758-0. A small number of sample crops are included under `data_samples/` for illustration only; the full dataset should be obtained from the original source. Channel key: Ch1 brightfield, Ch2 GFAP, Ch3 Olig2, Ch11 NeuN. The deposit is public on
figshare, [doi:10.6084/m9.figshare.13070666](https://doi.org/10.6084/m9.figshare.13070666),
under an open licence that permits reuse with attribution (figshare records the deposit
as Apache 2.0; note this is the licence on the *data deposit*, which is not the CC BY 4.0
licence on the Zhu et al. *article*). It is linked rather than re-hosted, apart from the
24 sample crops in `data_samples/`, so that attribution stays with its authors.

### What is here, and what is archived

Everything needed to check the paper's ladder numbers is here. That means the two
Stage-1 checkpoints that constitute the model, the six ablation checkpoints behind the
loss, input and supervision comparisons, and -- the part that matters for reproduction
-- the per-cell prediction tables in `outputs/paper_recon/percell/` (46 MB), from which
every ladder rung, the clustered bootstrap and the triage curve are computed.

One class of artefact is deferred for size: the training checkpoints behind the learned
baselines, the multi-seed repeats and the cross-time transfers, about 1.4 GB. Those go
to a public archival deposit with a persistent identifier, made at publication.

**Archive:** minted at publication; this README is updated with the DOI at that point.

## License

Code is released under the MIT License (see [LICENSE](LICENSE)). The dataset remains
under its own licence terms and is not redistributed here beyond the illustrative
sample in `data_samples/`.

## Citation

If you use this code or the null ladder it implements, please cite the paper and the
software release together; metadata is in [CITATION.cff](CITATION.cff).

## Author

Ali Hatefi -- Department of Biomedical Engineering, Amirkabir University of Technology,
Tehran, Iran. ORCID [0009-0001-9982-8793](https://orcid.org/0009-0001-9982-8793).
