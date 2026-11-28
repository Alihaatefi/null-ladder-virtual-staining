# A Null Ladder for Label-Free Marker Reconstruction

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24624025.svg)](https://doi.org/10.5281/zenodo.24624025)

Code and frozen results for the paper of the same name, *"with Application to Virtual
Staining of Neural Stem Cells."* A predicted-versus-real correlation is the usual way to report label-free stain
prediction, and alone it is hard to read: segmented cells are centred and convex, so a
generic blob already scores well. The **null ladder** is a set of predictors carrying no
cell-specific information, scored under one metric on the same cells and closed by a
noise ceiling. Over 120,924 cells the model reaches 0.891, a blurred silhouette 0.688.
Every score is rho = |r|, the absolute within-mask Pearson correlation of a cell, taken
cell by cell before any average, and the shuffled pairing scores each image inside its
own cell's mask.

![pipeline](docs/pipeline.png)

## Demo

```bash
pip install -r requirements.txt   # Python 3.10-3.12 (tested on 3.12; numpy < 2.1 has no 3.13 build)
python demo.py
```

Runs a frozen fold on `data/sample_cell.npz` and writes `demo_output.png`: brightfield
in, three predicted maps, the real captures below and the shape-prior null beside them,
printing each correlation next to that null.

## Reproducing

```bash
python src/null_ladder.py statistics   # no images, no GPU, no model
diff outputs/ladder_stats/ladder_statistics.md results/ladder_statistics.md
```

The diff is empty: it reproduces the file the paper's `rho = 0.891 [0.877, 0.903]` is
quoted from. With the full images, `src/null_ladder.py fidelity` writes the per-cell predictions
and `ladder` scores every rung; it is the reference implementation. `src/model.py` is
the U-Net (3,349,763 parameters), its loss and preprocessing.

## Applying the ladder elsewhere

`score_ladder.py` knows nothing about this dataset or model: give it arrays and it
returns the rungs, `score_ladder(pred, target, mask, strata=, size=, inp=)`. Run it
directly for a demonstration: a predictor seeing internal structure scores 0.948, one
knowing only the outline 0.791 — respectable alone, worth +0.119 against its own shape
prior where the first is worth +0.276. Run on another group's released data under their
metric, both rungs land near zero against 0.688 and 0.572 here (`results/RESULTS.md`):
a difference of setting, not model quality, since segmented cells share a layout whole
fields do not. Four rungs need only predictions and targets and transfer unchanged to whole-slide or
volumetric data: **constant**, **population template**, **input identity**, and
**shuffled pairing** — item *i* scored against a different item's target, same stratum
and matched on size. Two assume segmented objects: the **shape prior** and that matching.

## Contents

`src/` model and ladder · `checkpoints/` the two replicate-swap folds · `data/` the
sample cell and the per-cell tables each rung uses · `results/` `metrics.json`, the
source of record, and the frozen tables · `docs/` the survey and the pipeline figure.

[docs/survey.md](docs/survey.md) scores thirteen label-free reconstruction papers
against a criterion fixed before reading — none reports a null floor. The remaining
analyses of the paper (learned baselines, multi-seed runs, temporal transfer and the independent
experiments) and their checkpoints are available from the corresponding author on reasonable request.
Images are third-party: Zhu et al., *Nature Communications* 12:2614 (2021), on figshare
at [doi:10.6084/m9.figshare.13070666](https://doi.org/10.6084/m9.figshare.13070666);
linked, not re-hosted.

## License and citation

The code is MIT ([LICENSE](LICENSE)); the trained weights, the per-cell tables and the results are
CC BY 4.0 ([LICENSE-DATA](LICENSE-DATA)). Please cite the paper and this repository
([CITATION.cff](CITATION.cff)): A. Hatefi, M. Vafaiee, H. Azarnoush, *A Null Ladder for Label-Free
Marker Reconstruction, with Application to Virtual Staining of Neural Stem Cells* (submitted). The version the paper
uses is archived on Zenodo as v1.0.0, [doi:10.5281/zenodo.24624025](https://doi.org/10.5281/zenodo.24624025).
