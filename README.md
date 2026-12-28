# A Null Ladder for Label-Free Marker Reconstruction

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24624024.svg)](https://doi.org/10.5281/zenodo.24624024)

Code and frozen results for the paper of the same name, *"with Application to Virtual
Staining of Neural Stem Cells."* A predicted-versus-real correlation is the usual way to report label-free stain
prediction, and alone it is hard to read: segmented cells are centered and convex, so a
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

## Reproducing the paper

```bash
python reproduce_paper.py              # every number of the paper; no images, no GPU
```

It recomputes each value of the text, the tables and the S1 Appendix from the per-cell tables in
`data/` and prints it beside the printed one ([results/reproduction.md](results/reproduction.md)
is its output). `python src/null_ladder.py statistics` rebuilds `results/ladder_statistics.md`.

To rebuild the tables from the images, download the dataset (below), unpack its folders into
`data/`, and run

```bash
python -m analyses.prepare             # cell table, masks and padded planes
python src/null_ladder.py fidelity     # the paper's two networks on their held-out cells
python src/null_ladder.py ladder       # every rung of the ladder
python -m analyses.cells               # regions, blur widths, IoU, noise ceiling, spectra
python -m analyses.independent         # the six independent experiments
python -m analyses.learned             # baselines, seeds, ablations, temporal transfer
```

These commands rewrite the tables in `data/`. The last one needs the 30 weight files described in [weights/README.md](weights/README.md).
`analyses/ounkomol.py` applies the ladder to the data of Ounkomol et al., and
`training/train.py` holds the training procedure of every network.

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

`src/` model and ladder · `analyses/` the image-level analyses · `training/` how each network was
trained · `checkpoints/` the two networks of the paper · `weights/` where the others are ·
`data/` the per-cell tables ([data/README.md](data/README.md)) and the sample cell · `results/`
the frozen results · `docs/` the literature survey and the pipeline figure.

[docs/survey.md](docs/survey.md) scores thirteen label-free reconstruction papers
against a criterion fixed before reading: none reports a null floor.
Images are third-party: Zhu et al., *Nature Communications* 12:2614 (2021), on figshare
at [doi:10.6084/m9.figshare.13070666](https://doi.org/10.6084/m9.figshare.13070666);
linked, not re-hosted.

## License and citation

The code is MIT ([LICENSE](LICENSE)); the trained weights, the per-cell tables and the results are
CC BY 4.0 ([LICENSE-DATA](LICENSE-DATA)). Please cite the paper and this repository
([CITATION.cff](CITATION.cff)): A. Hatefi, M. Vafaiee, H. Azarnoush, *A Null Ladder for Label-Free
Marker Reconstruction, with Application to Virtual Staining of Neural Stem Cells* (submitted). All versions are
archived on Zenodo under [doi:10.5281/zenodo.24624024](https://doi.org/10.5281/zenodo.24624024); v1.0.0 is
[doi:10.5281/zenodo.24624025](https://doi.org/10.5281/zenodo.24624025).
