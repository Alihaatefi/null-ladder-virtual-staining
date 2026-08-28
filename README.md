# A Null Ladder for Label-Free Marker Reconstruction

Code and frozen results for the paper of the same name, *"with Application to Virtual
Staining of Neural Stem Cells."* A predicted-versus-real correlation is the usual way to report label-free stain
prediction, and alone it is hard to read: segmented cells are centred and convex, so a
generic blob already scores well. The **null ladder** is a set of predictors carrying no
cell-specific information, scored under one metric on the same cells and closed by a
noise ceiling. Over 120,924 cells the model reaches 0.891, a blurred silhouette 0.688.

![pipeline](docs/pipeline.png)

## Demo

```bash
pip install -r requirements.txt   # Python 3.13
python demo.py
```

Runs a frozen fold on `data/sample_cell.npz` and writes `demo_output.png`: brightfield
in, three predicted maps, the real captures below, the shape-prior null beside them —
printing each correlation next to that null.

## Reproducing

```bash
python src/null_ladder.py statistics   # no images, no GPU, no model
diff outputs/ladder_stats/ladder_statistics.md results/ladder_statistics.md
```

The diff is empty: it reproduces the file the paper's `rho = 0.891 [0.877, 0.903]` is
quoted from. `demo.py` checks the model itself, on the bundled cell.
With the full images, `src/null_ladder.py fidelity` writes the per-cell predictions
and `ladder` scores every rung; it is the reference implementation. `src/model.py` is
the U-Net (3,349,763 parameters), its loss and preprocessing.

## Applying the ladder elsewhere

`score_ladder.py` knows nothing about this dataset or model — give it arrays and it
returns the rungs: `score_ladder(pred, target, mask, strata=, size=, inp=)`. Run it
directly for a synthetic demonstration: a predictor seeing internal structure scores
0.948, one knowing only the outline scores 0.791 — respectable alone, worth +0.119
against its own shape prior of 0.672 where the first is worth +0.276. Four rungs need only predictions and targets and transfer unchanged to whole-slide or
volumetric data: **constant**, **population template**, **input identity**, and
**shuffled pairing** — item *i* scored against a different item's target, same stratum,
matched on size. Two assume segmented objects: the **shape prior** and that matching.

## Contents

```
src/           model.py, null_ladder.py
checkpoints/   the two replicate-swap folds
data/          the sample cell, and the per-cell tables each rung uses
results/       metrics.json, the source of record, and the frozen tables
docs/          survey.md, the pipeline figure
```

[docs/survey.md](docs/survey.md) scores thirteen label-free reconstruction papers
against a criterion fixed before reading — none reports a null floor. The remaining
analyses and the baseline and multi-seed checkpoints are in the archival deposit.
Images are third-party: Zhu et al., *Nature Communications* 12:2614 (2021), figshare
[doi:10.6084/m9.figshare.13070666](https://doi.org/10.6084/m9.figshare.13070666) under
an open licence with attribution; linked, not re-hosted. Code is MIT ([LICENSE](LICENSE)).
