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
pip install -r requirements.txt   # Python 3.13; PyTorch from the CUDA index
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
quoted from. `test_smoke.py` checks the model, also without the dataset.
With the full images in place, `src/null_ladder.py fidelity` writes the per-cell
predictions and `src/null_ladder.py ladder` scores every rung; that file is the
reference implementation. `src/model.py` is the U-Net (3,349,763 parameters), its loss
and preprocessing; `checkpoints/model_fold{0,1}.pt` the two replicate-swap folds.

## Applying the ladder elsewhere

Four rungs need only predictions and targets and transfer unchanged to whole-slide or
volumetric data: the **constant** predictor, the **population template**, **input
identity**, and **shuffled pairing** — item *i*'s prediction scored against a different
item's target, same stratum, matched on size. Two assume segmented objects: the **shape
prior** (blur sigma 2 px of the Otsu mask) and that matching.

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
