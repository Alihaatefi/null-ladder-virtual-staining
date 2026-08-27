# A Null Ladder for Label-Free Marker Reconstruction

Code and frozen results for the paper of the same name, subtitled *"with Application
to Virtual Staining of Neural Stem Cells."*

A predicted-versus-real correlation is the usual way to report label-free stain
prediction, and alone it is hard to read: segmented cells are centred and convex, so a
generic blob already scores well. The **null ladder** is a set of predictors carrying no
cell-specific information, scored under one metric on the same cells and closed by a
noise ceiling. Over 120,924 cells the model reaches 0.891, a blurred silhouette 0.688.

![pipeline](pipeline.png)
## Demo

```bash
pip install -r requirements.txt   # Python 3.13; PyTorch from the CUDA index
python demo.py
```

Runs a frozen fold on the cell bundled as `sample_cell.npz` and writes
`demo_output.png`: brightfield in, the three predicted maps, the real captures below
them, the shape-prior null beside those — and prints each correlation next to that null.

## Reproducing

```bash
python null_ladder.py statistics    # no images, no GPU, no model
diff outputs/ladder_stats/ladder_statistics.md results/ladder_statistics.md
```

The diff is empty: it reproduces the file the paper's `rho = 0.891 [0.877, 0.903]` is
quoted from. `python test_smoke.py` checks the model, also without the dataset.

With the full images under `data/`, `null_ladder.py fidelity` writes the per-cell
predictions and `null_ladder.py ladder` scores every rung. `null_ladder.py` is the
reference implementation of the rungs; `model.py` is the U-Net (encoder 2,353,312 +
decoder 996,451 = 3,349,763 parameters), its staining loss and preprocessing.
`checkpoints/model_fold{0,1}.pt` are the two replicate-swap folds, the model the paper
reports; `demo.py` shows how to load one.

## Applying the ladder elsewhere

Four rungs need only predictions and targets and transfer unchanged to whole-slide or
volumetric data: the **constant** predictor, the **population template**, **input
identity**, and **shuffled pairing** — item *i*'s prediction scored against a different
item's target, same stratum, matched on size. Two assume segmented objects: the **shape
prior** (blur sigma 2 px of the brightfield Otsu mask) and that matching.

## Contents

`results/metrics.json` is the source of record and `results/RESULTS.md` every table at
its published value; `data/` holds the per-cell tables each rung is computed from;
`survey.md` scores thirteen label-free reconstruction papers against a criterion fixed
before reading — none reports a null floor. The remaining analyses and the baseline and
multi-seed checkpoints are in the archival deposit. Images are third-party: Zhu et al.,
*Nature Communications* 12:2614 (2021), figshare
[doi:10.6084/m9.figshare.13070666](https://doi.org/10.6084/m9.figshare.13070666) under
an open licence with attribution; linked, not re-hosted. Code is MIT
([LICENSE](LICENSE)); cite via [CITATION.cff](CITATION.cff). Ali Hatefi, Amirkabir
University of Technology, ORCID [0009-0001-9982-8793](https://orcid.org/0009-0001-9982-8793).
