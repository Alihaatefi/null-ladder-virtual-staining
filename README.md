# A Null Ladder for Label-Free Marker Reconstruction

Code and frozen results for *"A Null Ladder for Label-Free Marker Reconstruction,
with Application to Virtual Staining of Neural Stem Cells."*

A predicted-versus-real correlation is the usual way to report label-free stain
prediction, and alone it is hard to read: segmented cells are centred and convex, so a
predictor emitting a generic blob already scores well. The **null ladder** is a set of
predictors carrying no cell-specific information, scored under one metric on the same
cells and closed by a noise ceiling estimated from the targets. Reconstructing GFAP,
Olig2 and NeuN from one brightfield image over 120,924 cells, the model reaches 0.891
where a blurred silhouette reaches 0.688, a shuffled pairing 0.417, ceiling 0.969.

![pipeline](pipeline.png)

## Reproducing

```bash
pip install -r requirements.txt     # Python 3.13; PyTorch from the CUDA index
python null_ladder.py statistics    # no images, no GPU, no model
diff outputs/ladder_stats/ladder_statistics.md results/ladder_statistics.md
```

The diff is empty. It reproduces the file the paper's `rho = 0.891 [0.877, 0.903]` is
quoted from, and is the cheapest check that this repository is the one behind the
numbers. `python test_smoke.py` checks the model itself, also without the dataset.

With images under `data/`, `python null_ladder.py fidelity` writes the per-cell
predictions and `python null_ladder.py ladder` scores every rung against them.
`null_ladder.py` is the reference implementation of the rungs; `stemcell.py` is the
U-Net (encoder 2,353,312 + decoder 996,451 = 3,349,763 parameters), its staining loss
`0.5*L1 + 0.5*(1-SSIM) + 2*(1-Pearson)`, and the preprocessing.

`checkpoints/stage1_f{0,1}_best.pt` are the two replicate-swap folds and are the model
the paper reports. Their trainer also carried auxiliary heads this model does not
define, so filter `ckpt["model_state_dict"]` to keys starting `encoder.` or `decoder.`
before `load_state_dict`.

## Applying the ladder elsewhere

Four rungs need only predictions and targets and transfer unchanged to whole-slide or
volumetric data: the **constant** predictor, the **population template**, **input
identity**, and **shuffled pairing** — item *i*'s prediction scored against a different
item's target, same stratum, matched on size. Two assume segmented objects: the **shape
prior** (Gaussian blur, sigma = 2 px, of the brightfield Otsu mask) and the matching
that makes the shuffle demanding rather than trivial.

## Contents

`results/metrics.json` is the source of record and `results/RESULTS.md` holds every
table at its published value; `data/` holds the per-cell tables each rung is computed
from; `survey.md` scores thirteen label-free reconstruction papers against a criterion
fixed before reading — none reports a null floor. The remaining analyses, the baseline
and multi-seed checkpoints and the secondary per-cell tables are in the archival deposit.
Images are third-party: Zhu et al., *Nature Communications* 12:2614 (2021), on figshare
at [doi:10.6084/m9.figshare.13070666](https://doi.org/10.6084/m9.figshare.13070666)
under an open licence permitting reuse with attribution; linked, not re-hosted.

Code is MIT ([LICENSE](LICENSE)); cite via [CITATION.cff](CITATION.cff). Ali Hatefi,
Amirkabir University of Technology — ORCID [0009-0001-9982-8793](https://orcid.org/0009-0001-9982-8793).
