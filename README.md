# A Null Ladder for Label-Free Marker Reconstruction

Code and frozen results for the paper *"A Null Ladder for Label-Free Marker
Reconstruction, with Application to Virtual Staining of Neural Stem Cells."*

A predicted-versus-real correlation is the usual way to report label-free stain
prediction, and on its own it is hard to read: segmented cells are centred and
roughly convex, so a predictor emitting a generic blob already scores well. The
**null ladder** is a set of predictors carrying no cell-specific information, scored
under one metric on the same cells and closed at the top by a noise ceiling
estimated from the targets, so a correlation sits on a bounded scale rather than
against an implicit 1.0. The case study reconstructs GFAP, Olig2 and NeuN from one
brightfield image of a neural stem cell, over 120,924 cells.

<p align="center"><img src="figures/pipeline.png" width="94%"></p>

## Requirements

```bash
pip install -r requirements.txt
```

Python 3.13; the `pandas<3` and `scikit-learn<1.7` pins are load-bearing. Install
PyTorch from the official CUDA index. `python tests/smoke_model.py` checks the model
without needing the dataset.

## Data

Images are from Zhu et al., *Nature Communications* 12:2614 (2021), deposited on
figshare at [doi:10.6084/m9.figshare.13070666](https://doi.org/10.6084/m9.figshare.13070666)
under an open licence permitting reuse with attribution. They are linked rather than
re-hosted; `data_samples/` holds one cell's four channels to show the format. Unpack
the images under `data/` for anything that needs them. Channel key: Ch1 brightfield,
Ch2 GFAP, Ch3 Olig2, Ch11 NeuN.

## Reproducing

**One command, on a bare clone** — no images, no GPU, no model:

```bash
python scripts/ladder_statistics.py
diff outputs/ladder_stats/ladder_statistics.md results/ladder_statistics.md
```

The diff is empty. It reproduces the file the paper's `rho = 0.891 [0.877, 0.903]`
is quoted from, and is the cheapest check that this repository is the one behind the
numbers.

**The rest need the images**, since they build the nulls from the brightfield mask or
run the model. `reconstruction_fidelity.py` writes the per-cell tables, `null_ladder.py`
is the reference implementation of every rung and the others import their nulls from
it: `noise_ceiling`, `shape_prior_sigma_sensitivity`, `triage_null`,
`eval_inducer_nulls`, `ladder_on_baselines`. Each writes under `outputs/<name>/`;
`results/RESULTS.md` holds every table frozen at the published values.

`checkpoints/stage1_f{0,1}_best.pt` are the two replicate-swap folds and are the
model the paper reports. They were saved by a trainer carrying auxiliary heads this
model does not define, so filter the state dict:

```python
state = {k: v for k, v in ckpt["model_state_dict"].items()
         if k.startswith(("encoder.", "decoder."))}
model.load_state_dict(state, strict=True)
```

Training them is not scripted here; `src/train_stage1.py` is the training code.

## Using the ladder on your own data

Four rungs need only predictions and targets, and transfer unchanged to whole-slide
or volumetric settings: the **constant** predictor (zero variance, reported as 0),
the **population template** (mean training map on every item), **input identity**,
and **shuffled pairing** (item *i*'s prediction scored against a different item's
target, same stratum, matched on size). Two elements assume segmented objects: the
**shape prior** (Gaussian blur, sigma = 2 px, of the brightfield Otsu mask) and the
size-and-stratum matching that makes the shuffle demanding. In a field-of-view
setting the shuffle still works; the mask-derived prior needs a construction we have
not developed.

## What is here

`src/` model and training · `scripts/` the analyses · `checkpoints/` the two folds ·
`outputs/paper_recon/percell/` the per-cell tables every rung is computed from ·
`results/` `metrics.json` plus the frozen tables · `survey/` the null-baseline
reporting survey, protocol and per-paper verdicts.

The `metrics.json` keys are the phase labels the analyses were written under, kept so
the file stays byte-identical to the one the paper used: `r1` fidelity, `r2` ladder,
`r3` leakage, `r4*` specificity, `r5` positivity, `r6` denoising, `r7*` ablations,
`r10*` colour. The analyses behind the secondary tables, the baseline and multi-seed
checkpoints and the remaining per-cell tables are in the archival deposit, made at
publication.

## Citation and licence

Cite the paper and the software release together; metadata in
[CITATION.cff](CITATION.cff). Code is MIT ([LICENSE](LICENSE)); the dataset keeps its
own terms.

Ali Hatefi, Department of Biomedical Engineering, Amirkabir University of Technology,
Tehran, Iran. ORCID [0009-0001-9982-8793](https://orcid.org/0009-0001-9982-8793).
