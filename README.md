# A Null Ladder for Label-Free Marker Reconstruction

Code and frozen results for the paper *"A Null Ladder for Label-Free Marker
Reconstruction, with Application to Virtual Staining of Neural Stem Cells."*

A high predicted-versus-real correlation is the standard way to report label-free
stain prediction, and on its own it is hard to read. Segmented single cells are
centred and roughly convex, so a predictor that emits a generic blob, knowing
nothing about which cell it was given, already scores well. The **null ladder** is a
set of predictors carrying no cell-specific information, scored under one metric on
the same cells and closed at the top by a noise ceiling estimated from the targets,
so a reported correlation sits on a bounded scale instead of against an implicit 1.0.

The case study is a lightweight U-Net reconstructing three lineage markers (GFAP,
Olig2, NeuN) from one brightfield image of a neural stem cell, over 120,924 cells
with replicate-swap cross-validation.

<p align="center"><img src="figures/pipeline.png" width="94%" alt="Pipeline overview"></p>

## Requirements

```bash
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.13. `requirements.txt` pins `pandas<3` and `scikit-learn<1.7`; both bounds
are load-bearing. Install PyTorch from the official CUDA index rather than plain
PyPI. Results here were produced with the cu124 build on an RTX 4060 Ti.

`tests/` are standalone scripts, not a pytest suite. `python tests/smoke_model.py`
runs without the dataset; the rest read real images.

## Data

The images are from Zhu et al., *Nature Communications* 12:2614 (2021), deposited on
figshare at [doi:10.6084/m9.figshare.13070666](https://doi.org/10.6084/m9.figshare.13070666)
under an open licence that permits reuse with attribution. They are linked rather
than re-hosted, apart from the 24 sample crops in `data_samples/`, so that
attribution stays with the authors who produced them. Place the unpacked image
folders under `data/` to run anything that needs the raw images.

Channel key: Ch1 brightfield, Ch2 GFAP, Ch3 Olig2, Ch11 NeuN.

## Reproducing the paper

**One command, on a bare clone.** No images, no GPU, no model -- it reads only the
per-cell table shipped in `outputs/`:

```bash
python scripts/ladder_statistics.py
diff outputs/ladder_stats/ladder_statistics.md results/ladder_statistics.md
```

The diff is empty. That run reproduces the frozen file the paper's interval
`rho = 0.891 [0.877, 0.903]` is quoted from, and is the cheapest way to confirm this
repository is the one behind the numbers.

**The rest need the images**, because they either build the null predictors from the
brightfield mask or run the model:

```bash
python scripts/reconstruction_fidelity.py   # headline fidelity; writes the per-cell tables
python scripts/null_ladder.py               # the ladder itself
python scripts/noise_ceiling.py             # noise ceiling
python scripts/shape_prior_sigma_sensitivity.py
python scripts/triage_null.py               # triage enrichment against its null
python scripts/eval_inducer_nulls.py        # ladder on the unseen-inducer cells
python scripts/ladder_on_baselines.py       # ladder on the learned baselines
```

Each writes its summary under `outputs/<name>/`. The copies in `results/` are those
summaries frozen at the values the paper reports, so any rerun can be diffed against
them. `ladder_on_baselines.py` and `eval_selection_sensitivity.py` additionally need
the baseline checkpoints from the archival deposit.

`scripts/null_ladder.py` is the reference implementation of every rung; the other
analyses import their nulls from it rather than redefining them.

### Loading the frozen checkpoints

`checkpoints/stage1_f0_best.pt` and `stage1_f1_best.pt` are the two replicate-swap
folds. Both were saved by a trainer that also carried three auxiliary classification
heads, which this model does not define, so `strict=True` on the raw state dict fails
on their keys. Filter to the encoder and decoder and it loads exactly:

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

Parameter count reproduces the paper: encoder 2,353,312 plus decoder 996,451,
3,349,763 in total. The frozen folds are the model the paper reports; training them
is not scripted here, but `src/train_stage1.py` is the training code and
`scripts/ablations.py` retrains the loss and supervision variants into
`checkpoints/ablation/`.

## Using the ladder on your own data

Four of the five rungs need only predictions and targets, and transfer to whole-slide
or volumetric settings unchanged:

- **constant** -- the per-cell channel mean; zero variance, so its correlation is
  undefined and is reported as 0 by convention
- **population template** -- the mean training map applied to every test item
- **input identity** -- the normalised input used directly as the prediction
- **shuffled pairing** -- the prediction for item *i* scored against a *different*
  item's target, drawn from the same stratum and matched on size

Two elements assume segmented objects: the **shape prior** (Gaussian blur, sigma = 2 px,
of the brightfield Otsu mask) and the size- and stratum-matching that makes the
shuffle demanding rather than trivial. In a field-of-view setting the shuffle is
still easy; the mask-derived prior needs a different construction, which we have not
developed.

## What is here

```
src/          model, dataset, preprocessing, staining loss, training
scripts/      every analysis reported in the paper
tests/        smoke tests
checkpoints/  the two Stage-1 folds, and the loss/input/supervision ablations
outputs/paper_recon/percell/   per-cell prediction tables (46 MB): the input to
              every ladder rung, the clustered bootstrap and the triage curve
results/      metrics.json and one summary table per analysis
survey/       the null-baseline reporting survey: protocol, search record, verdicts
figures/      pipeline and reconstruction figures
data_samples/ 24 example cells (four channels each) for illustration
```

### Results

| file | what it holds |
| --- | --- |
| [reconstruction_metrics.md](results/reconstruction_metrics.md) | per-lineage fidelity: Pearson, SSIM, MAE |
| [ladder_statistics.md](results/ladder_statistics.md) | clustered bootstrap, Fisher-z check, paired per-cell test |
| [noise_ceiling.md](results/noise_ceiling.md) | the ceiling that closes the ladder at the top |
| [sigma_sensitivity.md](results/sigma_sensitivity.md) | how far the shape-prior rung moves with its blur width |
| [ladder_baselines.md](results/ladder_baselines.md) | the ladder applied to regression and pix2pix |
| [inducer_generalization.md](results/inducer_generalization.md) | six unseen chemical inducers, raw correlation |
| [inducer_nulls.md](results/inducer_nulls.md) | the same cells scored against the ladder |
| [triage_null.md](results/triage_null.md) | staining-triage enrichment against a brightfield-only null |
| [selection_sensitivity.md](results/selection_sensitivity.md) | does checkpoint selection move the comparison |
| [multiseed_eval.md](results/multiseed_eval.md) | own- versus all-channel supervision over three seeds |

`results/metrics.json` is the source of record. Its top-level keys are the phase
labels the analyses were written under, kept as they are so the file stays
byte-identical to the one the paper was written from: `r1` fidelity, `r2` the null
ladder, `r3` leakage, `r4`/`r4b`/`r4c` marker specificity, `r5` positivity,
`r6` denoising, `r7`/`r7b` ablations, `r10`/`r10b` colour.

One class of artefact is deferred for size: the training checkpoints behind the
learned baselines, the multi-seed repeats and the cross-time transfers, about 1.4 GB.
Those go to a public archival deposit made at publication, and this README is updated
with its DOI at that point.

<p align="center"><img src="figures/predicted_markers_grayscale.png" width="94%" alt="Predicted grayscale marker maps"></p>
<p align="center"><sub><em>Held-out cells: the brightfield input, the three predicted marker maps in grayscale, and the three real maps. The red outline marks each cell's own supervised channel.</em></sub></p>

## License

Code is released under the MIT License (see [LICENSE](LICENSE)). The dataset remains
under its own licence terms and is not redistributed here beyond the illustrative
sample in `data_samples/`.

## Citation

If you use this code or the null ladder it implements, please cite the paper and the
software release together; metadata is in [CITATION.cff](CITATION.cff).

## Author

Ali Hatefi -- Department of Biomedical Engineering, Amirkabir University of
Technology, Tehran, Iran.
ORCID [0009-0001-9982-8793](https://orcid.org/0009-0001-9982-8793).
