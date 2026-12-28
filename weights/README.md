# Weights of the baselines, seeds and ablations

The two networks of the paper are in `checkpoints/`. The other 30 weight files (13.4 MB each,
403 MB together) are too large for the repository and have their own Zenodo record:

**https://doi.org/10.5281/zenodo.25727366**

Put the `.pt` files in this folder and check them with `sha256sum -c SHA256SUMS`. They are read
by `python -m analyses.learned`. Every file holds the weights of the same 3,349,763-parameter
network (`StemCellNet` in `src/model.py`), selected on the inner validation set.

| files | what they are |
|---|---|
| `own_seed{123,456}_fold{0,1}` | the paper's model, two more runs (seed 42 is `checkpoints/`) |
| `allch_seed{42,123,456}_fold{0,1}` | the same model supervised on all three markers |
| `regression_run{1,2,3}_fold{0,1}` | L1 regression baseline |
| `pix2pix_run{1,2,3}_fold{0,1}` | pix2pix baseline, generator only |
| `ablation_{full,l1_heavy,l1_ssim,l1_only}_fold0` | loss sweep, one fold, reduced schedule |
| `ablation_{allch,raw_bf}_fold0` | all-channel supervision; brightfield without the z-score |
| `earlymid_fold{0,1}` | trained without the last time point of each lineage |

`fold0` is trained on replicate 1 and tested on replicate 2, `fold1` the other way round.
`training/train.py` states how each file was made. License: CC BY 4.0.
