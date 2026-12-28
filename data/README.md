# Tables

One row per cell unless stated. `cell_key` is lineage_time_replicate_cell and names the image files
of Zhu et al.: `a_12h_2_9819` is cell 9819 of folder `a_12h2`. Correlations are stored signed; the
score of the paper is |r|. Fold 0 is tested on replicate 2 and fold 1 on replicate 1.

| file | rows | made by | holds |
|---|---|---|---|
| `ladder_scores.pkl.gz` | 120,924 | `src/null_ladder.py ladder` | model, shuffled pairing, template, brightfield, shape prior; positivity and central fraction with their shuffled partners |
| `predictions_fold{0,1}.pkl.gz` | 60,387 / 60,537 | `src/null_ladder.py fidelity` | correlation, SSIM, error, positivity of each marker |
| `percell/cells.csv.gz` | 120,924 | `analyses/cells.py` | intersection and union regions, prior at six blur widths, IoU, noise ceiling, spectra, intensity, correlation between the real maps, false-color ambiguity, brightfield statistics |
| `percell/learned_models.csv.gz` | 120,924 | `analyses/learned.py` | twelve trained runs: model, all-channel control, regression, pix2pix, three each |
| `percell/ablations.csv.gz` | 60,387 | `analyses/learned.py` | loss sweep, all-channel and raw-brightfield networks (fold 0) |
| `percell/temporal_transfer.csv.gz` | 43,373 | `analyses/learned.py` | networks trained without the last time point, on that time point |
| `percell/independent.csv.gz` | 86,632 | `analyses/independent.py` | the six independent experiments |
| `percell/ounkomol_fibrillarin.csv` | 56 pairs, 8 templates | `analyses/ounkomol.py` | the two rungs on the data of Ounkomol et al. |

Every column is described at the top of the script that wrote it. `python reproduce_paper.py`
computes the numbers of the paper from these files.
