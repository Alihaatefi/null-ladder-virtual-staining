# Frozen results

rho = |r| of the within-mask Pearson correlation, taken per cell and then averaged (the mean of |r|, not |mean r|). The training loss
keeps the signed r. SD = standard deviation over cells; median [Q1, Q3] over cells. Confidence intervals are the clustered bootstrap over the
18 replicate x lineage x time strata (2000 resamples, seed 42). Source: `results/metrics.json`; the per-cell ladder table is `data/ladder_scores.pkl.gz` (`python src/null_ladder.py statistics` reproduces `results/ladder_statistics.md`).

## Ladder (own-marker rho, mean +- SD; median [Q1, Q3])

| rung | All cells | Astrocytes | Neurons | Oligodendrocytes |
|---|---|---|---|---|
| model | 0.891 +- 0.085; 0.913 [0.858, 0.949] | 0.909 +- 0.086; 0.937 [0.882, 0.966] | 0.878 +- 0.078; 0.896 [0.849, 0.928] | 0.873 +- 0.089; 0.896 [0.838, 0.934] |
| shuffled | 0.400 +- 0.235; 0.392 [0.203, 0.583] | 0.416 +- 0.246; 0.408 [0.210, 0.612] | 0.387 +- 0.226; 0.380 [0.198, 0.562] | 0.383 +- 0.224; 0.378 [0.196, 0.556] |
| population_template | 0.572 +- 0.229; 0.610 [0.421, 0.754] | 0.578 +- 0.241; 0.617 [0.411, 0.773] | 0.593 +- 0.208; 0.628 [0.465, 0.755] | 0.534 +- 0.226; 0.570 [0.379, 0.713] |
| brightfield_identity | 0.352 +- 0.203; 0.348 [0.183, 0.510] | 0.324 +- 0.206; 0.304 [0.150, 0.477] | 0.359 +- 0.191; 0.362 [0.210, 0.501] | 0.399 +- 0.207; 0.417 [0.232, 0.565] |
| shape_prior | 0.688 +- 0.134; 0.710 [0.617, 0.785] | 0.733 +- 0.108; 0.749 [0.676, 0.809] | 0.605 +- 0.141; 0.624 [0.529, 0.702] | 0.712 +- 0.121; 0.733 [0.652, 0.797] |
| constant | 0 (assigned) | 0 (assigned) | 0 (assigned) | 0 (assigned) |

Signed means for comparison (not used as the score): model: 0.891 (0.0% of cells negative); shuffled: 0.342 (15.2% of cells negative); population_template: 0.565 (2.8% of cells negative); brightfield_identity: -0.249 (76.3% of cells negative); shape_prior: 0.688 (0.0% of cells negative)

## Gaps

| gap | All cells | Astrocytes | Neurons | Oligodendrocytes |
|---|---|---|---|---|
| Delta_shape = model - shape prior (headline) | 0.203 [0.181, 0.229]; win 97.9% | 0.175 [0.163, 0.188]; win 97.6% | 0.273 [0.258, 0.293]; win 98.6% | 0.161 [0.158, 0.163]; win 97.4% |
| delta_shape per cell: mean +- SD; median [Q1, Q3] | 0.203 +- 0.122; 0.187 [0.120, 0.269] | 0.175 +- 0.095; 0.171 [0.113, 0.233] | 0.273 +- 0.138; 0.265 [0.179, 0.353] | 0.161 +- 0.104; 0.146 [0.095, 0.209] |
| Delta_spec = model - shuffled pairing (own masks) | 0.491 [0.480, 0.502]; win 99.0% | 0.492 [0.475, 0.506]; win 99.0% | 0.491 [0.471, 0.519]; win 99.0% | 0.490 [0.476, 0.498]; win 99.1% |
| delta_spec per cell: mean +- SD; median [Q1, Q3] | 0.491 +- 0.239; 0.493 [0.308, 0.683] | 0.492 +- 0.248; 0.494 [0.296, 0.694] | 0.491 +- 0.231; 0.495 [0.316, 0.678] | 0.490 +- 0.229; 0.490 [0.318, 0.670] |
| noise ceiling | 0.969 | 0.990 | 0.927 | 0.985 |
| range covered, shape prior -> ceiling | 72.2% | 68.3% | 84.8% | 59.0% |
| range covered against a ceiling of 1 (all cells) | 65.0% |

Headline: model 0.891 (clustered CI 0.877-0.903; cell-level CI 0.8904-0.8914; ratio 27.2); folds 0.887/0.895. Per channel (mean +- SD): gfap 0.885 +- 0.095; olig2 0.873 +- 0.084; neun 0.857 +- 0.098.

## The shuffled pairing in four scoring regions (all cells)

| region | matched | shuffled | Delta_spec [CI] | win |
|---|---|---|---|---|
| own | 0.891 | 0.400 | 0.491 [0.480, 0.502] | 99.0% |
| mask_i | 0.891 | 0.441 | 0.450 [0.436, 0.461] | 98.5% |
| inter | 0.882 | 0.375 | 0.507 [0.491, 0.520] | 98.5% |
| union | 0.914 | 0.433 | 0.481 [0.467, 0.494] | 98.9% |

## The ladder under two metrics

| predictor | pearson | iou@50 | iou@75 | iou@90 |
|---|---|---|---|---|
| model | 0.891 | 0.809 | 0.621 | 0.387 |
| shape prior | 0.688 | 0.703 | 0.505 | 0.277 |
| shuffled (own masks) | 0.400 | 0.420 | 0.274 | 0.141 |

## Learned baselines

Own-mask ladder (frozen first run of each method):

| method | rho | shuffled (own) | Delta_spec | Delta_shape |
|---|---|---|---|---|
| ours (own-channel) | 0.8909 | 0.3996 | 0.4913 | 0.2027 |
| regression | 0.8868 | 0.3991 | 0.4877 | 0.1986 |
| pix2pix | 0.8759 | 0.3950 | 0.4809 | 0.1876 |

Three runs per method (mean +- SD): 
- Regression: own rho 0.8873 +- 0.0005; GFAP 0.8864; Olig2 0.8772; NeuN 0.8620; MAE 0.1093
- pix2pix: own rho 0.8784 +- 0.0055; GFAP 0.8798; Olig2 0.8682; NeuN 0.8516; MAE 0.1141
- own-channel (ours, 3 seeds): own rho 0.8902 +- 0.0010
- all-channel supervision (3 seeds): own rho 0.8915 +- 0.0003

## Temporal transfer, loss weights, z-score ablation

- cross-time (early/mid -> late): 0.897; headline model on the same 43,373 late cells: 0.909
- loss weights (fold 0, reduced schedule), own rho: full 0.8765; l1_heavy 0.8744; l1_ssim 0.8718; l1_only 0.8687
- without the brightfield z-score (raw_bf): 0.7752; all-channel: 0.8790

## Independent experiments (frozen model; cell-passes weighted means of the strata)

| inducer | cells | GFAP model | prior | Delta_shape | NeuN model | prior | Delta_shape |
|---|---|---|---|---|---|---|---|
| cntf | 11,266 | 0.828 | 0.729 | +0.099 | 0.680 | 0.781 | -0.100 |
| ln | 20,801 | 0.906 | 0.803 | +0.103 | 0.872 | 0.696 | +0.176 |
| mt | 11,151 | 0.844 | 0.763 | +0.082 | 0.709 | 0.765 | -0.055 |
| ngf | 10,692 | 0.858 | 0.759 | +0.099 | 0.676 | 0.747 | -0.071 |
| nt3 | 28,504 | 0.916 | 0.773 | +0.143 | 0.893 | 0.689 | +0.204 |
| nt4 | 4,218 | 0.854 | 0.778 | +0.076 | 0.800 | 0.771 | +0.028 |
| pooled | 86,632 | 0.883 | 0.772 | +0.111 | 0.805 | 0.724 | +0.082 |

Shuffled null in the own-mask design (pooled): GFAP 0.506, NeuN 0.497; Delta_spec over the twelve channel-condition strata +0.142 to +0.469.

NeuN conditions below the shape prior, by blur width: sigma 1: 0; sigma 1.5: 2; sigma 2: 3; sigma 2.5: 4; sigma 3: 4.

Size-matched NeuN check: cntf -0.110; mt -0.033; ngf -0.057; nt4 +0.027.
Olig2 on NT-3 and LN: model 0.920, shape prior 0.781, margin +0.139; training neuron strata margin +0.145.

## Other numbers that were re-scored by hand

- Ounkomol et al. released data (56 ordered pairs, 8 leave-one-out templates): shuffled 0.037, template 0.087 as absolute values (0.036, 0.087 signed).

## Unchanged (do not involve the within-cell correlation)

Positivity and central-fraction correlations (across cells), calibration slopes, noise ceilings, triage and trajectory numbers, the colour (angular-error) analysis,
SSIM/MAE, parameter counts and GFLOPs: as reported in the paper.
