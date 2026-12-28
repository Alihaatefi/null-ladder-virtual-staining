# Every value of the paper, recomputed

Written by `python reproduce_paper.py --write`. 409 of 413 values agree with the paper at the printed precision; 4 differ in the last digit for the reason given; 0 are unexplained.

## Data (Methods; Table A in S1 Appendix)

| quantity | paper | recomputed | |
|---|---|---|---|
| cells | 120,924 | 120924.00 | ok |
| cells per replicate [1] | 60,537 | 60537.00 | ok |
| cells per replicate [2] | 60,387 | 60387.00 | ok |
| cells failing mask quality control | 1,783 | 1783.00 | ok |
| cells in a_12h [1] | 4,497 | 4497.00 | ok |
| cells in a_12h [2] | 5,772 | 5772.00 | ok |
| cells in a_1d [1] | 11,838 | 11838.00 | ok |
| cells in a_1d [2] | 11,521 | 11521.00 | ok |
| cells in a_2d [1] | 11,979 | 11979.00 | ok |
| cells in a_2d [2] | 9,859 | 9859.00 | ok |
| cells in n_1d [1] | 4,508 | 4508.00 | ok |
| cells in n_1d [2] | 6,516 | 6516.00 | ok |
| cells in n_3d [1] | 9,807 | 9807.00 | ok |
| cells in n_3d [2] | 8,105 | 8105.00 | ok |
| cells in n_5d [1] | 4,097 | 4097.00 | ok |
| cells in n_5d [2] | 4,738 | 4738.00 | ok |
| cells in o_1d [1] | 2,557 | 2557.00 | ok |
| cells in o_1d [2] | 2,951 | 2951.00 | ok |
| cells in o_2d [1] | 4,313 | 4313.00 | ok |
| cells in o_2d [2] | 5,165 | 5165.00 | ok |
| cells in o_3d [1] | 6,941 | 6941.00 | ok |
| cells in o_3d [2] | 5,760 | 5760.00 | ok |

## Table 3, the ladder by lineage (mean, SD, median, Q1, Q3)

| quantity | paper | recomputed | |
|---|---|---|---|
| model, astrocytes [1] | 0.909 | 0.90868 | ok |
| model, astrocytes [2] | 0.086 | 0.08563 | ok |
| model, astrocytes [3] | 0.937 | 0.93669 | ok |
| model, astrocytes [4] | 0.882 | 0.88168 | ok |
| model, astrocytes [5] | 0.966 | 0.96574 | ok |
| model, neurons [1] | 0.878 | 0.87794 | ok |
| model, neurons [2] | 0.078 | 0.07751 | ok |
| model, neurons [3] | 0.896 | 0.89556 | ok |
| model, neurons [4] | 0.849 | 0.84866 | ok |
| model, neurons [5] | 0.928 | 0.92836 | ok |
| model, oligodendrocytes [1] | 0.873 | 0.87299 | ok |
| model, oligodendrocytes [2] | 0.089 | 0.08856 | ok |
| model, oligodendrocytes [3] | 0.896 | 0.89556 | ok |
| model, oligodendrocytes [4] | 0.838 | 0.83821 | ok |
| model, oligodendrocytes [5] | 0.934 | 0.93356 | ok |
| model, all cells [1] | 0.891 | 0.89091 | ok |
| model, all cells [2] | 0.085 | 0.08548 | ok |
| model, all cells [3] | 0.913 | 0.91254 | ok |
| model, all cells [4] | 0.858 | 0.85788 | ok |
| model, all cells [5] | 0.949 | 0.94908 | ok |
| shuffled, astrocytes [1] | 0.416 | 0.41646 | ok |
| shuffled, astrocytes [2] | 0.246 | 0.24576 | ok |
| shuffled, astrocytes [3] | 0.408 | 0.40810 | ok |
| shuffled, astrocytes [4] | 0.210 | 0.20993 | ok |
| shuffled, astrocytes [5] | 0.612 | 0.61156 | ok |
| shuffled, neurons [1] | 0.387 | 0.38713 | ok |
| shuffled, neurons [2] | 0.226 | 0.22641 | ok |
| shuffled, neurons [3] | 0.380 | 0.38048 | ok |
| shuffled, neurons [4] | 0.198 | 0.19756 | ok |
| shuffled, neurons [5] | 0.562 | 0.56195 | ok |
| shuffled, oligodendrocytes [1] | 0.383 | 0.38289 | ok |
| shuffled, oligodendrocytes [2] | 0.224 | 0.22396 | ok |
| shuffled, oligodendrocytes [3] | 0.378 | 0.37838 | ok |
| shuffled, oligodendrocytes [4] | 0.196 | 0.19624 | ok |
| shuffled, oligodendrocytes [5] | 0.556 | 0.55602 | ok |
| shuffled, all cells [1] | 0.400 | 0.39961 | ok |
| shuffled, all cells [2] | 0.235 | 0.23546 | ok |
| shuffled, all cells [3] | 0.392 | 0.39197 | ok |
| shuffled, all cells [4] | 0.203 | 0.20275 | ok |
| shuffled, all cells [5] | 0.583 | 0.58276 | ok |
| template, astrocytes [1] | 0.578 | 0.57769 | ok |
| template, astrocytes [2] | 0.241 | 0.24087 | ok |
| template, astrocytes [3] | 0.617 | 0.61718 | ok |
| template, astrocytes [4] | 0.411 | 0.41116 | ok |
| template, astrocytes [5] | 0.773 | 0.77329 | ok |
| template, neurons [1] | 0.593 | 0.59286 | ok |
| template, neurons [2] | 0.208 | 0.20799 | ok |
| template, neurons [3] | 0.628 | 0.62800 | ok |
| template, neurons [4] | 0.465 | 0.46470 | ok |
| template, neurons [5] | 0.755 | 0.75521 | ok |
| template, oligodendrocytes [1] | 0.534 | 0.53419 | ok |
| template, oligodendrocytes [2] | 0.226 | 0.22554 | ok |
| template, oligodendrocytes [3] | 0.570 | 0.57037 | ok |
| template, oligodendrocytes [4] | 0.379 | 0.37939 | ok |
| template, oligodendrocytes [5] | 0.713 | 0.71319 | ok |
| template, all cells [1] | 0.572 | 0.57247 | ok |
| template, all cells [2] | 0.229 | 0.22858 | ok |
| template, all cells [3] | 0.610 | 0.60981 | ok |
| template, all cells [4] | 0.421 | 0.42090 | ok |
| template, all cells [5] | 0.754 | 0.75390 | ok |
| brightfield, astrocytes [1] | 0.324 | 0.32405 | ok |
| brightfield, astrocytes [2] | 0.206 | 0.20566 | ok |
| brightfield, astrocytes [3] | 0.304 | 0.30449 | ok |
| brightfield, astrocytes [4] | 0.150 | 0.15038 | ok |
| brightfield, astrocytes [5] | 0.477 | 0.47698 | ok |
| brightfield, neurons [1] | 0.359 | 0.35855 | ok |
| brightfield, neurons [2] | 0.191 | 0.19056 | ok |
| brightfield, neurons [3] | 0.362 | 0.36192 | ok |
| brightfield, neurons [4] | 0.210 | 0.20998 | ok |
| brightfield, neurons [5] | 0.501 | 0.50097 | ok |
| brightfield, oligodendrocytes [1] | 0.399 | 0.39907 | ok |
| brightfield, oligodendrocytes [2] | 0.207 | 0.20673 | ok |
| brightfield, oligodendrocytes [3] | 0.417 | 0.41741 | ok |
| brightfield, oligodendrocytes [4] | 0.232 | 0.23205 | ok |
| brightfield, oligodendrocytes [5] | 0.565 | 0.56501 | ok |
| brightfield, all cells [1] | 0.352 | 0.35200 | ok |
| brightfield, all cells [2] | 0.203 | 0.20349 | ok |
| brightfield, all cells [3] | 0.348 | 0.34823 | ok |
| brightfield, all cells [4] | 0.183 | 0.18319 | ok |
| brightfield, all cells [5] | 0.510 | 0.50950 | ok |
| shape prior, astrocytes [1] | 0.733 | 0.73328 | ok |
| shape prior, astrocytes [2] | 0.108 | 0.10757 | ok |
| shape prior, astrocytes [3] | 0.749 | 0.74917 | ok |
| shape prior, astrocytes [4] | 0.676 | 0.67579 | ok |
| shape prior, astrocytes [5] | 0.809 | 0.80874 | ok |
| shape prior, neurons [1] | 0.605 | 0.60460 | ok |
| shape prior, neurons [2] | 0.141 | 0.14075 | ok |
| shape prior, neurons [3] | 0.624 | 0.62384 | ok |
| shape prior, neurons [4] | 0.529 | 0.52873 | ok |
| shape prior, neurons [5] | 0.702 | 0.70215 | ok |
| shape prior, oligodendrocytes [1] | 0.712 | 0.71201 | ok |
| shape prior, oligodendrocytes [2] | 0.121 | 0.12067 | ok |
| shape prior, oligodendrocytes [3] | 0.733 | 0.73262 | ok |
| shape prior, oligodendrocytes [4] | 0.652 | 0.65228 | ok |
| shape prior, oligodendrocytes [5] | 0.797 | 0.79658 | ok |
| shape prior, all cells [1] | 0.688 | 0.68822 | ok |
| shape prior, all cells [2] | 0.134 | 0.13444 | ok |
| shape prior, all cells [3] | 0.710 | 0.71040 | ok |
| shape prior, all cells [4] | 0.617 | 0.61656 | ok |
| shape prior, all cells [5] | 0.785 | 0.78513 | ok |
| delta_shape, astrocytes [1] | 0.175 | 0.17540 | ok |
| delta_shape, astrocytes [2] | 0.095 | 0.09493 | ok |
| delta_shape, astrocytes [3] | 0.171 | 0.17122 | ok |
| delta_shape, astrocytes [4] | 0.113 | 0.11280 | ok |
| delta_shape, astrocytes [5] | 0.233 | 0.23290 | ok |
| delta_shape, neurons [1] | 0.273 | 0.27335 | ok |
| delta_shape, neurons [2] | 0.138 | 0.13819 | ok |
| delta_shape, neurons [3] | 0.265 | 0.26520 | ok |
| delta_shape, neurons [4] | 0.179 | 0.17931 | ok |
| delta_shape, neurons [5] | 0.353 | 0.35344 | ok |
| delta_shape, oligodendrocytes [1] | 0.161 | 0.16099 | ok |
| delta_shape, oligodendrocytes [2] | 0.104 | 0.10442 | ok |
| delta_shape, oligodendrocytes [3] | 0.146 | 0.14646 | ok |
| delta_shape, oligodendrocytes [4] | 0.095 | 0.09519 | ok |
| delta_shape, oligodendrocytes [5] | 0.209 | 0.20901 | ok |
| delta_shape, all cells [1] | 0.203 | 0.20269 | ok |
| delta_shape, all cells [2] | 0.122 | 0.12204 | ok |
| delta_shape, all cells [3] | 0.187 | 0.18689 | ok |
| delta_shape, all cells [4] | 0.120 | 0.12033 | ok |
| delta_shape, all cells [5] | 0.269 | 0.26850 | ok |
| delta_spec, astrocytes [1] | 0.492 | 0.49223 | ok |
| delta_spec, astrocytes [2] | 0.248 | 0.24816 | ok |
| delta_spec, astrocytes [3] | 0.494 | 0.49372 | ok |
| delta_spec, astrocytes [4] | 0.296 | 0.29627 | ok |
| delta_spec, astrocytes [5] | 0.694 | 0.69367 | ok |
| delta_spec, neurons [1] | 0.491 | 0.49082 | ok |
| delta_spec, neurons [2] | 0.231 | 0.23115 | ok |
| delta_spec, neurons [3] | 0.495 | 0.49514 | ok |
| delta_spec, neurons [4] | 0.316 | 0.31581 | ok |
| delta_spec, neurons [5] | 0.678 | 0.67779 | ok |
| delta_spec, oligodendrocytes [1] | 0.490 | 0.49011 | ok |
| delta_spec, oligodendrocytes [2] | 0.229 | 0.22894 | ok |
| delta_spec, oligodendrocytes [3] | 0.490 | 0.48990 | ok |
| delta_spec, oligodendrocytes [4] | 0.318 | 0.31849 | ok |
| delta_spec, oligodendrocytes [5] | 0.670 | 0.67036 | ok |
| delta_spec, all cells [1] | 0.491 | 0.49130 | ok |
| delta_spec, all cells [2] | 0.239 | 0.23862 | ok |
| delta_spec, all cells [3] | 0.493 | 0.49321 | ok |
| delta_spec, all cells [4] | 0.308 | 0.30793 | ok |
| delta_spec, all cells [5] | 0.683 | 0.68298 | ok |
| cells [1] | 55,466 | 55466.00 | ok |
| cells [2] | 37,771 | 37771.00 | ok |
| cells [3] | 27,687 | 27687.00 | ok |
| noise ceiling [1] | 0.990 | 0.99047 | ok |
| noise ceiling [2] | 0.927 | 0.92662 | ok |
| noise ceiling [3] | 0.985 | 0.98520 | ok |
| noise ceiling [4] | 0.969 | 0.96932 | ok |
| range covered (%) [1] | 68 | 68.20 | ok |
| range covered (%) [2] | 85 | 84.88 | ok |
| range covered (%) [3] | 59 | 58.93 | ok |
| range covered (%) [4] | 72 | 72.11 | ok |
| model > shuffled (%) [1] | 99.0 | 99.016 | ok |
| model > shuffled (%) [2] | 99.0 | 99.005 | ok |
| model > shuffled (%) [3] | 99.1 | 99.097 | ok |
| model > shuffled (%) [4] | 99.0 | 99.031 | ok |
| model > template (%) [1] | 97.2 | 97.173 | ok |
| model > template (%) [2] | 97.1 | 97.143 | ok |
| model > template (%) [3] | 98.0 | 98.046 | ok |
| model > template (%) [4] | 97.4 | 97.364 | ok |

## The ladder in the text (Results, Methods, Discussion)

| quantity | paper | recomputed | |
|---|---|---|---|
| model, clustered 95% CI [1] | 0.877 | 0.87684 | ok |
| model, clustered 95% CI [2] | 0.903 | 0.90287 | ok |
| model, cell-level 95% CI [1] | 0.8904 | 0.890442 | ok |
| model, cell-level 95% CI [2] | 0.8914 | 0.891401 | ok |
| ratio of the two interval widths | 27 | 27.13 | ok |
| model by fold [1] | 0.887 | 0.88685 | ok |
| model by fold [2] | 0.895 | 0.89496 | ok |
| delta_shape, clustered 95% CI [1] | 0.181 | 0.18055 | ok |
| delta_shape, clustered 95% CI [2] | 0.229 | 0.22929 | ok |
| delta_spec, clustered 95% CI [1] | 0.480 | 0.48040 | ok |
| delta_spec, clustered 95% CI [2] | 0.502 | 0.50170 | ok |
| delta_spec by fold [1] | 0.491 | 0.49128 | ok |
| delta_spec by fold [2] | 0.491 | 0.49132 | ok |
| model > shape prior (% of cells) | 97.9 | 97.898 | ok |
| distance to the noise ceiling | 0.078 | 0.07841 | ok |
| distance to the ceiling by lineage [1] | 0.082 | 0.08178 | ok |
| distance to the ceiling by lineage [2] | 0.049 | 0.04868 | ok |
| distance to the ceiling by lineage [3] | 0.112 | 0.11221 | ok |
| range covered against a ceiling of 1 (%) | 65 | 65.01 | ok |
| per-cell ceiling, median and 5th percentile [1] | 0.995 | 0.99494 | ok |
| per-cell ceiling, median and 5th percentile [2] | 0.854 | 0.85441 | ok |
| ceiling from the mean standard deviations | 0.987 | 0.98693 | ok |
| template above 0.6 and 0.8 (% of cells) [1] | 51.6 | 51.581 | ok |
| template above 0.6 and 0.8 (% of cells) [2] | 17.0 | 17.012 | ok |
| brightfield, mean signed r | -0.249 | -0.24900 | ok |
| brightfield, cells with r < 0 (%) | 76 | 76.26 | ok |
| model, cells with r < 0 (%) | 0.03 | 0.0265 | ok |
| shuffled, mean signed r | 0.342 | 0.34240 | ok |
| delta_spec on the signed scale | 0.548 | 0.54837 | ok |
| largest shift of a rung under Fisher z | 0.050 | 0.05001 | ok |
| delta_spec and delta_shape under Fisher z [1] | 0.480 | 0.48024 | ok |
| delta_spec and delta_shape under Fisher z [2] | 0.205 | 0.20544 | ok |
| GFAP, mean and SD [1] | 0.885 | 0.88513 | ok |
| GFAP, mean and SD [2] | 0.095 | 0.09493 | ok |
| Olig2, mean and SD [1] | 0.873 | 0.87341 | ok |
| Olig2, mean and SD [2] | 0.084 | 0.08370 | ok |
| NeuN, mean and SD [1] | 0.857 | 0.85654 | ok |
| NeuN, mean and SD [2] | 0.098 | 0.09813 | ok |
| largest mean correlation between real maps | 0.79 | 0.7930 | ok |
| the six cells of Fig 4, lowest and highest [1] | 0.654 | 0.65370 | ok |
| the six cells of Fig 4, lowest and highest [2] | 0.955 | 0.95543 | ok |
| the cell of Fig 2, shuffled | 0.295 | 0.29546 | ok |

## Table 4, four scoring regions of the shuffled pairing

| quantity | paper | recomputed | |
|---|---|---|---|
| own masks [1] | 0.891 | 0.89091 | ok |
| own masks [2] | 0.085 | 0.08548 | ok |
| own masks [3] | 0.400 | 0.39961 | ok |
| own masks [4] | 0.235 | 0.23546 | ok |
| own masks [5] | 0.491 | 0.49130 | ok |
| own masks [6] | 0.480 | 0.48040 | ok |
| own masks [7] | 0.502 | 0.50170 | ok |
| own masks [8] | 99.0 | 99.031 | ok |
| mask i [1] | 0.891 | 0.89091 | ok |
| mask i [2] | 0.085 | 0.08548 | ok |
| mask i [3] | 0.441 | 0.44119 | ok |
| mask i [4] | 0.236 | 0.23649 | ok |
| mask i [5] | 0.450 | 0.44972 | ok |
| mask i [6] | 0.436 | 0.43597 | ok |
| mask i [7] | 0.461 | 0.46147 | ok |
| mask i [8] | 98.5 | 98.500 | ok |
| intersection [1] | 0.882 | 0.88192 | ok |
| intersection [2] | 0.097 | 0.09699 | ok |
| intersection [3] | 0.375 | 0.37481 | ok |
| intersection [4] | 0.235 | 0.23512 | ok |
| intersection [5] | 0.507 | 0.50712 | ok |
| intersection [6] | 0.491 | 0.49108 | ok |
| intersection [7] | 0.520 | 0.52039 | ok |
| intersection [8] | 98.5 | 98.459 | ok |
| union [1] | 0.914 | 0.91382 | ok |
| union [2] | 0.069 | 0.06855 | ok |
| union [3] | 0.433 | 0.43316 | ok |
| union [4] | 0.243 | 0.24274 | ok |
| union [5] | 0.481 | 0.48066 | ok |
| union [6] | 0.467 | 0.46730 | ok |
| union [7] | 0.494 | 0.49366 | ok |
| union [8] | 98.9 | 98.941 | ok |
| range of the gap over regions | 0.06 | 0.0574 | ok |
| share of cells in any region and lineage, at least (%) | 97.9 | 97.969 | ok |
| gap by lineage, own masks, lowest and highest [1] | 0.490 | 0.49011 | ok |
| gap by lineage, own masks, lowest and highest [2] | 0.492 | 0.49223 | ok |
| gap by lineage, mask i, lowest and highest [1] | 0.421 | 0.42104 | ok |
| gap by lineage, mask i, lowest and highest [2] | 0.467 | 0.46655 | ok |
| mean pixels of the intersection and the union [1] | 296 | 296.25 | ok |
| mean pixels of the intersection and the union [2] | 548 | 547.68 | ok |

## Metric and blur width

| quantity | paper | recomputed | |
|---|---|---|---|
| shape prior as % of the model, rho and IoU50/75/90 [1] | 77 | 77.25 | ok |
| shape prior as % of the model, rho and IoU50/75/90 [2] | 87 | 86.90 | ok |
| shape prior as % of the model, rho and IoU50/75/90 [3] | 81 | 81.27 | ok |
| shape prior as % of the model, rho and IoU50/75/90 [4] | 72 | 71.58 | ok |
| shuffled, IoU50 | 0.420 | 0.41968 | ok |
| shape prior at sigma 1 and 4 [1] | 0.544 | 0.54388 | ok |
| shape prior at sigma 1 and 4 [2] | 0.748 | 0.74795 | ok |
| rises with every step of sigma (1 = yes) | 1 | 1.00 | ok |
| delta_shape at sigma 1 and 4 [1] | 0.347 | 0.34703 | ok |
| delta_shape at sigma 1 and 4 [2] | 0.143 | 0.14296 | ok |
| cost of the strongest null | 0.06 | 0.0597 | ok |

## Table 5, independent experiments

| quantity | paper | recomputed | |
|---|---|---|---|
| cells | 86,632 | 86632.00 | ok |
| CNTF, cells | 11,266 | 11266.00 | ok |
| CNTF, GFAP and NeuN (model, prior, gap) [1] | 0.828 | 0.82836 | ok |
| CNTF, GFAP and NeuN (model, prior, gap) [2] | 0.729 | 0.72897 | ok |
| CNTF, GFAP and NeuN (model, prior, gap) [3] | +0.099 | 0.09938 | ok |
| CNTF, GFAP and NeuN (model, prior, gap) [4] | 0.680 | 0.68048 | ok |
| CNTF, GFAP and NeuN (model, prior, gap) [5] | 0.781 | 0.78080 | ok |
| CNTF, GFAP and NeuN (model, prior, gap) [6] | -0.100 | -0.10032 | ok |
| LN, cells | 20,801 | 20801.00 | ok |
| LN, GFAP and NeuN (model, prior, gap) [1] | 0.906 | 0.90610 | ok |
| LN, GFAP and NeuN (model, prior, gap) [2] | 0.803 | 0.80326 | ok |
| LN, GFAP and NeuN (model, prior, gap) [3] | +0.103 | 0.10284 | ok |
| LN, GFAP and NeuN (model, prior, gap) [4] | 0.872 | 0.87226 | ok |
| LN, GFAP and NeuN (model, prior, gap) [5] | 0.696 | 0.69632 | ok |
| LN, GFAP and NeuN (model, prior, gap) [6] | +0.176 | 0.17594 | ok |
| MT, cells | 11,151 | 11151.00 | ok |
| MT, GFAP and NeuN (model, prior, gap) [1] | 0.844 | 0.84448 | ok |
| MT, GFAP and NeuN (model, prior, gap) [2] | 0.763 | 0.76294 | ok |
| MT, GFAP and NeuN (model, prior, gap) [3] | +0.082 | 0.08154 | ok |
| MT, GFAP and NeuN (model, prior, gap) [4] | 0.709 | 0.70934 | ok |
| MT, GFAP and NeuN (model, prior, gap) [5] | 0.765 | 0.76476 | ok |
| MT, GFAP and NeuN (model, prior, gap) [6] | -0.055 | -0.05542 | ok |
| NGF, cells | 10,692 | 10692.00 | ok |
| NGF, GFAP and NeuN (model, prior, gap) [1] | 0.858 | 0.85835 | ok |
| NGF, GFAP and NeuN (model, prior, gap) [2] | 0.759 | 0.75926 | ok |
| NGF, GFAP and NeuN (model, prior, gap) [3] | +0.099 | 0.09909 | ok |
| NGF, GFAP and NeuN (model, prior, gap) [4] | 0.676 | 0.67558 | ok |
| NGF, GFAP and NeuN (model, prior, gap) [5] | 0.747 | 0.74672 | ok |
| NGF, GFAP and NeuN (model, prior, gap) [6] | -0.071 | -0.07114 | ok |
| NT-3, cells | 28,504 | 28504.00 | ok |
| NT-3, GFAP and NeuN (model, prior, gap) [1] | 0.916 | 0.91646 | ok |
| NT-3, GFAP and NeuN (model, prior, gap) [2] | 0.773 | 0.77336 | ok |
| NT-3, GFAP and NeuN (model, prior, gap) [3] | +0.143 | 0.14310 | ok |
| NT-3, GFAP and NeuN (model, prior, gap) [4] | 0.893 | 0.89294 | ok |
| NT-3, GFAP and NeuN (model, prior, gap) [5] | 0.689 | 0.68890 | ok |
| NT-3, GFAP and NeuN (model, prior, gap) [6] | +0.204 | 0.20404 | ok |
| NT-4, cells | 4,218 | 4218.00 | ok |
| NT-4, GFAP and NeuN (model, prior, gap) [1] | 0.854 | 0.85358 | ok |
| NT-4, GFAP and NeuN (model, prior, gap) [2] | 0.778 | 0.77802 | ok |
| NT-4, GFAP and NeuN (model, prior, gap) [3] | +0.076 | 0.07556 | ok |
| NT-4, GFAP and NeuN (model, prior, gap) [4] | 0.800 | 0.79955 | ok |
| NT-4, GFAP and NeuN (model, prior, gap) [5] | 0.771 | 0.77130 | ok |
| NT-4, GFAP and NeuN (model, prior, gap) [6] | +0.028 | 0.02826 | ok |
| pooled, GFAP and NeuN (model, prior, gap) [1] | 0.883 | 0.88302 | ok |
| pooled, GFAP and NeuN (model, prior, gap) [2] | 0.772 | 0.77191 | ok |
| pooled, GFAP and NeuN (model, prior, gap) [3] | +0.111 | 0.11110 | ok |
| pooled, GFAP and NeuN (model, prior, gap) [4] | 0.805 | 0.80534 | ok |
| pooled, GFAP and NeuN (model, prior, gap) [5] | 0.724 | 0.72355 | ok |
| pooled, GFAP and NeuN (model, prior, gap) [6] | +0.082 | 0.08179 | ok |

## Independent experiments in the text

| quantity | paper | recomputed | |
|---|---|---|---|
| pooled shuffled null, GFAP and NeuN [1] | 0.506 | 0.50585 | ok |
| pooled shuffled null, GFAP and NeuN [2] | 0.497 | 0.49744 | ok |
| delta_spec, lowest and highest of twelve [1] | 0.14 | 0.1418 | ok |
| delta_spec, lowest and highest of twelve [2] | 0.47 | 0.4686 | ok |
| NeuN delta_spec on CNTF, NGF and MT, lowest and highest [1] | 0.14 | 0.1418 | ok |
| NeuN delta_spec on CNTF, NGF and MT, lowest and highest [2] | 0.18 | 0.1806 | ok |
| NeuN ceilings on CNTF, NGF and MT, sorted [1] | 0.991 | 0.99091 | ok |
| NeuN ceilings on CNTF, NGF and MT, sorted [2] | 0.964 | 0.96362 | ok |
| NeuN ceilings on CNTF, NGF and MT, sorted [3] | 0.919 | 0.91894 | ok |
| NT-4 ceilings, sorted [1] | 0.865 | 0.86494 | ok |
| NT-4 ceilings, sorted [2] | 0.834 | 0.83433 | ok |
| conditions below the prior at sigma 1, 1.5, 2, 2.5, 3 [1] | 0 | 0.00 | ok |
| conditions below the prior at sigma 1, 1.5, 2, 2.5, 3 [2] | 2 | 2.00 | ok |
| conditions below the prior at sigma 1, 1.5, 2, 2.5, 3 [3] | 3 | 3.00 | ok |
| conditions below the prior at sigma 1, 1.5, 2, 2.5, 3 [4] | 4 | 4.00 | ok |
| conditions below the prior at sigma 1, 1.5, 2, 2.5, 3 [5] | 4 | 4.00 | ok |
| widths with the order NT-3, LN, NT-4, MT, NGF, CNTF | 5 | 5.00 | ok |
| median equivalent diameter on the two instruments (px) [1] | 20.7 | 20.653 | ok |
| median equivalent diameter on the two instruments (px) [2] | 20.7 | 20.714 | ok |
| size-matched: CNTF, NGF and MT are the ones below the prior (1 = yes) | 1 | 1.00 | ok |
| size-matched NeuN gap on CNTF, MT, NGF, NT-4 (results/RESULTS.md) [1] | -0.110 | -0.11025 | ok |
| size-matched NeuN gap on CNTF, MT, NGF, NT-4 (results/RESULTS.md) [2] | -0.033 | -0.03341 | ok |
| size-matched NeuN gap on CNTF, MT, NGF, NT-4 (results/RESULTS.md) [3] | -0.057 | -0.05684 | ok |
| size-matched NeuN gap on CNTF, MT, NGF, NT-4 (results/RESULTS.md) [4] | +0.027 | 0.02686 | ok |
| Olig2 on NT-3 and LN: model, prior, gap; gap on training neurons (results/RESULTS.md) [1] | 0.920 | 0.91982 | ok |
| Olig2 on NT-3 and LN: model, prior, gap; gap on training neurons (results/RESULTS.md) [2] | 0.781 | 0.78121 | ok |
| Olig2 on NT-3 and LN: model, prior, gap; gap on training neurons (results/RESULTS.md) [3] | +0.139 | 0.13861 | ok |
| Olig2 on NT-3 and LN: model, prior, gap; gap on training neurons (results/RESULTS.md) [4] | +0.145 | 0.14542 | ok |

## Cell-level statistics, triage and intensity

| quantity | paper | recomputed | |
|---|---|---|---|
| central fraction, r over all cells | 0.976 | 0.97646 | ok |
| central fraction: shuffled null, size component, cell-specific residual [1] | 0.865 | 0.86527 | ok |
| central fraction: shuffled null, size component, cell-specific residual [2] | 0.863 | 0.86295 | ok |
| central fraction: shuffled null, size component, cell-specific residual [3] | 0.109 | 0.10904 | ok |
| central fraction, R2 from brightfield and size | 0.836 | 0.83547 | 0.835 after rounding once; the 84 % beside it stands |
| positivity, r over all cells | 0.800 | 0.79999 | ok |
| positivity: shuffled null, size component, cell-specific residual [1] | 0.432 | 0.43207 | ok |
| positivity: shuffled null, size component, cell-specific residual [2] | 0.444 | 0.44383 | ok |
| positivity: shuffled null, size component, cell-specific residual [3] | 0.278 | 0.27773 | ok |
| positivity, R2 from brightfield and size | 0.364 | 0.36407 | ok |
| positivity, R2 added by the model | 0.288 | 0.28767 | ok |
| top 20% stained: model and baseline capture (%) [1] | 54 | 53.91 | ok |
| top 20% stained: model and baseline capture (%) [2] | 48.9 | 48.923 | ok |
| lift over random, enrichment areas [1] | 2.7 | 2.696 | ok |
| lift over random, enrichment areas [2] | 0.771 | 0.77144 | ok |
| lift over random, enrichment areas [3] | 0.746 | 0.74624 | ok |
| margin over the baseline (points, area) [1] | 5.0 | 4.992 | ok |
| margin over the baseline (points, area) [2] | 0.025 | 0.02520 | ok |
| capture above random, model and baseline [1] | 0.34 | 0.3391 | ok |
| capture above random, model and baseline [2] | 0.29 | 0.2892 | ok |
| neuron positivity, day 1 and day 5, real [1] | 0.53 | 0.5340 | ok |
| neuron positivity, day 1 and day 5, real [2] | 0.84 | 0.8371 | ok |
| neuron positivity, day 1 and day 5, predicted [1] | 0.59 | 0.5919 | ok |
| neuron positivity, day 1 and day 5, predicted [2] | 0.80 | 0.8014 | ok |
| slope of real on predicted: positivity, mean intensity [1] | 0.97 | 0.9703 | ok |
| slope of real on predicted: positivity, mean intensity [2] | 0.92 | 0.9233 | ok |
| slope of predicted on real: positivity, mean intensity [1] | 0.66 | 0.6596 | ok |
| slope of predicted on real: positivity, mean intensity [2] | 0.66 | 0.6632 | ok |
| background SD, predicted and real [1] | 0.042 | 0.04192 | ok |
| background SD, predicted and real [2] | 0.051 | 0.05108 | ok |
| high-frequency energy, predicted and real [1] | 0.0004 | 0.000444 | ok |
| high-frequency energy, predicted and real [2] | 0.0009 | 0.000899 | ok |
| ambiguous in-mask pixels of the false color (%) | 83 | 83.36 | ok |

## Learned baselines, seeds and ablations

| quantity | paper | recomputed | |
|---|---|---|---|
| own-channel model, mean and SD of three runs [1] | 0.891 | 0.89023 | 0.890 is the mean of three runs; 0.891 is the main model |
| own-channel model, mean and SD of three runs [2] | 0.001 | 0.00098 | ok |
| own-channel model over three seeds [1] | 0.8902 | 0.890229 | ok |
| own-channel model over three seeds [2] | 0.0010 | 0.000976 | ok |
| all-channel control over three seeds [1] | 0.8915 | 0.891519 | ok |
| all-channel control over three seeds [2] | 0.0003 | 0.000316 | ok |
| regression over three runs [1] | 0.887 | 0.88732 | ok |
| regression over three runs [2] | 0.001 | 0.00053 | ok |
| pix2pix over three runs [1] | 0.878 | 0.87838 | ok |
| pix2pix over three runs [2] | 0.005 | 0.00553 | 0.006 after rounding once |
| delta_spec: model, regression, pix2pix [1] | 0.491 | 0.49130 | ok |
| delta_spec: model, regression, pix2pix [2] | 0.488 | 0.48771 | ok |
| delta_spec: model, regression, pix2pix [3] | 0.481 | 0.48087 | ok |
| spread of the three methods, delta_spec and rho [1] | 0.010 | 0.01043 | ok |
| spread of the three methods, delta_spec and rho [2] | 0.015 | 0.01505 | ok |
| marker-identity agreement, Cohen's kappa | 0.11 | 0.1129 | ok |
| loss sweep, lowest and highest [1] | 0.869 | 0.86875 | ok |
| loss sweep, lowest and highest [2] | 0.876 | 0.87652 | 0.877 after rounding once |
| no brightfield z-score; all-channel (results/RESULTS.md) [1] | 0.7752 | 0.775156 | ok |
| no brightfield z-score; all-channel (results/RESULTS.md) [2] | 0.8790 | 0.879021 | ok |
| temporal transfer: cells, transfer, main model (results/RESULTS.md) [1] | 43,373 | 43373.00 | ok |
| temporal transfer: cells, transfer, main model (results/RESULTS.md) [2] | 0.897 | 0.89732 | ok |
| temporal transfer: cells, transfer, main model (results/RESULTS.md) [3] | 0.909 | 0.90871 | ok |

## Data of Ounkomol et al.

| quantity | paper | recomputed | |
|---|---|---|---|
| ordered pairs and templates [1] | 56 | 56.00 | ok |
| ordered pairs and templates [2] | 8 | 8.00 | ok |
| shuffled and template, |r| [1] | 0.037 | 0.03694 | ok |
| shuffled and template, |r| [2] | 0.087 | 0.08699 | ok |
| shuffled and template, signed r [1] | 0.036 | 0.03624 | ok |
| shuffled and template, signed r [2] | 0.087 | 0.08699 | ok |
