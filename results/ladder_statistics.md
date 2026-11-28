# Statistical treatment of the ladder

n = 120,924 cells in 18 strata (replicate x lineage x time point).
Computed from the frozen per-cell table; no inference. The score of a cell is rho = |r|, the absolute
within-mask Pearson correlation, taken per cell before any average; the table keeps the signed r.

## 1. The ladder over all cells

| rung | mean | SD | median [Q1, Q3] | Fisher-z mean | signed mean | cells with r < 0 |
|---|---|---|---|---|---|---|
| model | 0.8909 | 0.0855 | 0.9125 [0.8579, 0.9491] | 0.9161 | +0.8908 | 0.0% |
| shape prior | 0.6882 | 0.1344 | 0.7104 [0.6166, 0.7851] | 0.7106 | +0.6881 | 0.0% |
| population template | 0.5725 | 0.2286 | 0.6098 [0.4209, 0.7539] | 0.6225 | +0.5654 | 2.8% |
| shuffled pairing (own masks) | 0.3996 | 0.2355 | 0.3920 [0.2028, 0.5828] | 0.4358 | +0.3424 | 15.2% |
| brightfield identity | 0.3520 | 0.2035 | 0.3482 [0.1832, 0.5095] | 0.3722 | -0.2490 | 76.3% |
| constant | 0.0000 | 0.0000 | 0.0000 [0.0000, 0.0000] | 0.0000 | +0.0000 | 0.0% |

The constant predictor has zero variance, so its r is undefined and is set to 0.

## 2. By lineage (mean +- SD; median [Q1, Q3])

| rung | astrocytes | neurons | oligodendrocytes |
|---|---|---|---|
| model | 0.909 +- 0.086; 0.937 [0.882, 0.966] | 0.878 +- 0.078; 0.896 [0.849, 0.928] | 0.873 +- 0.089; 0.896 [0.838, 0.934] |
| shape prior | 0.733 +- 0.108; 0.749 [0.676, 0.809] | 0.605 +- 0.141; 0.624 [0.529, 0.702] | 0.712 +- 0.121; 0.733 [0.652, 0.797] |
| population template | 0.578 +- 0.241; 0.617 [0.411, 0.773] | 0.593 +- 0.208; 0.628 [0.465, 0.755] | 0.534 +- 0.226; 0.570 [0.379, 0.713] |
| shuffled pairing (own masks) | 0.416 +- 0.246; 0.408 [0.210, 0.612] | 0.387 +- 0.226; 0.380 [0.198, 0.562] | 0.383 +- 0.224; 0.378 [0.196, 0.556] |
| brightfield identity | 0.324 +- 0.206; 0.304 [0.150, 0.477] | 0.359 +- 0.191; 0.362 [0.210, 0.501] | 0.399 +- 0.207; 0.417 [0.232, 0.565] |

## 3. The two gaps

The gap to the most demanding floor, the shape prior, leads; the gap to the shuffled pairing asks a
different question, whether a prediction belongs to its own cell.

| gap | mean | Fisher z | clustered 95% CI | cells where the model is higher | median paired difference [IQR] |
|---|---|---|---|---|---|
| Delta_shape (model - shape prior) | +0.2027 | +0.2054 | [+0.1806, +0.2293] | 97.9% | +0.1869 [+0.1203, +0.2685] |
| Delta_spec (model - shuffled, own masks) | +0.4913 | +0.4802 | [+0.4804, +0.5017] | 99.0% | +0.4932 [+0.3079, +0.6830] |

## 4. Scoring region of the shuffled pairing

| region | shuffled mean | Delta_spec |
|---|---|---|
| own masks (used): pred_i inside M_i, real_j inside M_j, over the union of the two masks | 0.3996 | +0.4913 |
| both maps inside M_i | 0.4412 | +0.4497 |

## 5. Clustered uncertainty

Resampling the 18 strata with replacement, rather than the cells, respects the dependence between
sibling cells of one dish. 95% interval of the own-marker score:

| quantity | point | clustered 95% CI |
|---|---|---|
| own-marker rho | 0.8909 | [0.8768, 0.9029] |
