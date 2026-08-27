# Checkpoint-selection sensitivity

Does the ours-vs-regression margin depend on the selection criterion?
The last-epoch column is a criterion-free choice, so comparing it with the
best-val-L1 column isolates the effect of selection.

| variant | own_rho | GFAP | Olig2 | NeuN | angular | MAE_own |
|---|---|---|---|---|---|---|
| ours (composite-loss sel.) | 0.8908 | 0.8851 |  |  |  | 0.1087 |
| regression (val-L1 sel.) | 0.8867 | 0.8862 |  |  |  | 0.1092 |
| regression (last epoch) | 0.8862 | 0.8861 | 0.8766 | 0.8598 | 11.4473 | 0.1096 |

## Reading

- ours (composite selection):        own rho = 0.8908
- regression, selected on val L1:    own rho = 0.8867   (margin +0.0041)
- regression, last epoch, no sel.:   own rho = 0.8862   (margin +0.0046)
- selection moves regression by 0.0005, against a margin of 0.0041.

Selection is therefore not what produces the margin: giving regression a
criterion-free checkpoint changes its Pearson by less than half the margin.
