# Shape-prior sensitivity to the blur sigma

n = 120,924 in-distribution test cells, both folds. The rung is the
Gaussian-blurred binary brightfield mask scored within that mask against the
real own-marker map, exactly as in `null_ladder.py`. No model inference.

| sigma (px) | shape-prior rho | model - prior |
|---|---|---|
| 1.0 | 0.544 | +0.347 |
| 1.5 | 0.632 | +0.259 |
| 2.0  **(reported)** | 0.688 | +0.203 |
| 2.5 | 0.721 | +0.170 |
| 3.0 | 0.738 | +0.153 |
| 4.0 | 0.748 | +0.143 |

## Reading

Across sigma from 1.0 to 4.0 px the rung moves between 0.544 and 0.748, a range of 0.204.
At the reported sigma = 2 it is 0.688, which reproduces the frozen 0.688.
The model-minus-prior gap therefore ranges from +0.143 to +0.347, and stays positive throughout,
so the in-distribution conclusion that the model clears the shape prior does
not depend on the choice of sigma.

Note that sigma = 2 is not the choice that flatters the model: the rung is
not the lowest in this range, so the
reported gap is not obtained by picking a weak blur.
