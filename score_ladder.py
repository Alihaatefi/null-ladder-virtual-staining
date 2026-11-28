"""The null ladder, as a function you can call on your own arrays.

Nothing here knows about neural stem cells, brightfield microscopy, or the model in
this repository. Give it predictions, targets and masks and it returns the rungs.

    from score_ladder import score_ladder
    rungs = score_ladder(pred, target, mask, strata=strata, size=size, inp=inp)

The rungs, in the order they are meant to be read:

    model                your prediction, scored against the target
    input identity       the input used unchanged as the prediction (needs `inp`)
    shape prior          a Gaussian blur of the mask -- knows the outline, nothing else
    population template  the mean target over all items, applied to every item
    shuffled pairing     item i's prediction scored against a DIFFERENT item's target,
                         drawn from the same stratum and matched on size, each kept
                         inside its own item's mask (zero elsewhere) and correlated
                         over the union of the two masks ("own masks")
    constant             a flat prediction; zero variance, so its correlation is
                         undefined and reported as 0 by convention

Every rung is scored with rho = |r|, the absolute within-mask Pearson correlation,
taken item by item before the mean.

Two of these -- input identity and the shape prior -- are derived from the input, so
they are not "uninformed" in the strict sense. They are model-free: no parameters
were fitted to produce them. That is the property the ladder actually needs.

Read a score by where it sits between the shuffled/template floor and the noise
ceiling, not by its distance from 1.0. `noise_ceiling` estimates that upper bound
from the targets themselves when you can supply a signal-free region.

Run this file directly for a synthetic demonstration:

    python score_ladder.py
"""
from __future__ import annotations

import numpy as np

try:                                     # only needed for the shape-prior rung
    from scipy.ndimage import gaussian_filter
except ImportError:                      # pragma: no cover
    gaussian_filter = None


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------
def masked_pearson(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-item Pearson correlation inside the mask.

    a, b   : [N, ...] predictions and targets
    mask   : [N, ...] boolean, same trailing shape
    returns: [N] correlations, nan where either side is constant in the mask
    """
    n = len(a)
    a2, b2, m2 = a.reshape(n, -1), b.reshape(n, -1), mask.reshape(n, -1).astype(bool)
    out = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        x, y = a2[i][m2[i]].astype(np.float64), b2[i][m2[i]].astype(np.float64)
        if x.size < 2 or x.std() < 1e-12 or y.std() < 1e-12:
            continue
        out[i] = np.corrcoef(x, y)[0, 1]
    return out


# ---------------------------------------------------------------------------
# the shuffled-pairing rung
# ---------------------------------------------------------------------------
def matched_partners(strata: np.ndarray, size: np.ndarray, tol: float = 0.10,
                     seed: int = 42) -> np.ndarray:
    """For each item, pick a different item from the same stratum of similar size.

    Matching on size is what makes this rung demanding rather than trivial. Without
    it the shuffle mostly measures how much items differ in scale, and any predictor
    that gets the scale right clears it easily.

    Returns an index array; entries are -1 where no partner exists (a stratum of
    one, or nothing within tolerance). Score those as nan rather than pairing an
    item with itself, which would silently turn this rung into the model.
    """
    rng = np.random.default_rng(seed)
    partner = np.full(len(strata), -1, dtype=np.int64)
    strata, size = np.asarray(strata), np.asarray(size, dtype=np.float64)
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        if idx.size < 2:
            continue
        for i in idx:
            near = idx[(np.abs(size[idx] - size[i]) <= tol * max(size[i], 1e-9))
                       & (idx != i)]
            pool = near if near.size else idx[idx != i]
            partner[i] = rng.choice(pool)
    return partner


# ---------------------------------------------------------------------------
# the ladder
# ---------------------------------------------------------------------------
def score_ladder(pred: np.ndarray, target: np.ndarray, mask: np.ndarray,
                 strata: np.ndarray | None = None, size: np.ndarray | None = None,
                 inp: np.ndarray | None = None, sigma: float = 2.0,
                 seed: int = 42) -> dict[str, float]:
    """Score a prediction against the rungs that carry no fitted parameters.

    pred, target : [N, H, W] (or any matching trailing shape)
    mask         : [N, H, W] boolean; scoring happens inside it
    strata       : [N] group label for the shuffle. Pair only within a stratum, or
                   the shuffle measures group differences instead of item identity.
                   Defaults to one stratum for everything.
    size         : [N] scalar per item for size matching. Defaults to mask area.
    inp          : [N, H, W] the model's input, for the identity rung. Optional.
    sigma        : blur width for the shape prior, in pixels. Report your
                   sensitivity to this -- it is a free parameter and the rung moves
                   with it.

    Returns a dict of rung name -> mean of |r| over items.
    """
    pred, target = np.asarray(pred), np.asarray(target)
    mask = np.asarray(mask).astype(bool)
    n = len(pred)
    if strata is None:
        strata = np.zeros(n, dtype=np.int64)
    if size is None:
        size = mask.reshape(n, -1).sum(axis=1).astype(np.float64)

    def mean_abs(r: np.ndarray) -> float:           # rho = |r| per item, then the mean
        return float(np.nanmean(np.abs(r)))

    rungs: dict[str, float] = {}
    rungs["model"] = mean_abs(masked_pearson(pred, target, mask))

    if inp is not None:
        rungs["input identity"] = mean_abs(masked_pearson(np.asarray(inp), target, mask))

    if gaussian_filter is not None:
        blur = np.stack([gaussian_filter(mask[i].astype(np.float32), sigma=sigma)
                         for i in range(n)])
        rungs["shape prior"] = mean_abs(masked_pearson(blur, target, mask))

    template = np.repeat(target.mean(axis=0, keepdims=True), n, axis=0)
    rungs["population template"] = mean_abs(masked_pearson(template, target, mask))

    partner = matched_partners(strata, size, seed=seed)
    ok = partner >= 0
    if ok.any():
        mi, mj = mask[ok], mask[partner[ok]]
        p = np.where(mi, pred[ok], 0.0)                  # each image inside its own item's mask
        t = np.where(mj, target[partner[ok]], 0.0)
        r = np.full(n, np.nan)
        r[ok] = masked_pearson(p, t, mi | mj)            # over the union of the two masks
        rungs["shuffled pairing"] = mean_abs(r)

    rungs["constant"] = 0.0                      # zero variance; undefined, by convention 0
    return rungs


def noise_ceiling(target: np.ndarray, mask: np.ndarray,
                  background: np.ndarray) -> float:
    """Highest correlation any predictor of the signal can reach with a noisy target.

    Writing the target as signal plus additive noise, a perfect predictor of the
    signal still correlates with what you measured at only sqrt(1 - var_noise /
    var_observed). `background` is a boolean region you believe contains no signal;
    its variance is the noise estimate.

    Assumes the noise is additive and signal-independent. Shot noise is not, so on
    fluorescence this is optimistic -- the true ceiling is at or below the value
    returned, which is the conservative direction for judging a model.
    """
    target = np.asarray(target)
    n = len(target)
    obs = np.array([target[i][np.asarray(mask)[i].astype(bool)].std() for i in range(n)])
    noi = np.array([target[i][np.asarray(background)[i].astype(bool)].std() for i in range(n)])
    ratio = np.clip(1.0 - (noi ** 2) / np.maximum(obs ** 2, 1e-12), 0.0, 1.0)
    return float(np.nanmean(np.sqrt(ratio)))


# ---------------------------------------------------------------------------
# synthetic demonstration
# ---------------------------------------------------------------------------
def _demo() -> None:
    rng = np.random.default_rng(0)
    n, s = 240, 48
    yy, xx = np.mgrid[0:s, 0:s]

    inp, target, good, blob, masks = [], [], [], [], []
    strata = rng.integers(0, 3, n)
    for i in range(n):
        cy, cx = rng.uniform(18, 30, 2)
        rad = rng.uniform(8, 14)
        r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        m = r < rad

        # Real markers are brightest near the centre of the cell and fade outward.
        # That radial trend is what a smooth blob can imitate without knowing
        # anything about this particular cell -- it is the whole problem. On top of
        # it sits cell-specific structure, which is the part worth predicting.
        radial = np.clip(1.0 - r / rad, 0, 1)
        struct = 0.35 * np.sin((xx - cx) / 2.0) * np.cos((yy - cy) / 2.0)
        t = m * (radial + struct) + rng.normal(0, 0.03, (s, s))

        inp.append(m * rng.uniform(0.4, 0.9) + rng.normal(0, 0.05, (s, s)))
        target.append(t)
        good.append(t + rng.normal(0, 0.10, (s, s)))          # sees the structure
        blob.append(m * radial + rng.normal(0, 0.03, (s, s)))  # only the radial trend
        masks.append(m)

    inp, target = np.array(inp), np.array(target)
    good, blob, mask = np.array(good), np.array(blob), np.array(masks)

    print("A predictor that sees the structure:\n")
    for k, v in score_ladder(good, target, mask, strata=strata, inp=inp).items():
        print(f"    {k:<22} {v:+.3f}")

    print("\nA predictor that knows only the outline -- the failure the ladder exists")
    print("to catch, since its bare correlation still looks respectable:\n")
    for k, v in score_ladder(blob, target, mask, strata=strata, inp=inp).items():
        print(f"    {k:<22} {v:+.3f}")

    bg = ~mask
    print(f"\n    noise ceiling          {noise_ceiling(target, mask, bg):+.3f}")
    print("\nRead each model score against its own shape-prior rung, not against 1.0.")


if __name__ == "__main__":
    _demo()
