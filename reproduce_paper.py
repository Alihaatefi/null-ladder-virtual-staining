"""Recompute every number of the paper from the released per-cell tables.

No images, no network and no GPU: the script reads `data/` and prints, for each value in the
text, the tables and the S1 Appendix, the value as printed, the value recomputed here and
whether they agree at the printed precision. The exit code is 1 if one differs without a stated reason.

    python reproduce_paper.py            all checks (about a minute)
    python reproduce_paper.py --write    also write results/reproduction.md

The tables hold the signed within-mask correlation r. The score of the paper is rho = |r|,
taken cell by cell before any average. `analyses/` holds the scripts that made the tables.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.preprocessing import PolynomialFeatures

DATA = Path(__file__).resolve().parent / "data"
SEED, N_BOOT = 42, 2000
LINEAGE = {"a": "astrocytes", "n": "neurons", "o": "oligodendrocytes"}
OWN = {"a": "gfap", "n": "neun", "o": "olig2"}
MARKERS = ("gfap", "olig2", "neun")
RUNGS = {"model": "pearson_own_matched", "shuffled": "pearson_own_shuffled", "template": "pearson_population_template",
         "brightfield": "pearson_bf_identity", "shape prior": "pearson_mask_prior"}
INDUCERS = {"cntf": "CNTF", "ln": "LN", "mt": "MT", "ngf": "NGF", "nt3": "NT-3", "nt4": "NT-4"}
BF = ["bf_mean", "bf_std", "bf_p5", "bf_p25", "bf_p50", "bf_p75", "bf_p95"]

# Values the submitted text prints differently in the last digit, and why. They are listed, not hidden.
KNOWN = {
    "central fraction, R2 from brightfield and size": "0.835 after rounding once; the 84 % beside it stands",
    "own-channel model, mean and SD of three runs [1]": "0.890 is the mean of three runs; 0.891 is the main model",
    "pix2pix over three runs [2]": "0.006 after rounding once",
    "loss sweep, lowest and highest [2]": "0.877 after rounding once",
}
results: list[tuple[str, str, str, str, str]] = []
section = ""


def check(what: str, printed: str, value: float) -> None:
    """Compare a recomputed value with the text of the paper at the precision it is printed with."""
    text = printed.replace(",", "").rstrip("%")
    decimals = len(text.split(".")[1]) if "." in text else 0
    got = f"{value:.{decimals}f}"
    verdict = "ok" if float(got) == float(text) else KNOWN.get(what, "DIFFERS")
    results.append((section, what, printed, f"{value:.{decimals + 2}f}", verdict))


def check_bound(what: str, printed: str, value: float) -> None:
    """For a value the paper gives as a lower bound ("at least")."""
    results.append((section, what, printed, f"{value:.3f}", "ok" if value >= float(printed) else "DIFFERS"))


def checks(what: str, printed: str, values) -> None:
    for i, (p, v) in enumerate(zip(printed.split(), values, strict=True)):
        check(f"{what} [{i + 1}]", p, float(v))


def spread(v: np.ndarray) -> list[float]:
    v = np.asarray(v, dtype=float)
    return [np.nanmean(v), np.nanstd(v, ddof=1), *np.nanpercentile(v, [50, 25, 75])]


def corr(a, b) -> float:
    return float(np.corrcoef(np.asarray(a, float), np.asarray(b, float))[0, 1])


def fisher(v) -> float:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(np.tanh(np.arctanh(np.clip(v, -0.999999, 0.999999)).mean()))


def clustered_ci(d: pd.DataFrame, a: np.ndarray, b: np.ndarray | None = None) -> list[float]:
    """95 % interval of mean(a) [- mean(b)], resampling the replicate x lineage x time strata."""
    g = pd.DataFrame({"s": d["stratum"], "a": a, "b": 0.0 if b is None else b}).groupby("s", sort=False)
    total, count = g[["a", "b"]].sum().to_numpy(), g[["a", "b"]].count().to_numpy()
    idx = np.random.default_rng(SEED).integers(0, len(total), size=(N_BOOT, len(total)))
    mean = total[idx].sum(1) / count[idx].sum(1)
    return list(np.percentile(mean[:, 0] - mean[:, 1], [2.5, 97.5]))


def within_stratum_r(pred, real, strata) -> float:
    d = pd.DataFrame({"p": np.asarray(pred, float), "r": np.asarray(real, float), "s": np.asarray(strata)}).dropna()
    parts = [(corr(g["p"], g["r"]), len(g)) for _, g in d.groupby("s")]
    return float(np.average([r for r, _ in parts], weights=[n for _, n in parts]))


def shuffle_within_stratum(d: pd.DataFrame, column: str) -> np.ndarray:
    """The value of another cell of the same lineage and time, not matched on size; per fold."""
    out = np.full(len(d), np.nan)
    for _, rows in d.groupby("fold").indices.items():
        rows = np.sort(rows)
        strata, rng = d["group"].to_numpy()[rows], np.random.default_rng(SEED)
        partner = np.arange(len(rows))
        for s in np.unique(strata):
            perm = rng.permutation(np.flatnonzero(strata == s))
            partner[perm] = np.roll(perm, -1)
        out[rows] = d[column].to_numpy()[rows][partner]
    return out


def brightfield_design(d: pd.DataFrame, ref: pd.DataFrame) -> np.ndarray:
    """Cubic in cell size plus seven brightfield statistics, standardized on `ref`."""
    z = lambda c: (d[c].to_numpy(float) - ref[c].to_numpy(float).mean(0)) / (ref[c].to_numpy(float).std(0) + 1e-8)  # noqa: E731
    return np.hstack([PolynomialFeatures(3, include_bias=False).fit_transform(z(["mask_area"])), z(BF)])


def crossfit(d: pd.DataFrame, target: str, extra: str | None = None) -> np.ndarray:
    """Predict `target` with a linear model fitted on the other replicate."""
    y, out = d[target].to_numpy(float), np.empty(len(d))
    for held in (1, 2):
        te = d["sample"].to_numpy() == held
        x_tr, x_te = brightfield_design(d[~te], d[~te]), brightfield_design(d[te], d[~te])
        if extra:
            x_tr = np.column_stack([x_tr, d.loc[~te, extra]])
            x_te = np.column_stack([x_te, d.loc[te, extra]])
        out[te] = LinearRegression().fit(x_tr, y[~te]).predict(x_te)
    return out


def r_squared(y, fit) -> float:
    y = np.asarray(y, float)
    return 1 - float(((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def enrichment(score, high) -> tuple[float, float]:
    """(share of high expressers in the top 20 % of cells, area under the enrichment curve)."""
    got = np.cumsum(high[np.argsort(-np.asarray(score, float))]) / high.sum()
    frac = np.arange(1, len(got) + 1) / len(got)
    return float(got[round(0.20 * len(got)) - 1]), float(np.trapezoid(got, frac))


def load() -> pd.DataFrame:
    d = pd.read_pickle(DATA / "ladder_scores.pkl.gz")
    d = d.merge(pd.read_csv(DATA / "percell" / "cells.csv.gz"), on="cell_key", validate="one_to_one")
    pred = pd.concat([pd.read_pickle(DATA / f"predictions_fold{f}.pkl.gz") for f in (0, 1)])
    d = d.merge(pred[["cell_key"] + [f"pearson_{m}" for m in MARKERS]], on="cell_key", validate="one_to_one")
    d["group"] = d["class"].astype(str) + "_" + d["time_label"].astype(str)
    d["stratum"] = d["sample"].astype(str) + "|" + d["group"]
    d["ceiling"] = np.sqrt(np.clip(1 - d["s_bg"] ** 2 / d["s_obs"] ** 2, 0, 1))
    return d


# --------------------------------------------------------------------------------------------

def dataset(d: pd.DataFrame) -> None:
    global section
    section = "Data (Methods; Table A in S1 Appendix)"
    check("cells", "120,924", len(d))
    checks("cells per replicate", "60,537 60,387", [(d["sample"] == s).sum() for s in (1, 2)])
    check("cells failing mask quality control", "1,783", (~d["mask_ok"].astype(bool)).sum())
    table = {"a_12h": "4,497 5,772", "a_1d": "11,838 11,521", "a_2d": "11,979 9,859", "n_1d": "4,508 6,516",
             "n_3d": "9,807 8,105", "n_5d": "4,097 4,738", "o_1d": "2,557 2,951", "o_2d": "4,313 5,165", "o_3d": "6,941 5,760"}
    for g, printed in table.items():
        checks(f"cells in {g}", printed, [((d["group"] == g) & (d["sample"] == s)).sum() for s in (1, 2)])


def ladder(d: pd.DataFrame) -> None:
    global section
    section = "Table 3, the ladder by lineage (mean, SD, median, Q1, Q3)"
    rho = {k: d[c].abs().to_numpy() for k, c in RUNGS.items()}
    sel = {"a": d["class"] == "a", "n": d["class"] == "n", "o": d["class"] == "o", "all": np.ones(len(d), bool)}
    printed = {
        "model": ("0.909 0.086 0.937 0.882 0.966", "0.878 0.078 0.896 0.849 0.928", "0.873 0.089 0.896 0.838 0.934", "0.891 0.085 0.913 0.858 0.949"),
        "shuffled": ("0.416 0.246 0.408 0.210 0.612", "0.387 0.226 0.380 0.198 0.562", "0.383 0.224 0.378 0.196 0.556", "0.400 0.235 0.392 0.203 0.583"),
        "template": ("0.578 0.241 0.617 0.411 0.773", "0.593 0.208 0.628 0.465 0.755", "0.534 0.226 0.570 0.379 0.713", "0.572 0.229 0.610 0.421 0.754"),
        "brightfield": ("0.324 0.206 0.304 0.150 0.477", "0.359 0.191 0.362 0.210 0.501", "0.399 0.207 0.417 0.232 0.565", "0.352 0.203 0.348 0.183 0.510"),
        "shape prior": ("0.733 0.108 0.749 0.676 0.809", "0.605 0.141 0.624 0.529 0.702", "0.712 0.121 0.733 0.652 0.797", "0.688 0.134 0.710 0.617 0.785"),
        "delta_shape": ("0.175 0.095 0.171 0.113 0.233", "0.273 0.138 0.265 0.179 0.353", "0.161 0.104 0.146 0.095 0.209", "0.203 0.122 0.187 0.120 0.269"),
        "delta_spec": ("0.492 0.248 0.494 0.296 0.694", "0.491 0.231 0.495 0.316 0.678", "0.490 0.229 0.490 0.318 0.670", "0.491 0.239 0.493 0.308 0.683")}
    gap = {"delta_shape": rho["model"] - rho["shape prior"], "delta_spec": rho["model"] - rho["shuffled"]}
    for name, columns in printed.items():
        for (k, m), text in zip(sel.items(), columns, strict=True):
            checks(f"{name}, {LINEAGE.get(k, 'all cells')}", text, spread({**rho, **gap}[name][m]))
    checks("cells", "55,466 37,771 27,687", [sel[k].sum() for k in LINEAGE])
    ceiling = {k: d.loc[m, "ceiling"].mean() for k, m in sel.items()}
    checks("noise ceiling", "0.990 0.927 0.985 0.969", ceiling.values())
    prior, model = ({k: np.nanmean(rho[r][m]) for k, m in sel.items()} for r in ("shape prior", "model"))
    checks("range covered (%)", "68 85 59 72", [100 * (model[k] - prior[k]) / (ceiling[k] - prior[k]) for k in sel])
    checks("model > shuffled (%)", "99.0 99.0 99.1 99.0", [100 * (gap["delta_spec"][m] > 0).mean() for m in sel.values()])
    checks("model > template (%)", "97.2 97.1 98.0 97.4",
           [100 * (rho["model"] > rho["template"])[m].mean() for m in sel.values()])

    section = "The ladder in the text (Results, Methods, Discussion)"
    ci = clustered_ci(d, rho["model"])
    checks("model, clustered 95% CI", "0.877 0.903", ci)
    rng = np.random.default_rng(SEED)
    boot = [np.nanmean(rho["model"][rng.integers(0, len(d), len(d))]) for _ in range(N_BOOT)]
    cell_ci = np.percentile(boot, [2.5, 97.5])
    checks("model, cell-level 95% CI", "0.8904 0.8914", cell_ci)
    check("ratio of the two interval widths", "27", (ci[1] - ci[0]) / (cell_ci[1] - cell_ci[0]))
    checks("model by fold", "0.887 0.895", [np.nanmean(rho["model"][d["fold"] == f]) for f in (0, 1)])
    checks("delta_shape, clustered 95% CI", "0.181 0.229", clustered_ci(d, rho["model"], rho["shape prior"]))
    checks("delta_spec, clustered 95% CI", "0.480 0.502", clustered_ci(d, rho["model"], rho["shuffled"]))
    checks("delta_spec by fold", "0.491 0.491", [np.nanmean(gap["delta_spec"][d["fold"] == f]) for f in (0, 1)])
    check("model > shape prior (% of cells)", "97.9", 100 * (gap["delta_shape"] > 0).mean())
    check("distance to the noise ceiling", "0.078", ceiling["all"] - model["all"])
    checks("distance to the ceiling by lineage", "0.082 0.049 0.112",
           [ceiling[k] - model[k] for k in LINEAGE])
    check("range covered against a ceiling of 1 (%)", "65", 100 * (model["all"] - prior["all"]) / (1 - prior["all"]))
    checks("per-cell ceiling, median and 5th percentile", "0.995 0.854", np.percentile(d["ceiling"], [50, 5]))
    check("ceiling from the mean standard deviations", "0.987", np.sqrt(1 - d["s_bg"].mean() ** 2 / d["s_obs"].mean() ** 2))
    checks("template above 0.6 and 0.8 (% of cells)", "51.6 17.0", [100 * (rho["template"] > t).mean() for t in (0.6, 0.8)])
    r = {k: d[c].to_numpy() for k, c in RUNGS.items()}
    check("brightfield, mean signed r", "-0.249", np.nanmean(r["brightfield"]))
    check("brightfield, cells with r < 0 (%)", "76", 100 * np.nanmean(r["brightfield"] < 0))
    check("model, cells with r < 0 (%)", "0.03", 100 * np.nanmean(r["model"] < 0))
    check("shuffled, mean signed r", "0.342", np.nanmean(r["shuffled"]))
    check("delta_spec on the signed scale", "0.548", np.nanmean(r["model"]) - np.nanmean(r["shuffled"]))
    shift = [abs(fisher(v) - np.nanmean(v)) for v in rho.values()]
    check("largest shift of a rung under Fisher z", "0.050", max(shift))
    checks("delta_spec and delta_shape under Fisher z", "0.480 0.205",
           [fisher(rho["model"]) - fisher(rho[k]) for k in ("shuffled", "shape prior")])
    checks("GFAP, mean and SD", "0.885 0.095", spread(d["pearson_gfap"].abs())[:2])
    checks("Olig2, mean and SD", "0.873 0.084", spread(d["pearson_olig2"].abs())[:2])
    checks("NeuN, mean and SD", "0.857 0.098", spread(d["pearson_neun"].abs())[:2])
    pairs = [("a", "real_gfap_olig2"), ("n", "real_olig2_neun")]
    check("largest mean correlation between real maps", "0.79",
          np.concatenate([d.loc[d["class"] == k, c].to_numpy() for k, c in pairs]).mean())
    cell = d.set_index("cell_key")
    six = ["a_12h_2_9819", "a_1d_2_7184", "n_3d_2_13837", "n_5d_2_3713", "o_1d_2_1387", "o_2d_2_9274"]
    shown = cell.loc[six, "pearson_own_matched"].abs()
    checks("the six cells of Fig 4, lowest and highest", "0.654 0.955", [shown.min(), shown.max()])
    check("the cell of Fig 2, shuffled", "0.295", abs(cell.loc[shown.idxmin(), "pearson_own_shuffled"]))


def regions(d: pd.DataFrame) -> None:
    global section
    section = "Table 4, four scoring regions of the shuffled pairing"
    pairs = {"own masks": ("pearson_own_matched", "pearson_own_shuffled", "0.891 0.085 0.400 0.235 0.491 0.480 0.502 99.0"),
             "mask i": ("pearson_own_matched", "pearson_own_shuffled_mask_i", "0.891 0.085 0.441 0.236 0.450 0.436 0.461 98.5"),
             "intersection": ("matched_inter", "shuffled_inter", "0.882 0.097 0.375 0.235 0.507 0.491 0.520 98.5"),
             "union": ("matched_union", "shuffled_union", "0.914 0.069 0.433 0.243 0.481 0.467 0.494 98.9")}
    gap, wins, by_lineage = {}, [], {}
    for name, (m, s, printed) in pairs.items():
        a, b = d[m].abs().to_numpy(), d[s].abs().to_numpy()
        gap[name] = np.nanmean(a) - np.nanmean(b)
        checks(name, printed, [*spread(a)[:2], *spread(b)[:2], gap[name], *clustered_ci(d, a, b), 100 * (a > b).mean()])
        by_lineage[name] = [np.nanmean((a - b)[d["class"] == k]) for k in LINEAGE]
        wins += [100 * (a > b)[d["class"] == k].mean() for k in LINEAGE]
    check("range of the gap over regions", "0.06", max(gap.values()) - min(gap.values()))
    check_bound("share of cells in any region and lineage, at least (%)", "97.9", min(wins))
    checks("gap by lineage, own masks, lowest and highest", "0.490 0.492", [min(by_lineage["own masks"]), max(by_lineage["own masks"])])
    checks("gap by lineage, mask i, lowest and highest", "0.421 0.467", [min(by_lineage["mask i"]), max(by_lineage["mask i"])])
    checks("mean pixels of the intersection and the union", "296 548", [d["n_inter"].mean(), d["n_union"].mean()])


def metric_and_blur(d: pd.DataFrame) -> None:
    global section
    section = "Metric and blur width"
    model, prior = d["pearson_own_matched"].abs().mean(), d["pearson_mask_prior"].abs().mean()
    checks("shape prior as % of the model, rho and IoU50/75/90", "77 87 81 72",
           [100 * prior / model] + [100 * d[f"iou{q}_prior"].mean() / d[f"iou{q}_model"].mean() for q in (50, 75, 90)])
    check("shuffled, IoU50", "0.420", d["iou50_shuffled"].mean())
    sweep = {s: d[f"prior_s{s}"].abs().mean() for s in ("1", "1.5", "2", "2.5", "3", "4")}
    checks("shape prior at sigma 1 and 4", "0.544 0.748", [sweep["1"], sweep["4"]])
    check("rises with every step of sigma (1 = yes)", "1", float((np.diff(list(sweep.values())) > 0).all()))
    checks("delta_shape at sigma 1 and 4", "0.347 0.143", [model - sweep["1"], model - sweep["4"]])
    check("cost of the strongest null", "0.06", sweep["4"] - sweep["2"])


def independent(d: pd.DataFrame) -> None:
    global section
    section = "Table 5, independent experiments"
    e = pd.read_csv(DATA / "percell" / "independent.csv.gz")
    for m in ("gfap", "neun"):
        for kind in ("r", "shuffled"):
            e[f"{kind}_{m}"] = (e[f"{kind}_{m}_f0"].abs() + e[f"{kind}_{m}_f1"].abs()) / 2
        e[f"ceiling_{m}"] = np.sqrt(np.clip(1 - e[f"s_bg_{m}"] ** 2 / (e[f"s_obs_{m}"] ** 2 + 1e-12), 0, None))
        for s in ("1", "1.5", "2", "2.5", "3"):
            e[f"prior_{m}_s{s}"] = e[f"prior_{m}_s{s}"].abs()
    check("cells", "86,632", len(e))
    t = e.groupby("inducer")[[c for c in e.columns if c.startswith(("r_", "shuffled_", "prior_", "ceiling_"))]].mean()
    row = lambda x: [v for m in ("gfap", "neun") for v in (x[f"r_{m}"], x[f"prior_{m}_s2"], x[f"r_{m}"] - x[f"prior_{m}_s2"])]  # noqa: E731
    printed = {"cntf": ("11,266", "0.828 0.729 +0.099 0.680 0.781 -0.100"), "ln": ("20,801", "0.906 0.803 +0.103 0.872 0.696 +0.176"),
               "mt": ("11,151", "0.844 0.763 +0.082 0.709 0.765 -0.055"), "ngf": ("10,692", "0.858 0.759 +0.099 0.676 0.747 -0.071"),
               "nt3": ("28,504", "0.916 0.773 +0.143 0.893 0.689 +0.204"), "nt4": ("4,218", "0.854 0.778 +0.076 0.800 0.771 +0.028")}
    for k, (n, text) in printed.items():
        check(f"{INDUCERS[k]}, cells", n, (e["inducer"] == k).sum())
        checks(f"{INDUCERS[k]}, GFAP and NeuN (model, prior, gap)", text, row(t.loc[k]))
    checks("pooled, GFAP and NeuN (model, prior, gap)", "0.883 0.772 +0.111 0.805 0.724 +0.082", row(e[t.columns].mean()))
    section = "Independent experiments in the text"
    checks("pooled shuffled null, GFAP and NeuN", "0.506 0.497", [e["shuffled_gfap"].mean(), e["shuffled_neun"].mean()])
    spec = pd.DataFrame({m: t[f"r_{m}"] - t[f"shuffled_{m}"] for m in ("gfap", "neun")})
    checks("delta_spec, lowest and highest of twelve", "0.14 0.47", [spec.min().min(), spec.max().max()])
    failing = ["cntf", "ngf", "mt"]
    checks("NeuN delta_spec on CNTF, NGF and MT, lowest and highest", "0.14 0.18",
           [spec.loc[failing, "neun"].min(), spec.loc[failing, "neun"].max()])
    checks("NeuN ceilings on CNTF, NGF and MT, sorted", "0.991 0.964 0.919", sorted(t.loc[failing, "ceiling_neun"], reverse=True))
    checks("NT-4 ceilings, sorted", "0.865 0.834", sorted(t.loc["nt4", ["ceiling_gfap", "ceiling_neun"]], reverse=True))
    margin = {s: t["r_neun"] - t[f"prior_neun_s{s}"] for s in ("1", "1.5", "2", "2.5", "3")}
    checks("conditions below the prior at sigma 1, 1.5, 2, 2.5, 3", "0 2 3 4 4", [(v < 0).sum() for v in margin.values()])
    order = ["nt3", "ln", "nt4", "mt", "ngf", "cntf"]
    check("widths with the order NT-3, LN, NT-4, MT, NGF, CNTF", "5",
          sum(list(v.sort_values(ascending=False).index) == order for v in margin.values()))
    first = e["inducer"].isin(["nt3", "ln"])
    diameter = np.sqrt(4 * e["mask_area_native"] / np.pi)
    checks("median equivalent diameter on the two instruments (px)", "20.7 20.7", [diameter[first].median(), diameter[~first].median()])
    lo, hi = np.quantile(e.loc[first, "mask_area_native"], [0.05, 0.95])
    kept = e[~first & e["mask_area_native"].between(lo, hi)].groupby("inducer")
    small = kept["r_neun"].mean() - kept["prior_neun_s2"].mean()
    check("size-matched: CNTF, NGF and MT are the ones below the prior (1 = yes)", "1", float(set(small[small < 0].index) == set(failing)))
    checks("size-matched NeuN gap on CNTF, MT, NGF, NT-4 (results/RESULTS.md)", "-0.110 -0.033 -0.057 +0.027",
           small[["cntf", "mt", "ngf", "nt4"]])
    o = e[e["inducer"].isin(["nt3", "ln"])]
    r, p = (o["r_olig2_f0"].abs() + o["r_olig2_f1"].abs()).mean() / 2, o["prior_olig2_s2"].abs().mean()
    n = d[d["class"] == "n"]
    checks("Olig2 on NT-3 and LN: model, prior, gap; gap on training neurons (results/RESULTS.md)", "0.920 0.781 +0.139 +0.145",
           [r, p, r - p, n["pearson_olig2"].abs().mean() - n["prior_olig2"].abs().mean()])


def cell_statistics(d: pd.DataFrame) -> None:
    global section
    section = "Cell-level statistics, triage and intensity"
    text = {"cf": ("0.976", "0.865 0.863 0.109", "0.836"), "pos": ("0.800", "0.432 0.444 0.278", "0.364")}
    label = {"cf": "central fraction", "pos": "positivity"}
    for k, (all_cells, parts, base) in text.items():
        pred, real = d[f"{k}_pred_own"], d[f"{k}_real_own"]
        check(f"{label[k]}, r over all cells", all_cells, corr(pred, real))
        matched = within_stratum_r(pred, real, d["group"])
        sized = within_stratum_r(pred, d[f"{k}_real_own_shuffled"], d["group"])
        unsized = within_stratum_r(pred, shuffle_within_stratum(d, f"{k}_real_own"), d["group"])
        checks(f"{label[k]}: shuffled null, size component, cell-specific residual", parts, [sized, sized - unsized, matched - sized])
        fitted = crossfit(d, f"{k}_real_own")
        check(f"{label[k]}, R2 from brightfield and size", base, r_squared(real, fitted))
        if k == "pos":
            check("positivity, R2 added by the model", "0.288",
                  r_squared(real, crossfit(d, "pos_real_own", "pos_pred_own")) - r_squared(real, fitted))
            high = (real >= real.quantile(0.75)).to_numpy()
            top, area = enrichment(pred, high)
            base_top, base_area = enrichment(fitted, high)
            checks("top 20% stained: model and baseline capture (%)", "54 48.9", [100 * top, 100 * base_top])
            checks("lift over random, enrichment areas", "2.7 0.771 0.746", [top / 0.2, area, base_area])
            checks("margin over the baseline (points, area)", "5.0 0.025", [100 * (top - base_top), area - base_area])
            checks("capture above random, model and baseline", "0.34 0.29", [top - 0.2, base_top - 0.2])
    time = d[d["class"] == "n"].groupby("time_label")[["pos_real_own", "pos_pred_own"]].mean()
    checks("neuron positivity, day 1 and day 5, real", "0.53 0.84", time.loc[["1d", "5d"], "pos_real_own"])
    checks("neuron positivity, day 1 and day 5, predicted", "0.59 0.80", time.loc[["1d", "5d"], "pos_pred_own"])
    slope = lambda x, y: np.polyfit(np.asarray(x, float), np.asarray(y, float), 1)[0]  # noqa: E731
    checks("slope of real on predicted: positivity, mean intensity", "0.97 0.92",
           [slope(d["pos_pred_own"], d["pos_real_own"]), slope(d["mean_pred"], d["mean_real"])])
    checks("slope of predicted on real: positivity, mean intensity", "0.66 0.66",
           [slope(d["pos_real_own"], d["pos_pred_own"]), slope(d["mean_real"], d["mean_pred"])])
    checks("background SD, predicted and real", "0.042 0.051", [d["bg_sd_pred"].mean(), d["s_bg"].mean()])
    checks("high-frequency energy, predicted and real", "0.0004 0.0009", [d["hf_pred"].mean(), d["hf_real"].mean()])
    check("ambiguous in-mask pixels of the false color (%)", "83", 100 * d["ambiguous"].mean())


def learned(d: pd.DataFrame) -> None:
    global section
    section = "Learned baselines, seeds and ablations"
    t = pd.read_csv(DATA / "percell" / "learned_models.csv.gz").merge(
        d[["cell_key", "class", "pearson_own_matched", "pearson_own_shuffled", "pearson_mask_prior"]], on="cell_key", validate="one_to_one")
    own = {}
    for run in [c.removesuffix("_mae") for c in t.columns if c.endswith("_mae")]:
        own[run] = np.select([t["class"] == k for k in OWN], [t[f"{run}_{m}"] for m in OWN.values()])
    mean = lambda *runs: [np.nanmean(np.abs(own[r])) for r in runs]  # noqa: E731
    seeds, control = mean("own_seed42", "own_seed123", "own_seed456"), mean("allch_seed42", "allch_seed123", "allch_seed456")
    regression, pix2pix = (mean(*(f"{m}_run{i}" for i in (1, 2, 3))) for m in ("regression", "pix2pix"))
    stat = lambda v: [np.mean(v), np.std(v, ddof=1)]  # noqa: E731
    checks("own-channel model, mean and SD of three runs", "0.891 0.001", stat(seeds))
    checks("own-channel model over three seeds", "0.8902 0.0010", stat(seeds))
    checks("all-channel control over three seeds", "0.8915 0.0003", stat(control))
    checks("regression over three runs", "0.887 0.001", stat(regression))
    checks("pix2pix over three runs", "0.878 0.005", stat(pix2pix))
    matched = np.nanmean(t["pearson_own_matched"].abs())
    spec = [matched - t["pearson_own_shuffled"].abs().mean()] + [
        mean(f"{m}_run1")[0] - t[f"{m}_run1_shuffled"].abs().mean() for m in ("regression", "pix2pix")]
    checks("delta_spec: model, regression, pix2pix", "0.491 0.488 0.481", spec)
    checks("spread of the three methods, delta_spec and rho", "0.010 0.015",
           [spec[0] - spec[2], matched - mean("pix2pix_run1")[0]])
    kappa = [cohen_kappa_score(t["dominant_real"], t[f"own_seed{s}_dominant"]) for s in (42, 123, 456)]
    check("marker-identity agreement, Cohen's kappa", "0.11", np.mean(kappa))
    a = pd.read_csv(DATA / "percell" / "ablations.csv.gz").drop(columns="cell_key").abs().mean()
    losses = a[["full", "l1_heavy", "l1_ssim", "l1_only"]]
    checks("loss sweep, lowest and highest", "0.869 0.876", [losses.min(), losses.max()])
    checks("no brightfield z-score; all-channel (results/RESULTS.md)", "0.7752 0.8790", a[["raw_bf", "allch"]])
    late = pd.read_csv(DATA / "percell" / "temporal_transfer.csv.gz").merge(d[["cell_key", "pearson_own_matched"]], on="cell_key")
    checks("temporal transfer: cells, transfer, main model (results/RESULTS.md)", "43,373 0.897 0.909",
           [late["earlymid"].notna().sum(), late["earlymid"].abs().mean(), late["pearson_own_matched"].abs().mean()])


def external(_: pd.DataFrame) -> None:
    global section
    section = "Data of Ounkomol et al."
    t = pd.read_csv(DATA / "percell" / "ounkomol_fibrillarin.csv").groupby("rung")["r"]
    checks("ordered pairs and templates", "56 8", [t.size()["shuffled"], t.size()["template"]])
    absolute, signed = t.apply(lambda x: x.abs().mean()), t.mean()
    checks("shuffled and template, |r|", "0.037 0.087", [absolute["shuffled"], absolute["template"]])
    checks("shuffled and template, signed r", "0.036 0.087", [signed["shuffled"], signed["template"]])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="write results/reproduction.md")
    args = ap.parse_args()
    d = load()
    for part in (dataset, ladder, regions, metric_and_blur, independent, cell_statistics, learned, external):
        part(d)
    bad, good = [r for r in results if r[4] == "DIFFERS"], [r for r in results if r[4] == "ok"]
    lines, last = [], None
    for sec, what, printed, got, verdict in results:
        if sec != last:
            lines += ["", f"## {sec}", "", "| quantity | paper | recomputed | |", "|---|---|---|---|"]
            last = sec
        lines.append(f"| {what} | {printed} | {got} | {verdict} |")
    summary = (f"{len(good)} of {len(results)} values agree with the paper at the printed precision; "
               f"{len(results) - len(good) - len(bad)} differ in the last digit for the reason given; {len(bad)} are unexplained.")
    print("\n".join(lines + ["", summary]))
    if args.write:
        head = ["# Every value of the paper, recomputed", "", "Written by `python reproduce_paper.py --write`. " + summary]
        (DATA.parent / "results" / "reproduction.md").write_text("\n".join(head + lines) + "\n", encoding="utf-8", newline="\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
