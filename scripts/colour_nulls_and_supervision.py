"""Specificity/colour nulls and the ablations-deciding supervision split.

CPU ONLY (device forced to cpu; no CUDA, no training). Most items come straight
from cached per-cell records; three pieces genuinely need pixel/map data that
the colour composite never cached per cell, so they are recomputed in a single full-dataset CPU
inference+data pass (~10-13 min, no GPU):
  - item 1 non-own per-channel shuffled-pairing null (needs pred_i[c] vs real_j[c])
  - item 2 dominant-hue nulls (need per-cell predicted mean-colour vectors)
  - item 3 colour-map degeneracy (needs real per-pixel (GFAP,Olig2,NeuN) triplets)

the colour-nulls analysis items (colour): 1, 2, 3, 4  -> metrics.json['r10b']
the supervision split item (specificity, the specificity-null analysis leftover): 5  -> metrics.json['r4c']

Cached inputs:
  percell/r1_f{0,1}.pkl.gz   per-channel Pearson/SSIM, positivity vectors, class
  percell/r10_composite.pkl.gz  per-channel MAE, angular/hue/deltaE, valid_frac,
                                shuffled+const angular error
  percell/r2_nulls.pkl.gz    pearson_own_shuffled (own-subset colour-channel null)

Writes v2-bound updates into outputs/paper_recon/ only (paper/assets/v1 stays
frozen). The v2 freeze is a separate step after this reports.

Run from project root:
    python scripts/colour_nulls_and_supervision.py [--max-cells N]
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import cohen_kappa_score
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import Config
from src.dataset import build_cell_inventory, load_mask_cache, make_split, StemCellDataset
from src.model import StemCellNet
from src.transforms import ValTransform
from src.train_stage1 import _OWN_CH

from _common import (
    PERCELDIR, TABDIR, SEED, bootstrap_ci, metrics_leaf, update_metrics_json,
)
from null_ladder import build_shuffled_pairs
from colour_composite import _train_inner_mean_colour

CHANNELS = ["gfap", "olig2", "neun"]          # index 0,1,2
CH_IDX = {"gfap": 0, "olig2": 1, "neun": 2}
OWN_CLASS_OF_CHANNEL = {"gfap": "a", "olig2": "o", "neun": "n"}  # which class supervises each channel
CLASS_NAME = {"a": "Astrocyte", "n": "Neuron", "o": "Oligodendrocyte"}
MARKER_NAMES = ["GFAP", "Olig2", "NeuN"]

DEGEN_TAU = 0.10          # "materially different" triplet distance (L2, intensity units in [0,1])
DEGEN_THRESH = DEGEN_TAU / np.sqrt(3.0)   # per-pixel test threshold; see degeneracy() docstring
CELL_AMBIG_FRAC = 0.50   # a cell is "ambiguous" if > this fraction of its in-mask pixels are ambiguous
N_PERM_KAPPA = 1000
N_BOOT = 1000


def _pearson(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    if a.size < 2:
        return float("nan")
    ac = a - a.mean(); bc = b - b.mean()
    d = np.sqrt((ac * ac).sum() * (bc * bc).sum())
    return float((ac * bc).sum() / d) if d > 1e-12 else float("nan")


def _angle_deg(u, v):
    """Angle (deg) between row-vectors u[N,3] and v[N,3]; NaN where either has ~0 norm."""
    un = np.linalg.norm(u, axis=1); vn = np.linalg.norm(v, axis=1)
    dot = (u * v).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.clip(dot / (un * vn + 1e-12), -1.0, 1.0)
        ang = np.degrees(np.arccos(cos))
    ang[(un < 1e-6) | (vn < 1e-6)] = np.nan
    return ang


# ---------------------------------------------------------------------------
# Item 3: colour-map degeneracy (real triplets only, no model)
# ---------------------------------------------------------------------------

def degeneracy_ambiguous(maps3: np.ndarray) -> np.ndarray:
    """Per-pixel ambiguity indicator for the composite map (g,o,n)->(R=clip(o+n),
    G=clip(g+o), B=0).

    R and G are EXACTLY invariant along the direction d=(-1,+1,-1): moving a
    triplet by delta*d changes no output channel (o+n and g+o are both
    preserved), for any delta, clipping included. The only constraints are that
    the shifted components stay in [0,1]. The feasible interval is
      delta in [max(g-1,-o,n-1), min(g,1-o,n)],
    which always contains 0 (the triplet itself). A *materially different*
    co-preimage exists iff the interval reaches |delta| >= DEGEN_TAU/sqrt(3),
    i.e.  max( min(g,1-o,n), min(1-g,o,1-n) ) >= DEGEN_THRESH.

    maps3: [3,H,W] real (GFAP,Olig2,NeuN) in [0,1]. Returns bool [H,W].
    """
    g, o, n = maps3[0], maps3[1], maps3[2]
    reach_pos = np.minimum(np.minimum(g, 1.0 - o), n)     # max feasible +delta
    reach_neg = np.minimum(np.minimum(1.0 - g, o), 1.0 - n)  # max feasible -delta (magnitude)
    return np.maximum(reach_pos, reach_neg) >= DEGEN_THRESH


# ---------------------------------------------------------------------------
# The single CPU pass (item 1 non-own shuffled, item 2 hue nulls, item 3 degeneracy)
# ---------------------------------------------------------------------------

def cpu_pass(max_cells: int = 0) -> dict:
    device = torch.device("cpu")
    torch.set_num_threads(min(16, torch.get_num_threads() or 16))

    rows = []   # per-cell: cell_key, class, fold, matched_{c}, shuffled_{c}, hue_*, degen_pixel_frac

    for fold in (0, 1):
        cfg = dataclasses.replace(Config.default(), FOLD=fold)
        cells = build_cell_inventory(cfg)
        masks = load_mask_cache(cfg)
        test_df = make_split(cells, fold=fold, split="test")
        if max_cells > 0:
            test_df = test_df.sample(n=min(max_cells, len(test_df)), random_state=SEED).reset_index(drop=True)

        model = StemCellNet(cfg).to(device)
        ckpt = torch.load(cfg.checkpoints_dir / f"stage1_f{fold}_best.pt", map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        const_vec = _train_inner_mean_colour(fold, per_class_n=5000).astype(np.float64)  # [3] flat predicted colour

        ds = StemCellDataset(test_df, cfg, ValTransform(cfg), masks)
        loader = DataLoader(ds, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=cfg.NUM_WORKERS)

        N = len(test_df); P = cfg.PAD_SIZE
        pred3 = np.empty((N, 3, P, P), np.float16)
        real3 = np.empty((N, 3, P, P), np.float16)
        maskA = np.empty((N, P, P), bool)
        pred_mean = np.empty((N, 3), np.float64)
        real_mean = np.empty((N, 3), np.float64)
        meta_cls, meta_time, meta_key = [], [], []

        ptr = 0
        with torch.no_grad():
            for batch in tqdm(loader, desc=f"r10b pass fold{fold}", unit="batch"):
                bf = batch["image"][:, 0:1]
                tgt = batch["image"][:, 1:4].numpy()
                msk = batch["mask"].numpy().astype(bool)
                pr = model(bf)["staining"].numpy()
                cls_idx = batch["class_idx"].numpy()
                B = pr.shape[0]
                for b in range(B):
                    m = msk[b]; ma = int(m.sum())
                    pred3[ptr] = pr[b].astype(np.float16)
                    real3[ptr] = tgt[b].astype(np.float16)
                    maskA[ptr] = m
                    if ma >= 1:
                        pred_mean[ptr] = pr[b][:, m].mean(1)
                        real_mean[ptr] = tgt[b][:, m].mean(1)
                    else:
                        pred_mean[ptr] = np.nan; real_mean[ptr] = np.nan
                    # degeneracy (real triplets, in-mask)
                    if ma >= 1:
                        amb = degeneracy_ambiguous(tgt[b])[m]
                        degen_frac = float(amb.mean())
                    else:
                        degen_frac = np.nan
                    meta_cls.append({0: "a", 1: "n", 2: "o"}[int(cls_idx[b])])
                    meta_time.append(str(batch["time_label"][b]))
                    meta_key.append(f"{ {0:'a',1:'n',2:'o'}[int(cls_idx[b])] }_{batch['time_label'][b]}_{int(batch['sample'][b])}_{batch['cell_id'][b]}")
                    rows.append({
                        "cell_key": meta_key[-1], "class": meta_cls[-1], "fold": fold,
                        "degen_pixel_frac": degen_frac,
                    })
                    ptr += 1

        del model; gc.collect()

        # ---- per-fold shuffle (same partner scheme as r2/r10: within fold, mask_area +-10%) ----
        meta = pd.DataFrame({"class": meta_cls, "time_label": meta_time,
                             "mask_area": maskA.reshape(N, -1).sum(1)})
        perms = build_shuffled_pairs(meta, n_perms=1, tol=0.10, seed=SEED)
        partner = perms[0]

        # per-channel matched + shuffled pearson, per cell (pred_i[c] vs real_i[c] / real_j[c])
        base = len(rows) - N
        for c, ci in CH_IDX.items():
            matched_c = np.full(N, np.nan); shuffled_c = np.full(N, np.nan)
            for i in range(N):
                m = maskA[i]
                if int(m.sum()) < 2:
                    continue
                pi = pred3[i, ci][m].astype(np.float64)
                matched_c[i] = _pearson(pi, real3[i, ci][m].astype(np.float64))
                shuffled_c[i] = _pearson(pi, real3[partner[i], ci][m].astype(np.float64))
            for i in range(N):
                rows[base + i][f"matched_{c}"] = matched_c[i]
                rows[base + i][f"shuffled_{c}"] = shuffled_c[i]

        # ---- hue nulls (model / const / shuffled), per cell ----
        hue_model = _angle_deg(real_mean, pred_mean)
        hue_const = _angle_deg(real_mean, np.broadcast_to(const_vec, (N, 3)))
        hue_shuffled = _angle_deg(real_mean[partner], pred_mean)   # real_j vs pred_i
        base = len(rows) - N
        for i in range(N):
            rows[base + i]["hue_model"] = hue_model[i]
            rows[base + i]["hue_const"] = hue_const[i]
            rows[base + i]["hue_shuffled"] = hue_shuffled[i]

        del pred3, real3, maskA, pred_mean, real_mean; gc.collect()

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-cells", type=int, default=0)
    args = ap.parse_args()

    r1 = pd.concat([pd.read_pickle(PERCELDIR / f"r1_f{f}.pkl.gz") for f in (0, 1)], ignore_index=True)
    r10 = pd.read_pickle(PERCELDIR / "r10_composite.pkl.gz")
    r2 = pd.read_pickle(PERCELDIR / "r2_nulls.pkl.gz")

    # =====================================================================
    # ITEM 1 (core, cached): per-channel own vs non-own Pearson/SSIM/MAE
    # =====================================================================
    print("=" * 70)
    print("[r10b] ITEM 1 -- per-channel fidelity split by supervision (own vs non-own)")
    print("=" * 70)
    r10_mae = r10[["cell_key", "mae_gfap", "mae_olig2", "mae_neun"]]
    m = r1.merge(r10_mae, on="cell_key", how="left")

    item1 = {}
    for c in CHANNELS:
        own_cls = OWN_CLASS_OF_CHANNEL[c]
        own = m[m["class"] == own_cls]
        non = m[m["class"] != own_cls]
        own_shuf = r2.loc[r2["class"] == own_cls, "pearson_own_shuffled"]  # own-channel colour null (cached)
        rec = {
            "own_subset": {
                "class": own_cls, "n": int(len(own)),
                "pearson": float(own[f"pearson_{c}"].mean()),
                "ssim": float(own[f"ssim_{c}"].mean()),
                "mae": float(own[f"mae_{c}"].mean()),
                "shuffled_pearson_cached_own_channel": float(own_shuf.mean()),
            },
            "non_own_subset": {
                "n": int(len(non)),
                "pearson": float(non[f"pearson_{c}"].mean()),
                "ssim": float(non[f"ssim_{c}"].mean()),
                "mae": float(non[f"mae_{c}"].mean()),
                "shuffled_pearson": None,   # filled from the CPU pass
            },
        }
        item1[c] = rec
        o, nn = rec["own_subset"], rec["non_own_subset"]
        print(f"  {MARKER_NAMES[CH_IDX[c]]:>6}  own(class {own_cls}, n={o['n']:>6}): "
              f"P={o['pearson']:.4f} SSIM={o['ssim']:.4f} MAE={o['mae']:.4f}  shuf(own-ch)={o['shuffled_pearson_cached_own_channel']:.4f}")
        print(f"          non-own       (n={nn['n']:>6}): "
              f"P={nn['pearson']:.4f} SSIM={nn['ssim']:.4f} MAE={nn['mae']:.4f}  shuf=<pass>")

    # =====================================================================
    # ITEM 2 (cached part): angular error per class, model/const/shuffled
    # =====================================================================
    print("\n" + "=" * 70)
    print("[r10b] ITEM 2 -- angular error per class (model / constant / shuffled)")
    print("=" * 70)
    item2_angular = {}
    for cls in ["a", "n", "o"]:
        g = r10[r10["class"] == cls]
        rec = {
            "n": int(len(g)),
            "model": float(g["angular_error_deg"].mean()),
            "constant": float(g["const_angular_error_deg"].mean()),
            "shuffled": float(g["shuffled_angular_error_deg"].mean()),
        }
        item2_angular[cls] = rec
        print(f"  {CLASS_NAME[cls]:>16}: model={rec['model']:.2f}  const={rec['constant']:.2f}  "
              f"shuffled={rec['shuffled']:.2f}  (deg, n={rec['n']:,})")
    item2_angular["pooled"] = {
        "model": float(r10["angular_error_deg"].mean()),
        "constant": float(r10["const_angular_error_deg"].mean()),
        "shuffled": float(r10["shuffled_angular_error_deg"].mean()),
    }

    # =====================================================================
    # ITEM 4 (cached): the ~0.22% colour-undefined pixels
    # =====================================================================
    print("\n" + "=" * 70)
    print("[r10b] ITEM 4 -- colour-undefined in-mask pixels (norm <= ANG_TOL=1e-2)")
    print("=" * 70)
    undef_overall = float(1.0 - r10["angular_valid_frac"].mean())
    print(f"  overall undefined fraction: {undef_overall*100:.3f}%  "
          f"(by construction: in-mask pixels whose real OR predicted (GFAP,Olig2,NeuN) "
          f"vector norm <= 1e-2, i.e. near-zero triplets)")
    item4 = {"overall_undefined_frac": undef_overall, "by_class": {}, "by_fold": {}}
    for cls in ["a", "n", "o"]:
        v = float(1.0 - r10.loc[r10["class"] == cls, "angular_valid_frac"].mean())
        item4["by_class"][cls] = v
        print(f"    class {cls}: {v*100:.3f}%")
    for fold in (0, 1):
        v = float(1.0 - r10.loc[r10["fold"] == fold, "angular_valid_frac"].mean())
        item4["by_fold"][fold] = v
        print(f"    fold {fold}: {v*100:.3f}%")
    spread_cls = max(item4["by_class"].values()) - min(item4["by_class"].values())
    spread_fold = abs(item4["by_fold"][0] - item4["by_fold"][1])
    item4["concentration_note"] = (
        f"class spread {spread_cls*100:.3f} pp, fold spread {spread_fold*100:.3f} pp -- "
        f"{'not concentrated' if max(spread_cls, spread_fold) < 0.02 else 'CHECK: concentrated'} "
        f"in any one class or fold")
    print(f"  {item4['concentration_note']}")

    # =====================================================================
    # ITEM 5 (the supervision split, cached): high-margin subset kappa / majority / marginal null
    # =====================================================================
    print("\n" + "=" * 70)
    print("[r4c] ITEM 5 -- high-margin subset specificity nulls (the specificity-null analysis leftover)")
    print("=" * 70)
    pos_pred = r1[["pos_pred_gfap", "pos_pred_olig2", "pos_pred_neun"]].values.astype(np.float64)
    pos_real = r1[["pos_real_gfap", "pos_real_olig2", "pos_real_neun"]].values.astype(np.float64)

    def _zargmax(p):
        z = (p - p.mean(0, keepdims=True)) / (p.std(0, keepdims=True) + 1e-8)
        return z.argmax(1), z
    pred_dom, _ = _zargmax(pos_pred)
    real_dom, z_real = _zargmax(pos_real)
    z_sorted = np.sort(z_real, axis=1)[:, ::-1]
    margin = z_sorted[:, 0] - z_sorted[:, 1]
    q75 = np.percentile(margin, 75)
    hi = margin >= q75
    rd, pdm = real_dom[hi], pred_dom[hi]
    n_hi = int(hi.sum())

    kappa_hi = float(cohen_kappa_score(rd, pdm))
    rng = np.random.default_rng(SEED)
    kb = np.array([cohen_kappa_score(rd[idx := rng.integers(0, n_hi, n_hi)], pdm[idx]) for _ in range(N_BOOT)])
    klo, khi = np.percentile(kb, [2.5, 97.5])
    counts = np.bincount(rd, minlength=3)
    maj_label = int(counts.argmax()); maj_agree = float((rd == maj_label).mean())
    perm_ag = np.array([(rng.permutation(pdm) == rd).mean() for _ in range(N_PERM_KAPPA)])
    mm_mean = float(perm_ag.mean()); mm_lo, mm_hi = np.percentile(perm_ag, [2.5, 97.5])
    agree_hi = float((rd == pdm).mean())

    print(f"  high-margin subset n={n_hi:,} (top quartile of real positivity margin, q75={q75:.3f})")
    print(f"    agreement:            {agree_hi:.4f}")
    print(f"    Cohen's kappa:        {kappa_hi:.4f}  [{klo:.4f}, {khi:.4f}]")
    print(f"    majority baseline:    {maj_agree:.4f}  (always predict {MARKER_NAMES[maj_label]})")
    print(f"    marginal-matched null:{mm_mean:.4f}  [{mm_lo:.4f}, {mm_hi:.4f}]")
    item5 = {
        "n": n_hi, "margin_q75": float(q75), "agreement": agree_hi,
        "cohen_kappa": {"value": kappa_hi, "ci_low": float(klo), "ci_high": float(khi)},
        "majority_baseline": {"label": MARKER_NAMES[maj_label], "agreement": maj_agree},
        "marginal_matched_null": {"mean": mm_mean, "ci_lo": float(mm_lo), "ci_hi": float(mm_hi), "n_perm": N_PERM_KAPPA},
        "note": "the specificity-null analysis item restricted to unambiguous (top-margin-quartile) cells; ALL-cells kappa=0.129 remains the headline.",
    }

    # =====================================================================
    # CPU PASS: item 1 non-own shuffled, item 2 hue nulls, item 3 degeneracy
    # =====================================================================
    print("\n" + "=" * 70)
    print("[r10b] CPU full pass (no GPU) -- non-own shuffle, hue nulls, degeneracy ...")
    print("=" * 70)
    pdf = cpu_pass(max_cells=args.max_cells)
    pdf.to_pickle(PERCELDIR / "r10b_pass.pkl.gz")

    # ---- item 1 non-own shuffled (+matched cross-check) ----
    print("\n[r10b] ITEM 1 (completion) -- shuffled-pairing null per channel, own vs non-own:")
    for c in CHANNELS:
        own_cls = OWN_CLASS_OF_CHANNEL[c]
        own = pdf[pdf["class"] == own_cls]
        non = pdf[pdf["class"] != own_cls]
        item1[c]["non_own_subset"]["shuffled_pearson"] = float(non[f"shuffled_{c}"].mean())
        item1[c]["own_subset"]["shuffled_pearson_recomputed"] = float(own[f"shuffled_{c}"].mean())
        item1[c]["own_subset"]["matched_pearson_recomputed"] = float(own[f"matched_{c}"].mean())
        item1[c]["non_own_subset"]["matched_pearson_recomputed"] = float(non[f"matched_{c}"].mean())
        print(f"  {MARKER_NAMES[CH_IDX[c]]:>6}: own matched P={item1[c]['own_subset']['matched_pearson_recomputed']:.4f} "
              f"shuf={item1[c]['own_subset']['shuffled_pearson_recomputed']:.4f}  ||  "
              f"non-own matched P={item1[c]['non_own_subset']['matched_pearson_recomputed']:.4f} "
              f"shuf={item1[c]['non_own_subset']['shuffled_pearson']:.4f}  "
              f"-> headroom(matched-shuf, non-own)={item1[c]['non_own_subset']['matched_pearson_recomputed']-item1[c]['non_own_subset']['shuffled_pearson']:+.4f}")

    # ---- item 2 hue nulls per class ----
    print("\n[r10b] ITEM 2 (completion) -- dominant-hue error per class (model / const / shuffled):")
    item2_hue = {}
    for cls in ["a", "n", "o"]:
        g = pdf[pdf["class"] == cls]
        rec = {"n": int(len(g)),
               "model": float(np.nanmean(g["hue_model"])),
               "constant": float(np.nanmean(g["hue_const"])),
               "shuffled": float(np.nanmean(g["hue_shuffled"]))}
        item2_hue[cls] = rec
        print(f"  {CLASS_NAME[cls]:>16}: model={rec['model']:.2f}  const={rec['constant']:.2f}  "
              f"shuffled={rec['shuffled']:.2f}  (deg)")
    item2_hue["pooled"] = {
        "model": float(np.nanmean(pdf["hue_model"])),
        "constant": float(np.nanmean(pdf["hue_const"])),
        "shuffled": float(np.nanmean(pdf["hue_shuffled"])),
    }
    print(f"  {'pooled':>16}: model={item2_hue['pooled']['model']:.2f}  "
          f"const={item2_hue['pooled']['constant']:.2f}  shuffled={item2_hue['pooled']['shuffled']:.2f}")

    # ---- item 3 degeneracy ----
    print(f"\n[r10b] ITEM 3 -- colour-map degeneracy (tau={DEGEN_TAU}, per-pixel test "
          f"max(min(g,1-o,n),min(1-g,o,1-n)) >= {DEGEN_THRESH:.4f}):")
    pixel_ambig = float(np.nanmean(pdf["degen_pixel_frac"]))
    cell_ambig = float((pdf["degen_pixel_frac"] > CELL_AMBIG_FRAC).mean())
    print(f"  in-mask pixels ambiguous: {pixel_ambig*100:.2f}%  "
          f"(a materially-different real triplet, L2 distance >= {DEGEN_TAU}, maps to the same RGB)")
    print(f"  cells with >{int(CELL_AMBIG_FRAC*100)}% ambiguous pixels: {cell_ambig*100:.2f}%")
    item3_bycls = {}
    for cls in ["a", "n", "o"]:
        g = pdf[pdf["class"] == cls]
        item3_bycls[cls] = float(np.nanmean(g["degen_pixel_frac"]))
        print(f"    class {cls}: {item3_bycls[cls]*100:.2f}% pixels ambiguous")

    # =====================================================================
    # Persist
    # =====================================================================
    r10b_metrics = {
        "item1_supervision_split": item1,
        "item2_angular_per_class": item2_angular,
        "item2_dominant_hue_per_class": item2_hue,
        "item3_colour_map_degeneracy": {
            "tau_L2": DEGEN_TAU, "per_pixel_threshold": float(DEGEN_THRESH),
            "pixel_ambiguous_frac": pixel_ambig,
            "cell_ambiguous_frac_gt50pct": cell_ambig,
            "by_class_pixel_frac": item3_bycls,
            "note": ("STATED LIMITATION, not a defect: the false-colour map (R=clip(o+n), "
                     "G=clip(g+o), B=0) has a 1-parameter co-preimage along (-1,+1,-1); yellow "
                     "(R=G) is inherently ambiguous between pure Olig2 and GFAP+NeuN. Reported as "
                     "the ceiling on any colorimetric reading of the composite."),
        },
        "item4_undefined_pixels": item4,
        "definitions": {
            "own_class_of_channel": OWN_CLASS_OF_CHANNEL,
            "shuffle": "pred_i vs real_j, partner from build_shuffled_pairs (within fold, mask_area +-10%, seed 42)",
            "constant_colour": "flat map = train_inner mean marker vector (5000 cells/class), per fold",
            "cpu_only": True,
        },
    }
    update_metrics_json("r10b", r10b_metrics)
    update_metrics_json("r4c", {"high_margin_specificity": item5})
    print("\n[r10b] metrics.json['r10b'] and ['r4c'] written.")

    # tables
    t1_rows = []
    for c in CHANNELS:
        for subset in ("own_subset", "non_own_subset"):
            d = item1[c][subset]
            t1_rows.append({
                "channel": MARKER_NAMES[CH_IDX[c]], "subset": subset,
                "n": d["n"], "pearson": round(d["pearson"], 4), "ssim": round(d["ssim"], 4),
                "mae": round(d["mae"], 4),
                "shuffled_pearson": round(d.get("shuffled_pearson") if d.get("shuffled_pearson") is not None
                                          else d.get("shuffled_pearson_cached_own_channel"), 4),
            })
    pd.DataFrame(t1_rows).to_csv(TABDIR / "T_r10b_supervision_split.csv", index=False)
    print(f"[r10b] wrote {TABDIR / 'T_r10b_supervision_split.csv'}")

    print("\n[r10b] done. paper/assets/v1 untouched; outputs/paper_recon updated. Ready for v2 freeze.")


if __name__ == "__main__":
    main()
