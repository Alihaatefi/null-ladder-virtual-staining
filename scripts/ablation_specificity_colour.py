"""Per-variant specificity + colour nulls. INFERENCE ONLY on the six
checkpoints/ablation/ checkpoints. No training.

Fold 0, held-out replicate (sample 2). For each variant:
  - dominant-marker specificity: agreement, Cohen's kappa (+ bootstrap CI),
    majority-class baseline, marginal-matched permutation null, 3x3 confusion.
  - per-class angular error, each with its constant-colour and shuffled-pairing null.
  - per-channel Pearson / SSIM / MAE split by own vs non-own supervision.

Headline: does kappa move from full's ~0.13 under allch, and by how much?
allch kappa is reported with CI beside full's. If allch does NOT lift kappa,
that bounds the R7 supervision-coverage claim to the continuous (angular) metric.

Reuses cached-free helpers only; real marker channels are variant-independent, so
real positivity / real dominant marker / the constant-colour null are computed once.

Run from project root:
    python scripts/ablation_specificity_colour.py [--max-cells N]
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import Config
from src.dataset import build_cell_inventory, load_mask_cache, make_split, StemCellDataset
from src.model import StemCellNet
from src.transforms import ValTransform
from src.losses import StainingLoss
from src.train_stage1 import _OWN_CH, _build_central_ellipse, _compute_positivity_batch
from colour_composite import angular_error_deg, _train_inner_mean_colour
from null_ladder import build_shuffled_pairs

from _common import (
    PERCELDIR, TABDIR, SEED, bootstrap_ci, update_metrics_json,
)

ORDER = ["full", "l1_heavy", "l1_ssim", "l1_only", "allch", "raw_bf"]
MARKERS = ["gfap", "olig2", "neun"]
MARKER_NAMES = ["GFAP", "Olig2", "NeuN"]
IDX_TO_CLASS = {0: "a", 1: "n", 2: "o"}
CLASS_NAME = {"a": "Astrocyte", "n": "Neuron", "o": "Oligodendrocyte"}
OWN_CLASS_OF_CHANNEL = {"gfap": "a", "olig2": "o", "neun": "n"}
N_PERM = 1000
N_BOOT = 1000


def _pearson(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    if a.size < 2:
        return float("nan")
    ac, bc = a - a.mean(), b - b.mean()
    d = np.sqrt((ac * ac).sum() * (bc * bc).sum())
    return float((ac * bc).sum() / d) if d > 1e-12 else float("nan")


def _zargmax_pop(pos: np.ndarray) -> np.ndarray:
    z = (pos - pos.mean(0, keepdims=True)) / (pos.std(0, keepdims=True) + 1e-8)
    return z.argmax(1)


def _angle_vec(u, v):
    un = np.linalg.norm(u, axis=1); vn = np.linalg.norm(v, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.clip((u * v).sum(1) / (un * vn + 1e-12), -1, 1)
        ang = np.degrees(np.arccos(cos))
    ang[(un < 1e-6) | (vn < 1e-6)] = np.nan
    return ang


def specificity_stats(real_dom, pred_dom, rng):
    n = len(real_dom)
    agree = float((real_dom == pred_dom).mean())
    kappa = float(cohen_kappa_score(real_dom, pred_dom))
    kb = np.array([cohen_kappa_score(real_dom[idx := rng.integers(0, n, n)], pred_dom[idx]) for _ in range(N_BOOT)])
    klo, khi = np.percentile(kb, [2.5, 97.5])
    counts = np.bincount(real_dom, minlength=3)
    maj = int(counts.argmax()); maj_agree = float((real_dom == maj).mean())
    perm = np.array([(rng.permutation(pred_dom) == real_dom).mean() for _ in range(N_PERM)])
    cm = np.zeros((3, 3), int)
    for i in range(n):
        cm[real_dom[i], pred_dom[i]] += 1
    prec, rec, f1, _ = precision_recall_fscore_support(real_dom, pred_dom, labels=[0, 1, 2], zero_division=0)
    return {
        "agreement": agree,
        "cohen_kappa": {"value": kappa, "ci_low": float(klo), "ci_high": float(khi)},
        "majority_baseline": {"label": MARKER_NAMES[maj], "agreement": maj_agree},
        "marginal_matched_null": {"mean": float(perm.mean()),
                                  "ci_lo": float(np.percentile(perm, 2.5)),
                                  "ci_hi": float(np.percentile(perm, 97.5))},
        "confusion_matrix": cm.tolist(),
        "per_marker_f1": {MARKER_NAMES[k]: float(f1[k]) for k in range(3)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-cells", type=int, default=0)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[r7b] device={device}  (inference only, no training)")

    cfg = dataclasses.replace(Config.default(), FOLD=0)
    cells = build_cell_inventory(cfg)
    masks = load_mask_cache(cfg)
    test_df = make_split(cells, fold=0, split="test")
    assert set(test_df["sample"].unique()) == {2}, "fold0 S_test must be sample 2"
    if args.max_cells > 0:
        test_df = test_df.sample(n=min(args.max_cells, len(test_df)), random_state=SEED).reset_index(drop=True)
    N = len(test_df)
    P = cfg.PAD_SIZE
    inner = _build_central_ellipse(P, cfg.ELLIPSE_INNER_R).ravel()
    bg = ~_build_central_ellipse(P, cfg.ELLIPSE_OUTER_R).ravel()
    stain_fn = StainingLoss().to(device)

    # ---- REAL collection (variant-independent): maps, mask, positivity, class, meta ----
    print(f"[r7b] collecting REAL channels + positivity (once, N={N:,}) ...")
    real3 = np.empty((N, 3, P, P), np.float16)
    maskA = np.empty((N, P, P), bool)
    real_pos = np.empty((N, 3), np.float64)
    real_meanvec = np.empty((N, 3), np.float64)
    classes, times, samples = [], [], []
    ds = StemCellDataset(test_df, cfg, ValTransform(cfg), masks)
    loader = DataLoader(ds, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=cfg.NUM_WORKERS)
    ptr = 0
    for batch in tqdm(loader, desc="r7b real", unit="batch"):
        tgt = batch["image"][:, 1:4].numpy()
        m = batch["mask"].numpy().astype(bool)
        rp = _compute_positivity_batch(torch.from_numpy(tgt), inner, bg)
        B = tgt.shape[0]
        for b in range(B):
            real3[ptr] = tgt[b].astype(np.float16); maskA[ptr] = m[b]
            real_pos[ptr] = rp[b]
            mm = m[b]
            real_meanvec[ptr] = tgt[b][:, mm].mean(1) if mm.sum() >= 1 else np.nan
            classes.append(IDX_TO_CLASS[int(batch["class_idx"][b])])
            times.append(str(batch["time_label"][b])); samples.append(int(batch["sample"][b]))
            ptr += 1
    classes = np.array(classes)
    real_dom = _zargmax_pop(real_pos)

    # partner indices for shuffled nulls (within fold, class x time, mask_area +-10%)
    meta = pd.DataFrame({"class": classes, "time_label": times,
                         "mask_area": maskA.reshape(N, -1).sum(1)})
    partner = build_shuffled_pairs(meta, n_perms=1, tol=0.10, seed=SEED)[0]

    # constant-colour null (variant-independent): flat train_inner mean colour, angular vs real
    const_vec = _train_inner_mean_colour(0, per_class_n=5000).astype(np.float64)
    const_ang = np.full(N, np.nan)
    for s in range(0, N, 512):
        e = min(s + 512, N)
        cmap = np.broadcast_to(const_vec[None, :, None, None], (e - s, 3, P, P)).astype(np.float32)
        a, _ = angular_error_deg(cmap, real3[s:e].astype(np.float32), maskA[s:e])
        const_ang[s:e] = a

    rng = np.random.default_rng(SEED)
    variants_out = {}
    per_class_rows, spec_rows = [], []

    for variant in ORDER:
        raw_bf = variant == "raw_bf"
        ckpt_path = cfg.checkpoints_dir / "ablation" / f"stage1_{variant}.pt"
        assert ckpt_path.exists(), f"missing {ckpt_path}"
        model = StemCellNet(cfg).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True)["model_state_dict"])
        model.eval()

        ds_v = StemCellDataset(test_df, cfg, ValTransform(cfg, raw_bf=raw_bf), masks)
        loader_v = DataLoader(ds_v, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=cfg.NUM_WORKERS,
                              pin_memory=(device.type == "cuda"))
        pred3 = np.empty((N, 3, P, P), np.float16)
        pred_pos = np.empty((N, 3), np.float64)
        ang_model = np.full(N, np.nan)
        ch_p = {c: np.full(N, np.nan) for c in MARKERS}
        ch_s = {c: np.full(N, np.nan) for c in MARKERS}
        ch_m = {c: np.full(N, np.nan) for c in MARKERS}
        ptr = 0
        with torch.no_grad():
            for batch in tqdm(loader_v, desc=f"r7b {variant}", unit="batch", leave=False):
                bf = batch["image"][:, 0:1].to(device)
                pr = model(bf)["staining"]
                smap = stain_fn._ssim_map(pr, batch["image"][:, 1:4].to(device)).cpu().numpy()
                pr = pr.cpu().numpy()
                pp = _compute_positivity_batch(torch.from_numpy(pr), inner, bg)
                B = pr.shape[0]
                a_deg, _ = angular_error_deg(pr, real3[ptr:ptr+B].astype(np.float32), maskA[ptr:ptr+B])
                for b in range(B):
                    j = ptr + b; mm = maskA[j]
                    pred3[j] = pr[b].astype(np.float16); pred_pos[j] = pp[b]; ang_model[j] = a_deg[b]
                    if int(mm.sum()) >= 2:
                        for ci, c in enumerate(MARKERS):
                            ch_p[c][j] = _pearson(pr[b, ci][mm], real3[j, ci].astype(np.float32)[mm])
                            ch_s[c][j] = float(smap[b, ci][mm].mean())
                            ch_m[c][j] = float(np.abs(pr[b, ci][mm] - real3[j, ci].astype(np.float32)[mm]).mean())
                ptr += B
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # shuffled angular null (pred_i vs real_j), chunked
        ang_shuf = np.full(N, np.nan)
        for s in range(0, N, 512):
            e = min(s + 512, N)
            a, _ = angular_error_deg(pred3[s:e].astype(np.float32),
                                     real3[partner[s:e]].astype(np.float32), maskA[s:e])
            ang_shuf[s:e] = a

        # specificity
        pred_dom = _zargmax_pop(pred_pos)
        spec = specificity_stats(real_dom, pred_dom, rng)

        # per-class angular (model / constant / shuffled)
        per_class = {}
        for cls in ["a", "n", "o"]:
            sel = classes == cls
            per_class[cls] = {
                "model": float(np.nanmean(ang_model[sel])),
                "constant": float(np.nanmean(const_ang[sel])),
                "shuffled": float(np.nanmean(ang_shuf[sel])),
                "n": int(sel.sum()),
            }
            per_class_rows.append({"variant": variant, "class": cls, **per_class[cls]})
        per_class["pooled"] = {"model": float(np.nanmean(ang_model)),
                               "constant": float(np.nanmean(const_ang)),
                               "shuffled": float(np.nanmean(ang_shuf))}

        # per-channel own vs non-own
        per_channel = {}
        for c in MARKERS:
            own_cls = OWN_CLASS_OF_CHANNEL[c]
            own = classes == own_cls; non = ~own
            per_channel[c] = {
                "own": {"pearson": float(np.nanmean(ch_p[c][own])), "ssim": float(np.nanmean(ch_s[c][own])),
                        "mae": float(np.nanmean(ch_m[c][own])), "n": int(own.sum())},
                "non_own": {"pearson": float(np.nanmean(ch_p[c][non])), "ssim": float(np.nanmean(ch_s[c][non])),
                            "mae": float(np.nanmean(ch_m[c][non])), "n": int(non.sum())},
            }

        variants_out[variant] = {"specificity": spec, "angular_per_class": per_class,
                                 "per_channel_own_nonown": per_channel}
        spec_rows.append({"variant": variant, "agreement": spec["agreement"],
                          "kappa": spec["cohen_kappa"]["value"],
                          "kappa_lo": spec["cohen_kappa"]["ci_low"], "kappa_hi": spec["cohen_kappa"]["ci_high"],
                          "majority": spec["majority_baseline"]["agreement"],
                          "marginal_null": spec["marginal_matched_null"]["mean"],
                          "angular_pooled": per_class["pooled"]["model"]})
        k = spec["cohen_kappa"]
        print(f"[r7b] {variant:9s} kappa={k['value']:.4f} [{k['ci_low']:.4f},{k['ci_high']:.4f}]  "
              f"agree={spec['agreement']:.4f} maj={spec['majority_baseline']['agreement']:.4f} "
              f"marg={spec['marginal_matched_null']['mean']:.4f}  angular={per_class['pooled']['model']:.2f}deg")

        del pred3
        gc.collect()

    # ---- headline ----
    kf = variants_out["full"]["specificity"]["cohen_kappa"]
    ka = variants_out["allch"]["specificity"]["cohen_kappa"]
    dk = ka["value"] - kf["value"]
    ci_disjoint = ka["ci_low"] > kf["ci_high"] or kf["ci_low"] > ka["ci_high"]
    print("\n[r7b] === HEADLINE: does allch move kappa off full? ===")
    print(f"  full  kappa = {kf['value']:.4f}  [{kf['ci_low']:.4f}, {kf['ci_high']:.4f}]")
    print(f"  allch kappa = {ka['value']:.4f}  [{ka['ci_low']:.4f}, {ka['ci_high']:.4f}]")
    print(f"  delta(allch - full) = {dk:+.4f}   CIs {'DISJOINT (significant)' if ci_disjoint else 'OVERLAP (not clearly moved)'}")
    fa, aa = variants_out["full"]["angular_per_class"]["pooled"]["model"], variants_out["allch"]["angular_per_class"]["pooled"]["model"]
    print(f"  for contrast, angular error: full={fa:.2f}deg allch={aa:.2f}deg  (delta {aa-fa:+.2f}deg)")
    if not ci_disjoint or abs(dk) < 0.02:
        print("  --> allch does NOT clearly lift kappa: the supervision-coverage gain is bounded to the "
              "CONTINUOUS angular metric; discrete marker discrimination is unchanged.")
    else:
        print("  --> allch lifts kappa: supervision-coverage improves BOTH continuous colour and discrete "
              "marker identity.")

    update_metrics_json("r7b", {
        "variants": variants_out,
        "headline_kappa": {"full": kf, "allch": ka, "delta_allch_minus_full": dk,
                           "ci_disjoint": bool(ci_disjoint),
                           "bounds_claim_to_continuous": bool(not ci_disjoint or abs(dk) < 0.02)},
        "note": "inference only on checkpoints/ablation/; fold-0 S_test (sample 2), n=%d; "
                "qualitative single-seed (matches the ablations schedule). Real dominant marker and the "
                "constant-colour null are variant-independent (computed once)." % N,
    })
    pd.DataFrame(spec_rows).round(4).to_csv(TABDIR / "T_r7b_specificity.csv", index=False)
    pd.DataFrame(per_class_rows).round(3).to_csv(TABDIR / "T_r7b_angular_per_class.csv", index=False)
    print(f"\n[r7b] wrote metrics.json['r7b'] + T_r7b_specificity.csv + T_r7b_angular_per_class.csv")
    print("[r7b] done. paper/assets untouched; freeze v4 next.")


if __name__ == "__main__":
    main()
