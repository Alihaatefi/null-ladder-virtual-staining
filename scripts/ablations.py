"""Supervision and loss ablations (the only phase that trains).

GUARDRAILS (hard):
  * Writes checkpoints ONLY to checkpoints/ablation/  (never stage1_f{0,1}_best,
    stage1_best, or any stage2 name). Asserted before every training call.
  * Writes logs/curves ONLY to outputs/paper_recon/r7/<variant>/ (never the
    outputs/ root or outputs/definitive/).
  * fold 0 only, medium subset (36k cells), single seed (42), short schedule
    (20 epochs). Every output is labelled qualitative, single-seed.

Variants (trained in this order so the Discussion centrepiece -- full vs
l1_heavy -- is secured first; a later variant failing does not abort earlier
ones):
  full      L1=0.5 SSIM=0.5 Pearson=2.0                 reference (production config)
  l1_heavy  L1=2.0 SSIM=0.5 Pearson=0.5                 reweight toward absolute error
                                                        (mirror of full; NOT in the original
                                                        spec -- defined here, announced in output)
  l1_ssim   L1=0.5 SSIM=0.5 Pearson=0.0                 drop the Pearson term
  l1_only   L1=1.0 SSIM=0.0 Pearson=0.0                 L1 only
  allch     full weights, supervise all three channels  own-channel supervision justified?
  raw_bf    full weights, raw BF input (no z-score)     is the anti-confound step costly?

Each variant is evaluated on the true held-out S_test of fold 0 with BOTH
fidelity (own + per-channel Pearson/SSIM/MAE) AND colour (per-pixel angular
error) -- the full/l1_heavy angular-vs-Pearson contrast is the watched result.

Run from project root:
    python scripts/ablations.py            # full overnight run
    python scripts/ablations.py --smoke    # 1 epoch / 600 cells, all 6 paths
    python scripts/ablations.py --only full,l1_heavy
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import Config
from src.dataset import build_cell_inventory, load_mask_cache, make_split, StemCellDataset
from src.model import StemCellNet
from src.transforms import ValTransform
from src.losses import StainingLoss
from src.train_stage1 import train_stage1, _OWN_CH
from src.train_stage1 import _build_central_ellipse

from _common import (
    TABDIR, SINGLE_W, SEED, OKABE_ITO, update_metrics_json, save_fig,
)
from colour_composite import angular_error_deg

ABLATION_DIR = Path("checkpoints/ablation")
R7_OUT = Path("outputs/paper_recon/r7")
FROZEN_NAMES = {"stage1_f0_best", "stage1_f1_best", "stage1_best", "stage1_last",
                "stage2_f0_best", "stage2_f1_best", "stage2_f0_aug_best", "stage2_f1_aug_best",
                "stage2_rand_best", "stage2_scratch_best", "render_head_f0_best", "render_head_f1_best"}

# variant -> (L1, SSIM, Pearson, supervise_all_channels, raw_bf_input)
VARIANTS = {
    "full":     (0.5, 0.5, 2.0, False, False),
    "l1_heavy": (2.0, 0.5, 0.5, False, False),
    "l1_ssim":  (0.5, 0.5, 0.0, False, False),
    "l1_only":  (1.0, 0.0, 0.0, False, False),
    "allch":    (0.5, 0.5, 2.0, True,  False),
    "raw_bf":   (0.5, 0.5, 2.0, False, True),
}
ORDER = ["full", "l1_heavy", "l1_ssim", "l1_only", "allch", "raw_bf"]
MARKERS = ["gfap", "olig2", "neun"]


def _pearson(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    if a.size < 2:
        return float("nan")
    ac, bc = a - a.mean(), b - b.mean()
    d = np.sqrt((ac * ac).sum() * (bc * bc).sum())
    return float((ac * bc).sum() / d) if d > 1e-12 else float("nan")


def _assert_ablation_only(cfg: Config, ckpt_stem: str) -> None:
    assert "ablation" in cfg.checkpoints_dir.as_posix(), \
        f"GUARDRAIL: checkpoints_dir must be under checkpoints/ablation, got {cfg.checkpoints_dir}"
    assert ckpt_stem not in FROZEN_NAMES, f"GUARDRAIL: refusing to write frozen name {ckpt_stem}"
    assert ckpt_stem.startswith("stage1_"), f"unexpected ablation stem {ckpt_stem}"


@torch.no_grad()
def evaluate_variant(variant: str, ckpt_path: Path, device: torch.device, max_cells: int = 0) -> dict:
    """Fidelity + colour on the true held-out S_test of fold 0."""
    cfg = dataclasses.replace(Config.default(), FOLD=0)
    raw_bf = VARIANTS[variant][4]
    cells = build_cell_inventory(cfg)
    masks = load_mask_cache(cfg)
    test_df = make_split(cells, fold=0, split="test")
    assert set(test_df["sample"].unique()) == {2}, "fold0 S_test must be sample 2"
    if max_cells > 0:
        test_df = test_df.sample(n=min(max_cells, len(test_df)), random_state=SEED).reset_index(drop=True)

    model = StemCellNet(cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    stain_fn = StainingLoss().to(device)  # only _ssim_map used

    ds = StemCellDataset(test_df, cfg, ValTransform(cfg, raw_bf=raw_bf), masks)
    loader = DataLoader(ds, batch_size=cfg.BATCH_SIZE, shuffle=False,
                        num_workers=cfg.NUM_WORKERS, pin_memory=(device.type == "cuda"))

    own_p, ang = [], []
    ch_p = {c: [] for c in MARKERS}
    ch_ssim = {c: [] for c in MARKERS}
    mae_own = []
    for batch in tqdm(loader, desc=f"r7 eval {variant}", unit="batch", leave=False):
        bf = batch["image"][:, 0:1].to(device)
        target = batch["image"][:, 1:4].to(device)
        mask = batch["mask"].to(device)
        pred = model(bf)["staining"]
        ssim_map = stain_fn._ssim_map(pred, target).cpu().numpy()
        a_deg, _ = angular_error_deg(pred.cpu().numpy(), target.cpu().numpy(), mask.cpu().numpy().astype(bool))
        pred_np, tgt_np = pred.cpu().numpy(), target.cpu().numpy()
        m_np = mask.cpu().numpy().astype(bool)
        cls = batch["class_idx"].numpy()
        for b in range(pred_np.shape[0]):
            mm = m_np[b]
            if int(mm.sum()) < 2:
                continue
            oc = _OWN_CH[int(cls[b])]
            own_p.append(_pearson(pred_np[b, oc][mm], tgt_np[b, oc][mm]))
            mae_own.append(float(np.abs(pred_np[b, oc][mm] - tgt_np[b, oc][mm]).mean()))
            for ci, c in enumerate(MARKERS):
                ch_p[c].append(_pearson(pred_np[b, ci][mm], tgt_np[b, ci][mm]))
                ch_ssim[c].append(float(ssim_map[b, ci][mm].mean()))
            if np.isfinite(a_deg[b]):
                ang.append(float(a_deg[b]))
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "variant": variant, "n": len(own_p),
        "pearson_own": float(np.nanmean(own_p)),
        "mae_own": float(np.nanmean(mae_own)),
        "angular_error_deg": float(np.nanmean(ang)),
        **{f"pearson_{c}": float(np.nanmean(ch_p[c])) for c in MARKERS},
        **{f"ssim_{c}": float(np.nanmean(ch_ssim[c])) for c in MARKERS},
    }


def train_variant(variant: str, epochs: int, max_cells: int, device: torch.device) -> Path | None:
    l1, ssim, pear, allch, raw_bf = VARIANTS[variant]
    stem = f"stage1_{variant}"
    out_dir = R7_OUT / variant
    cfg = dataclasses.replace(
        Config.default(),
        FOLD=0,
        EPOCHS_STAGE1=epochs,
        PATIENCE_STAGE1=epochs,          # full window; best-val checkpoint still saved
        STAINING_L1_W=l1, STAINING_SSIM_W=ssim, STAINING_PEARSON_W=pear,
        STAGE1_CKPT_NAME=stem,
        checkpoints_dir=ABLATION_DIR,
        outputs_dir=out_dir,
        NUM_WORKERS=4,
    )
    _assert_ablation_only(cfg, stem)
    ABLATION_DIR.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ABLATION_DIR / f"{stem}.pt"

    print(f"\n[r7] === variant '{variant}' ===  L1={l1} SSIM={ssim} Pearson={pear} "
          f"allch={allch} raw_bf={raw_bf}  epochs={epochs} max_cells={max_cells}")
    print(f"[r7]   checkpoint -> {ckpt_path}   logs -> {out_dir}")
    t0 = time.time()
    train_stage1(cfg, max_cells=max_cells,
                 supervise_all_channels=allch, raw_bf_input=raw_bf)
    print(f"[r7]   trained in {(time.time()-t0)/60:.1f} min")
    return ckpt_path


def fig_ablation(df: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    variants = [v for v in ORDER if v in set(df["variant"])]
    x = np.arange(len(variants))
    fig, axes = plt.subplots(2, 1, figsize=(SINGLE_W, 4.6), sharex=True)
    # top: own Pearson + per-channel; bottom: angular error
    for c, col in [("pearson_own", OKABE_ITO["blue"])]:
        vals = [df.loc[df["variant"] == v, "pearson_own"].values[0] for v in variants]
        bars = axes[0].bar(x, vals, color=[OKABE_ITO["vermillion"] if v == "full" else OKABE_ITO["blue"] for v in variants])
    axes[0].set_ylabel("own-marker Pearson r")
    axes[0].set_ylim(0, 1)
    ang = [df.loc[df["variant"] == v, "angular_error_deg"].values[0] for v in variants]
    axes[1].bar(x, ang, color=[OKABE_ITO["vermillion"] if v == "full" else OKABE_ITO["orange"] for v in variants])
    axes[1].set_ylabel("angular error (deg)")
    axes[1].set_xticks(x); axes[1].set_xticklabels(variants, rotation=30, ha="right", fontsize=6.5)
    fig.suptitle("the ablations ablations (fold 0, 36k, single seed -- qualitative)\nfull = reference (red)", fontsize=7)
    fig.tight_layout()
    save_fig(fig, "F_ablation")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="1 epoch, 600 cells, all 6 paths")
    ap.add_argument("--only", type=str, default="", help="comma-sep subset of variants")
    ap.add_argument("--force", action="store_true", help="retrain even if checkpoint exists")
    ap.add_argument("--eval-only", action="store_true", help="skip training, evaluate existing ablation ckpts")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    epochs = 1 if args.smoke else 20
    max_cells = 600 if args.smoke else 36_000
    eval_max = 600 if args.smoke else 0
    variants = [v.strip() for v in args.only.split(",") if v.strip()] if args.only else ORDER

    print(f"[r7] device={device}  variants={variants}  epochs={epochs}  "
          f"max_cells={max_cells}  {'SMOKE' if args.smoke else 'FULL'}")
    print("[r7] NOTE: l1_heavy is defined here as L1=2.0/SSIM=0.5/Pearson=0.5 (mirror of full); "
          "not present in the original variant table.")

    rows, failed = [], []
    for v in variants:
        try:
            ckpt = ABLATION_DIR / f"stage1_{v}.pt"
            if not args.eval_only:
                if ckpt.exists() and not args.force and not args.smoke:
                    print(f"[r7] {v}: checkpoint exists, skipping training (use --force to retrain)")
                else:
                    ckpt = train_variant(v, epochs, max_cells, device)
            assert ckpt.exists(), f"no checkpoint for {v}"
            res = evaluate_variant(v, ckpt, device, max_cells=eval_max)
            res["qualitative_single_seed"] = True
            rows.append(res)
            print(f"[r7] {v}: own_P={res['pearson_own']:.4f}  angular={res['angular_error_deg']:.2f}deg  "
                  f"MAE_own={res['mae_own']:.4f}  (n={res['n']:,})")
        except Exception as e:
            failed.append(v)
            print(f"[r7] !! variant '{v}' FAILED: {e}")
            traceback.print_exc()

    if not rows:
        print("[r7] no variants produced results.")
        return

    df = pd.DataFrame(rows)
    tag = "_smoke" if args.smoke else ""
    df.round(4).to_csv(TABDIR / f"T5_ablation{tag}.csv", index=False)
    print(f"\n[r7] wrote {TABDIR / f'T5_ablation{tag}.csv'}")

    if not args.smoke:
        update_metrics_json("r7", {
            "variants": {r["variant"]: {k: v for k, v in r.items() if k != "variant"} for r in rows},
            "schedule": {"fold": 0, "epochs": epochs, "max_cells": max_cells, "seed": SEED,
                         "label": "qualitative, single-seed"},
            "l1_heavy_definition": "L1=2.0, SSIM=0.5, Pearson=0.5 (mirror of full)",
            "centrepiece_note": "full vs l1_heavy: angular error vs own-marker Pearson trade-off.",
        })
        fig_ablation(df)
        # watched contrast
        if {"full", "l1_heavy"}.issubset(set(df["variant"])):
            f = df[df["variant"] == "full"].iloc[0]; h = df[df["variant"] == "l1_heavy"].iloc[0]
            print("\n[r7] === WATCHED CONTRAST: full vs l1_heavy ===")
            print(f"  full:     own_P={f['pearson_own']:.4f}  angular={f['angular_error_deg']:.2f}deg")
            print(f"  l1_heavy: own_P={h['pearson_own']:.4f}  angular={h['angular_error_deg']:.2f}deg")
            dP = h['pearson_own'] - f['pearson_own']; dA = h['angular_error_deg'] - f['angular_error_deg']
            print(f"  delta(l1_heavy - full): Pearson {dP:+.4f}, angular {dA:+.2f}deg  "
                  f"-> {'colour bought at correlation cost' if (dA < 0 and dP < 0) else 'no clean trade-off' }")

    if failed:
        print(f"\n[r7] variants that FAILED: {failed}")
    print("[r7] done. checkpoints in checkpoints/ablation/ only; paper/assets/v2 untouched (v3 freeze after review).")


if __name__ == "__main__":
    main()
