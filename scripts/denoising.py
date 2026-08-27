"""The denoising claim, made quantitative (or dropped).

Purely descriptive, no green-light gate. Computes, per cell, the radially-
averaged power spectral density (PSD) of the real vs predicted own-marker
map (whole image), background-region noise std (outside the outer
measurement ellipse), and the high-frequency energy fraction above a stated
cutoff. If the spectra come out similar, the report must say the denoising
claim is not supported.

Run from project root:
    python scripts/denoising.py [--max-cells N]
"""
from __future__ import annotations

import argparse
import dataclasses
import sys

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
from src.train_stage1 import _OWN_CH, _build_central_ellipse

from _common import (
    PERCELDIR, TABDIR, SEED, SINGLE_W, OKABE_ITO,
    update_metrics_json, save_fig,
)

IDX_TO_CLASS = {0: "a", 1: "n", 2: "o"}
HIGH_FREQ_CUTOFF_FRAC = 0.5   # fraction of Nyquist radius; stated explicitly in the caption/report


def _radial_bins(size: int) -> tuple[np.ndarray, int]:
    cy, cx = size / 2.0, size / 2.0
    Y, X = np.indices((size, size))
    r = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    r_int = r.round().astype(np.int64)
    r_max = int(r_int.max())
    return r_int, r_max


def radial_profile(power2d: np.ndarray, r_int: np.ndarray, r_max: int) -> np.ndarray:
    """Mean power per integer radius bin, 0..r_max."""
    sums = np.bincount(r_int.ravel(), weights=power2d.ravel(), minlength=r_max + 1)
    counts = np.bincount(r_int.ravel(), minlength=r_max + 1)
    return sums / np.maximum(counts, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-cells", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[r6] device={device}")

    P = Config.default().PAD_SIZE
    r_int, r_max = _radial_bins(P)
    freqs = np.arange(r_max + 1)
    cutoff_idx = int(round(HIGH_FREQ_CUTOFF_FRAC * r_max))

    rows = []
    profiles_real, profiles_pred = [], []

    for fold in (0, 1):
        cfg = dataclasses.replace(Config.default(), FOLD=fold)
        cells = build_cell_inventory(cfg)
        masks = load_mask_cache(cfg)
        test_df = make_split(cells, fold=fold, split="test")
        if args.max_cells > 0:
            test_df = test_df.sample(n=min(args.max_cells, len(test_df)), random_state=SEED).reset_index(drop=True)

        ckpt_path = cfg.checkpoints_dir / f"stage1_f{fold}_best.pt"
        model = StemCellNet(cfg).to(device)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        outer_ell = _build_central_ellipse(cfg.PAD_SIZE, cfg.ELLIPSE_OUTER_R)
        bg_region = ~outer_ell

        ds = StemCellDataset(test_df, cfg, ValTransform(cfg), masks)
        loader = DataLoader(ds, batch_size=cfg.BATCH_SIZE, shuffle=False,
                            num_workers=cfg.NUM_WORKERS, pin_memory=(device.type == "cuda"))

        with torch.no_grad():
            for batch in tqdm(loader, desc=f"r6 fold{fold}", unit="batch"):
                bf     = batch["image"][:, 0:1].to(device)
                target = batch["image"][:, 1:4].numpy()
                pred   = model(bf)["staining"].cpu().numpy()
                class_idx = batch["class_idx"].numpy()
                B = pred.shape[0]
                for b in range(B):
                    own_ch = _OWN_CH[int(class_idx[b])]
                    real_img = target[b, own_ch]
                    pred_img = pred[b, own_ch]

                    pow_real = np.abs(np.fft.fftshift(np.fft.fft2(real_img))) ** 2
                    pow_pred = np.abs(np.fft.fftshift(np.fft.fft2(pred_img))) ** 2
                    prof_real = radial_profile(pow_real, r_int, r_max)
                    prof_pred = radial_profile(pow_pred, r_int, r_max)
                    profiles_real.append(prof_real)
                    profiles_pred.append(prof_pred)

                    hf_real = prof_real[cutoff_idx:].sum() / max(prof_real.sum(), 1e-12)
                    hf_pred = prof_pred[cutoff_idx:].sum() / max(prof_pred.sum(), 1e-12)

                    bg_std_real = float(real_img[bg_region].std())
                    bg_std_pred = float(pred_img[bg_region].std())

                    rows.append({
                        "fold": fold, "class": IDX_TO_CLASS[int(class_idx[b])],
                        "hf_energy_frac_real": float(hf_real), "hf_energy_frac_pred": float(hf_pred),
                        "bg_std_real": bg_std_real, "bg_std_pred": bg_std_pred,
                    })
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    percell_path = PERCELDIR / "r6_denoise.pkl.gz"
    df.to_pickle(percell_path)
    print(f"[r6] wrote {percell_path} ({len(df):,} cells)")

    profiles_real = np.stack(profiles_real)   # [N, r_max+1]
    profiles_pred = np.stack(profiles_pred)

    mean_real = profiles_real.mean(axis=0)
    mean_pred = profiles_pred.mean(axis=0)
    q25_real, q75_real = np.percentile(profiles_real, [25, 75], axis=0)
    q25_pred, q75_pred = np.percentile(profiles_pred, [25, 75], axis=0)

    print("\n[r6] === descriptive summary (no green-light) ===")
    print(f"  background noise std: real={df['bg_std_real'].mean():.4f}  "
         f"pred={df['bg_std_pred'].mean():.4f}  "
         f"(pred {'LOWER' if df['bg_std_pred'].mean() < df['bg_std_real'].mean() else 'NOT lower'} "
         f"-- {'supports' if df['bg_std_pred'].mean() < df['bg_std_real'].mean() else 'does NOT support'} denoising claim)")
    print(f"  high-freq energy fraction (cutoff={HIGH_FREQ_CUTOFF_FRAC:.2f} x Nyquist): "
         f"real={df['hf_energy_frac_real'].mean():.4f}  pred={df['hf_energy_frac_pred'].mean():.4f}")
    ratio_db = 10 * np.log10(mean_pred.sum() / mean_real.sum())
    print(f"  total spectral power ratio (pred/real): {ratio_db:.2f} dB")

    denoise_supported = (df["bg_std_pred"].mean() < df["bg_std_real"].mean() and
                         df["hf_energy_frac_pred"].mean() < df["hf_energy_frac_real"].mean())
    print(f"  denoising claim: {'SUPPORTED by both bg-std and high-freq-fraction' if denoise_supported else 'NOT CLEARLY SUPPORTED -- report spectra as similar, consider dropping the claim'}")

    r6_metrics = {
        "bg_std_real_mean": float(df["bg_std_real"].mean()),
        "bg_std_pred_mean": float(df["bg_std_pred"].mean()),
        "hf_energy_frac_real_mean": float(df["hf_energy_frac_real"].mean()),
        "hf_energy_frac_pred_mean": float(df["hf_energy_frac_pred"].mean()),
        "hf_cutoff_frac_of_nyquist": HIGH_FREQ_CUTOFF_FRAC,
        "total_power_ratio_db_pred_over_real": float(ratio_db),
        "denoising_claim_supported": bool(denoise_supported),
        "note": "descriptive phase, no green-light. bg region = outside ELLIPSE_OUTER_R.",
    }
    update_metrics_json("r6", r6_metrics)

    agg_df = pd.DataFrame({
        "spatial_freq_bin": freqs,
        "mean_power_real": mean_real, "mean_power_pred": mean_pred,
        "q25_real": q25_real, "q75_real": q75_real,
        "q25_pred": q25_pred, "q75_pred": q75_pred,
    })
    agg_path = TABDIR / "T_r6_denoise_psd.csv"
    agg_df.round(6).to_csv(agg_path, index=False)
    print(f"[r6] wrote {agg_path}")

    print("\n[r6] plotting F_denoise ...")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(SINGLE_W, 2.6))
    ax.plot(freqs, mean_real, color=OKABE_ITO["black"], label="real")
    ax.fill_between(freqs, q25_real, q75_real, color=OKABE_ITO["black"], alpha=0.15)
    ax.plot(freqs, mean_pred, color=OKABE_ITO["blue"], label="predicted")
    ax.fill_between(freqs, q25_pred, q75_pred, color=OKABE_ITO["blue"], alpha=0.15)
    ax.set_yscale("log")
    ax.set_xlabel("spatial frequency bin (radial, 0=DC)")
    ax.set_ylabel("mean power (log scale)")
    ax.axvline(cutoff_idx, color="gray", ls=":", lw=0.7, label=f"HF cutoff ({HIGH_FREQ_CUTOFF_FRAC}x Nyquist)")
    ax.legend(fontsize=6)
    ax.set_title("the denoising analysis: radial PSD, real vs predicted (IQR band)", fontsize=8)
    fig.tight_layout()
    save_fig(fig, "F_denoise")
    print("[r6] done.")


if __name__ == "__main__":
    main()
