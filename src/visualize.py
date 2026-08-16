from __future__ import annotations
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm as mpl_cm


def colorize_markers(
    gfap: np.ndarray,
    olig2: np.ndarray,
    neun: np.ndarray,
) -> np.ndarray:
    """Composite three single-channel maps into one RGB image.

    Colour convention:
        GFAP  → green   (0, 255, 0)
        Olig2 → yellow  (255, 255, 0)
        NeuN  → red     (255, 0,   0)

    Inputs are float32 (H, W) in [0, 1].
    Returns uint8 (H, W, 3) RGB.
    Never call this during training; display only.
    """
    r = np.clip(olig2 + neun,  0.0, 1.0)
    g = np.clip(gfap  + olig2, 0.0, 1.0)
    b = np.zeros_like(gfap)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def show_cell(
    bf: np.ndarray,
    true_markers: np.ndarray,
    pred_markers: np.ndarray,
    mask: np.ndarray,
    title: str = "",
    save_path: str | Path | None = None,
) -> None:
    """Four-panel plot: brightfield | true markers | predicted markers | mask overlay.

    bf:           float32 (H, W)     standardised brightfield
    true_markers: float32 (3, H, W)  ground-truth [GFAP, Olig2, NeuN]
    pred_markers: float32 (3, H, W)  model predictions
    mask:         bool    (H, W)     Otsu foreground

    Same display convention as train_stage1._save_panels (BF min-max stretch +
    colorize_markers); adapted here to a single-cell, array-in call signature
    with an added mask-overlay panel.
    """
    bf_disp = bf.astype(np.float32)
    bf_disp = (bf_disp - bf_disp.min()) / (bf_disp.max() - bf_disp.min() + 1e-8)
    true_rgb = colorize_markers(true_markers[0], true_markers[1], true_markers[2])
    pred_rgb = colorize_markers(pred_markers[0], pred_markers[1], pred_markers[2])

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    axes[0].imshow(bf_disp, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("BF (input)", fontsize=9)
    axes[1].imshow(true_rgb)
    axes[1].set_title("True markers", fontsize=9)
    axes[2].imshow(pred_rgb)
    axes[2].set_title("Pred markers", fontsize=9)
    axes[3].imshow(bf_disp, cmap="gray", vmin=0, vmax=1)
    axes[3].contour(mask.astype(float), levels=[0.5], colors="red", linewidths=1.2)
    axes[3].set_title("Mask overlay", fontsize=9)
    for ax in axes:
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
