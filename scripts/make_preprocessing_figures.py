"""Publication figures: brightfield before vs after preprocessing (3x3 each).

Produces two 300-dpi figures under outputs/article/:
    fig_raw_3x3.png           -- native raw BF, shared [0,255] scale (batch effect visible)
    fig_preprocessed_3x3.png  -- ValTransform BF path, shared z-score scale (+/-3), padding boxed

Rows  = cell lines (Astrocyte, Neuron, Oligodendrocyte).
Columns = that line's three time points, ordered by rank: a->12h/1d/2d,
n->1d/3d/5d, o->1d/2d/3d.

Honesty constraints (do not "improve" these -- they are what make the before/after real):
  - the SAME nine cells appear in both figures (selected once, up front, reused);
  - cells are chosen at RANDOM with a fixed --seed, one per (class, time_label),
    with NO filtering/ranking on quality or mask_ok;
  - RAW panels use vmin=0/vmax=255, native resolution, no per-panel stretch/resize
    (dish-to-dish brightness variation is the point);
  - PREPROCESSED panels share one symmetric scale (vmin=-3/vmax=+3) + one colorbar
    (that shared scale is what shows the panels became mutually comparable);
  - a dashed box marks where the native image sits in the 64x64 canvas (padding visible).

This is figure-generation only: it never imports/touches the model, training, or eval.

Run from project root:
    python scripts/make_preprocessing_figures.py [--seed 0]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

sys.path.insert(0, ".")

from src.config import Config
from src.dataset import load_gray, build_cell_inventory
from src.transforms import center_pad, standardize_bf

# Time-point ordering per lineage (rank 0 = earliest).
TIME_RANK_MAP: dict[str, dict[str, int]] = {
    "a": {"12h": 0, "1d": 1, "2d": 2},
    "n": {"1d": 0,  "3d": 1, "5d": 2},
    "o": {"1d": 0,  "2d": 1, "3d": 2},
}

CLASS_ORDER = ["a", "n", "o"]          # rows, top -> bottom
Z_LIM = 3.0                            # symmetric z-score display limit
_MEAN_TOL = 1e-4                       # |mean| tolerance for the ~0 sanity check
_STD_TOL = 1e-3                        # |std - 1| tolerance for the ~1 sanity check


def ordered_timepoints(class_letter: str) -> list[str]:
    """Time labels for a class, ordered by rank -- straight from TIME_RANK_MAP."""
    return [tl for tl, _ in sorted(TIME_RANK_MAP[class_letter].items(), key=lambda kv: kv[1])]


def preprocess_bf(gray_uint8: np.ndarray, pad: int) -> np.ndarray:
    """Exact ValTransform BF sub-path: /255 -> center_pad(reflect) -> standardize_bf.

    center_pad + standardize_bf act on the BF plane independently of the marker
    channels, so this reproduces image[0] from ValTransform byte-for-byte without
    needing the fluorescence channels or the full dataset/transform objects.
    """
    bf = gray_uint8.astype(np.float32) / 255.0
    bf = center_pad(bf, pad, "reflect")
    return standardize_bf(bf)


def native_region_bounds(h: int, w: int, pad: int) -> tuple[int, int, int, int]:
    """(row0, col0, h_ext, w_ext): where the native image sits in the pad x pad canvas.

    Mirrors center_pad: centre-crop an axis that exceeds pad (native then fills the
    whole axis), otherwise centre-pad it. `//2` matches center_pad's before-split.
    """
    if h > pad:
        row0, h_ext = 0, pad
    else:
        row0, h_ext = (pad - h) // 2, h
    if w > pad:
        col0, w_ext = 0, pad
    else:
        col0, w_ext = (pad - w) // 2, w
    return row0, col0, h_ext, w_ext


def select_cells(inv, seed: int) -> list:
    """One random cell per (class, time_label), fixed order, fixed seed.

    No filtering/ranking of any kind -- the draw is auditable and reproducible.
    Returns a list of 9 DataFrame rows in row-major (class, timepoint) order.
    """
    rng = np.random.default_rng(seed)
    selected = []
    for cl in CLASS_ORDER:
        for tl in ordered_timepoints(cl):
            sub = inv[(inv["class"] == cl) & (inv["time_label"] == tl)]
            if len(sub) == 0:
                raise RuntimeError(f"No cells found for class={cl!r} time_label={tl!r}")
            pos = int(rng.integers(0, len(sub)))   # random positional pick, no ranking
            selected.append(sub.iloc[pos])
    return selected


def _panel_note(ax, text: str) -> None:
    """Small annotation box, top-left inside a panel."""
    ax.text(0.03, 0.97, text, transform=ax.transAxes, fontsize=6.5,
            va="top", ha="left", color="black",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.5",
                      alpha=0.8, lw=0.4))


def make_raw_figure(selected, cfg, seed: int, out_path: Path) -> None:
    """3x3 native raw BF on a shared [0,255] scale -- brightness variation left intact."""
    fig, axes = plt.subplots(3, 3, figsize=(10, 10), constrained_layout=True)
    for i, cl in enumerate(CLASS_ORDER):
        cls_name = cfg.CLASS_NAMES[cfg.CLASS_TO_IDX[cl]]
        tps = ordered_timepoints(cl)
        for j, tl in enumerate(tps):
            row = selected[i * 3 + j]
            gray = load_gray(row["bf_path"])          # uint8 (H, W), native
            h, w = gray.shape
            ax = axes[i, j]
            # native resolution, shared scale, NO stretch / NO resize / NO autoscale
            ax.imshow(gray, cmap="gray", vmin=0, vmax=255,
                      interpolation="nearest", aspect="equal")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(tl, fontsize=10)
            _panel_note(ax, f"{h}x{w} px\n" fr"$\mu$={gray.mean():.1f}  $\sigma$={gray.std():.1f}")
            if j == 0:
                ax.set_ylabel(cls_name, fontsize=11, fontweight="bold")

    sm = ScalarMappable(norm=Normalize(vmin=0, vmax=255), cmap="gray")
    cbar = fig.colorbar(sm, ax=axes, shrink=0.85, aspect=30, pad=0.02)
    cbar.set_label("Raw brightfield intensity (8-bit)", fontsize=9)

    fig.suptitle(
        "Raw brightfield -- before preprocessing  (seed="
        f"{seed}; shared display scale 0-255, native resolution)\n"
        "Same nine cells as the preprocessed figure. Panels are NOT individually "
        "stretched -- the dish-to-dish brightness spread is the batch effect.",
        fontsize=10.5,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out_path}")


def make_preprocessed_figure(selected, cfg, seed: int, out_path: Path) -> list[tuple[float, float]]:
    """3x3 ValTransform-BF on a shared +/-3 z-score scale; padding boxed. Returns per-panel (mean,std)."""
    pad = cfg.PAD_SIZE
    fig, axes = plt.subplots(3, 3, figsize=(10, 10), constrained_layout=True)
    panel_stats: list[tuple[float, float]] = []
    for i, cl in enumerate(CLASS_ORDER):
        cls_name = cfg.CLASS_NAMES[cfg.CLASS_TO_IDX[cl]]
        tps = ordered_timepoints(cl)
        for j, tl in enumerate(tps):
            row = selected[i * 3 + j]
            gray = load_gray(row["bf_path"])
            h, w = gray.shape
            z = preprocess_bf(gray, pad)              # (64, 64) z-scored, ValTransform BF path
            m, s = float(z.mean()), float(z.std())
            panel_stats.append((m, s))

            ax = axes[i, j]
            ax.imshow(z, cmap="gray", vmin=-Z_LIM, vmax=Z_LIM,
                      interpolation="nearest", aspect="equal")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(tl, fontsize=10)
            _panel_note(ax, fr"$\mu$={m:+.2f}  $\sigma$={s:.2f}")

            # dashed box: native extent inside the 64x64 canvas (padding made visible)
            r0, c0, hx, wx = native_region_bounds(h, w, pad)
            ax.add_patch(Rectangle((c0 - 0.5, r0 - 0.5), wx, hx, fill=False,
                                   edgecolor="red", linestyle="--", linewidth=1.1))
            if j == 0:
                ax.set_ylabel(cls_name, fontsize=11, fontweight="bold")

    sm = ScalarMappable(norm=Normalize(vmin=-Z_LIM, vmax=Z_LIM), cmap="gray")
    cbar = fig.colorbar(sm, ax=axes, shrink=0.85, aspect=30, pad=0.02)
    cbar.set_label("Per-image z-score (shared scale)", fontsize=9)

    fig.suptitle(
        "After preprocessing -- center-pad(64, reflect) + per-image z-score  "
        f"(seed={seed}; ValTransform BF path)\n"
        "One shared +/-3 scale + colorbar => panels are now mutually comparable. "
        "Dashed box = native image extent (outside it = reflect padding).",
        fontsize=10.5,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out_path}")
    return panel_stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0, help="RNG seed for cell selection (default 0)")
    args = ap.parse_args()

    cfg = Config.default()
    out_dir = cfg.outputs_dir / "article"

    print("=" * 70)
    print("PREPROCESSING FIGURES -- before/after brightfield (3x3)")
    print("=" * 70)
    print(f"  seed        : {args.seed}")
    print(f"  PAD_SIZE    : {cfg.PAD_SIZE}")
    print(f"  output dir  : {out_dir}")

    inv = build_cell_inventory(cfg)
    print(f"  inventory   : {len(inv):,} cells")

    selected = select_cells(inv, args.seed)

    print("\n  Selected nine cells (one random cell per class x time_label):")
    print(f"  {'row':>3}  {'class':<12} {'time':<5} {'sample':>6}  cell_id")
    print("  " + "-" * 46)
    for k, row in enumerate(selected):
        cls_name = cfg.CLASS_NAMES[cfg.CLASS_TO_IDX[row['class']]]
        print(f"  {k:>3}  {cls_name:<12} {row['time_label']:<5} "
              f"{int(row['sample']):>6}  {row['cell_id']}")

    print("\n  Rendering figures ...")
    make_raw_figure(selected, cfg, args.seed, out_dir / "fig_raw_3x3.png")
    stats = make_preprocessed_figure(selected, cfg, args.seed,
                                     out_dir / "fig_preprocessed_3x3.png")

    # --- sanity check: preprocessed panels must be mean~0 / std~1 (proves
    #     standardize_bf hit the right channel) ---
    print("\n  Preprocessed-panel z-score sanity (expect mean~0, std~1):")
    all_ok = True
    for k, (m, s) in enumerate(stats):
        mean_ok = abs(m) < _MEAN_TOL
        std_ok = abs(s - 1.0) < _STD_TOL
        degenerate = (s == 0.0)     # uniform image -> standardize_bf returns zeros
        flag = "OK" if (mean_ok and std_ok) else ("DEGENERATE(uniform)" if degenerate else "OFF")
        all_ok &= (mean_ok and std_ok)
        print(f"    panel {k}: mean={m:+.2e}  std={s:.6f}  [{flag}]")
    print(f"\n  z-score sanity: {'ALL PANELS mean~0 / std~1' if all_ok else 'SEE FLAGS ABOVE'}")
    print("=" * 70)
    print("DONE -- figures in", out_dir)
    print("=" * 70)


if __name__ == "__main__":
    main()
