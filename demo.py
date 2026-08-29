"""Reconstruct three marker maps from one brightfield image.

Loads a frozen fold, runs it on the sample cell bundled with this repository, and
writes demo_output.png: the brightfield input, the three predicted marker maps, and
the three real ones for comparison. Prints the within-cell Pearson correlation of
each prediction, and the shape-prior null on the same cell, so the numbers can be
read the way the paper reads them -- against a floor rather than against 1.0.

    python demo.py                       # fold 0, the bundled sample
    python demo.py --fold 1
    python demo.py --npz other_cell.npz
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import torch

from src.model import Config, StemCellNet, cell_mask, center_pad, robust_normalize, standardize_bf

MARKERS = ("GFAP", "Olig2", "NeuN")


def load_fold(fold: int, cfg: Config) -> StemCellNet:
    """Load a frozen replicate-swap fold, dropping the trainer's auxiliary heads."""
    path = f"checkpoints/model_fold{fold}.pt"
    ckpt = torch.load(path, map_location="cpu")
    model = StemCellNet(cfg).eval()
    state = {k: v for k, v in ckpt["model_state_dict"].items()
             if k.startswith(("encoder.", "decoder."))}
    model.load_state_dict(state, strict=True)
    print(f"loaded {path}  (epoch {ckpt.get('epoch', '?')})")
    return model


def prepare(npz_path: str, cfg: Config):
    """Apply the paper's validation preprocessing: pad, z-score BF, robust-normalise."""
    z = np.load(npz_path, allow_pickle=True)
    planes = [z["brightfield"], z["gfap"], z["olig2"], z["neun"]]
    gray = [p if p.ndim == 2 else cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) for p in planes]

    mask, mask_ok = cell_mask(gray[0], cfg)
    image = np.stack(gray, 0).astype(np.float32)

    # Where the acquired pixels land on the padded canvas. The cell is smaller
    # than the network input and is reflect-padded to fit, which mirrors a strip
    # of it across each border; those pixels sit outside the mask and are never
    # scored, so the figure below crops back to this region rather than showing
    # a mirrored copy of the cell as though it were a prediction.
    h, w = mask.shape
    h, w = min(h, cfg.PAD_SIZE), min(w, cfg.PAD_SIZE)
    crop = (slice((cfg.PAD_SIZE - h) // 2, (cfg.PAD_SIZE - h) // 2 + h),
            slice((cfg.PAD_SIZE - w) // 2, (cfg.PAD_SIZE - w) // 2 + w))

    image = center_pad(image, cfg.PAD_SIZE, "reflect")
    mask = center_pad(mask, cfg.PAD_SIZE, "constant", constant_value=False)

    image[0] = standardize_bf(image[0])
    for c in (1, 2, 3):
        image[c] = robust_normalize(image[c], cfg.NORM_LO_PCT, cfg.NORM_HI_PCT)

    return (image, mask.astype(bool), mask_ok, str(z["lineage"]),
            str(z["time_point"]), crop)


def pearson_in_mask(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    x, y = a[mask].astype(np.float64), b[mask].astype(np.float64)
    if x.std() < 1e-8 or y.std() < 1e-8:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def panel(img: np.ndarray) -> np.ndarray:
    """Scale one plane to 0-255 for display only; never used for scoring."""
    lo, hi = float(img.min()), float(img.max())
    out = (img - lo) / (hi - lo) if hi > lo else np.zeros_like(img)
    return (out * 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fold", type=int, default=0, choices=(0, 1))
    ap.add_argument("--npz", default="data/sample_cell.npz")
    ap.add_argument("--out", default="demo_output.png")
    args = ap.parse_args()

    cfg = Config()
    image, mask, mask_ok, lineage, time_point, crop = prepare(args.npz, cfg)
    model = load_fold(args.fold, cfg)

    with torch.no_grad():
        pred = model(torch.from_numpy(image[None, 0:1]))["staining"][0].numpy()

    real = image[1:4]
    print(f"\ncell: {lineage}, {time_point}   mask {mask.sum()} px"
          f"{'' if mask_ok else '  (mask flagged low quality)'}")

    # The shape prior: a blurred silhouette that knows nothing about which cell
    # this is. It is the rung the reconstruction has to clear to mean anything.
    prior = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 2.0)

    print(f"\n{'marker':<8}{'model':>9}{'shape prior':>14}{'gain':>8}")
    for i, name in enumerate(MARKERS):
        rho = pearson_in_mask(pred[i], real[i], mask)
        rho_prior = pearson_in_mask(prior, real[i], mask)
        print(f"{name:<8}{rho:>9.3f}{rho_prior:>14.3f}{rho - rho_prior:>+8.3f}")

    print("\nOne cell is an illustration, not evidence: the paper's numbers are\n"
          "means over 120,924 cells (see results/RESULTS.md).")

    # Scores above used the full padded arrays, as the paper does. Only the
    # display is cropped, to the acquired region.
    top = [panel(image[0][crop])] + [panel(pred[i][crop]) for i in range(3)]
    bot = [panel(prior[crop])] + [panel(real[i][crop]) for i in range(3)]
    grid = np.vstack([np.hstack(top), np.hstack(bot)])
    cell_h, cell_w = top[0].shape

    # Nearest-neighbour upscale: keeps every pixel honest while making the panel
    # large enough to read. Labels go in a margin, never over the data.
    k = 4
    grid = cv2.resize(grid, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
    grid = cv2.cvtColor(grid, cv2.COLOR_GRAY2BGR)
    pad_t, pad_l = 22, 96
    canvas = np.zeros((grid.shape[0] + pad_t, grid.shape[1] + pad_l, 3), np.uint8)
    canvas[pad_t:, pad_l:] = grid

    side = cell_w * k
    font, sc, col = cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235)
    for j, name in enumerate(("brightfield",) + MARKERS):
        cv2.putText(canvas, name, (pad_l + j * side + 6, 15), font, sc, col, 1, cv2.LINE_AA)
    row = cell_h * k
    for i, name in enumerate(("predicted", "real")):
        cv2.putText(canvas, name, (6, pad_t + i * row + row // 2), font, sc, col, 1, cv2.LINE_AA)
    # the bottom-left panel is the null, not a real capture -- say so inside it
    cv2.putText(canvas, "shape prior (null)", (pad_l + 6, pad_t + row + 18), font, 0.36,
                (170, 170, 170), 1, cv2.LINE_AA)

    cv2.imwrite(args.out, canvas)
    print(f"\nwrote {args.out}  ({canvas.shape[1]}x{canvas.shape[0]})  top row is the "
          f"reconstruction,\nbottom row the real captures, shape-prior null in the "
          f"first column.")


if __name__ == "__main__":
    main()
