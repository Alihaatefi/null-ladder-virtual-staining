"""Building blocks shared by the image-level analyses.

`prepare.py` stores every cell once as padded 8-bit planes; the functions here read that
store, apply the preprocessing of `src/model.py` to a batch of cells and score batches
on the GPU (or the CPU). A score is always returned as the signed within-mask Pearson
correlation r. The paper's score is rho = |r|, taken cell by cell before any average, so
the tables keep r and the reader takes the absolute value.

Channel order everywhere: GFAP = 0, Olig2 = 1, NeuN = 2.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model import Config, StemCellNet, _build_central_ellipse  # noqa: E402

STORE = ROOT / "cache" / "planes"
MARKERS = ("gfap", "olig2", "neun")
CLASSES = ("a", "n", "o")                      # astrocyte, neuron, oligodendrocyte cultures
OWN = {"a": 0, "n": 2, "o": 1}                 # the marker each culture is supervised on
TEST_REPLICATE = {0: 2, 1: 1}                  # fold -> the replicate it is tested on
SIGMA = 2.0                                    # blur of the reported shape prior, in pixels
SIGMAS = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
SEED = 42


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Cells:
    """One prepared set of cells: `main` (120,924 cells) or `independent` (86,632)."""

    def __init__(self, name: str) -> None:
        folder = STORE / name
        if not (folder / "meta.csv.gz").exists():
            raise SystemExit(f"{folder} not found. Run first:  python -m analyses.prepare")
        self.planes = np.load(folder / "planes.npy", mmap_mode="r")      # uint8 [N, 4, 64, 64]
        self.mask = np.load(folder / "mask.npy", mmap_mode="r")          # bool  [N, 64, 64]
        self.meta = pd.read_csv(folder / "meta.csv.gz", dtype={"cell_id": str})

    def __len__(self) -> int:
        return len(self.meta)

    def fold_index(self, fold: int) -> np.ndarray:
        """Rows of the held-out replicate of one fold, in inventory order."""
        return np.flatnonzero(self.meta["sample"].to_numpy() == TEST_REPLICATE[fold])

    def batch(self, rows: np.ndarray, raw_bf: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(brightfield [n,64,64], markers [n,3,64,64], mask [n,64,64]) after preprocessing."""
        x = np.asarray(self.planes[rows]).astype(np.float32) / 255.0
        bf = x[:, 0]
        if not raw_bf:
            mu = bf.mean(axis=(1, 2), keepdims=True)
            sd = bf.std(axis=(1, 2), keepdims=True)
            bf = np.where(sd < 1e-6, 0.0, (bf - mu) / np.maximum(sd, 1e-6)).astype(np.float32)
        real = x[:, 1:4]
        lo, hi = np.percentile(real, [1.0, 99.0], axis=(2, 3), keepdims=True)
        lo, hi = lo.astype(np.float64), hi.astype(np.float64)
        flat = hi <= lo
        span = np.where(flat, 1.0, hi - lo)
        real = np.where(flat, 0.0, (np.clip(real, lo, hi) - lo) / span).astype(np.float32)
        return bf, real, np.asarray(self.mask[rows])


def load_net(path: Path, dev: torch.device) -> StemCellNet:
    """A trained network from any checkpoint of this project."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("model_state_dict", state.get("model", state))
    net = StemCellNet(Config.default())
    keep = net.state_dict().keys()
    missing = [k for k in keep if k not in state]
    if missing:
        raise KeyError(f"{path}: missing weights {missing[:3]}")
    net.load_state_dict({k: state[k] for k in keep})
    return net.to(dev).eval()


def main_net(fold: int, dev: torch.device) -> StemCellNet:
    return load_net(ROOT / "checkpoints" / f"model_fold{fold}.pt", dev)


def tensor(a: np.ndarray, dev: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a)).to(dev)


def masked_r(a: torch.Tensor, b: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Signed Pearson correlation of a and b over the pixels of m; the last two axes are the image."""
    m = m.double()
    n = m.sum((-2, -1), keepdim=True)
    a, b = a.double(), b.double()
    ac = (a - (a * m).sum((-2, -1), keepdim=True) / n.clamp(min=1)) * m
    bc = (b - (b * m).sum((-2, -1), keepdim=True) / n.clamp(min=1)) * m
    d = torch.sqrt((ac * ac).sum((-2, -1)) * (bc * bc).sum((-2, -1)))
    r = (ac * bc).sum((-2, -1)) / d.clamp(min=1e-12)
    return torch.where((d > 1e-12) & (n[..., 0, 0] >= 2), r, torch.full_like(r, float("nan")))


def own_masks_r(pred: torch.Tensor, m_i: torch.Tensor, real_j: torch.Tensor, m_j: torch.Tensor) -> torch.Tensor:
    """The shuffled pairing: each image keeps only its own cell's mask, correlated over the union."""
    return masked_r(pred * m_i, real_j * m_j, m_i | m_j)


def masked_mean(a: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    m = m.double()
    return (a.double() * m).sum((-2, -1)) / m.sum((-2, -1))


def masked_std(a: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    mu = masked_mean(a, m)[..., None, None]
    return torch.sqrt(masked_mean((a.double() - mu) ** 2, m))


def blur_kernel(sigma: float) -> np.ndarray:
    """The 1-D kernel of scipy.ndimage.gaussian_filter at its default truncation (4 sigma)."""
    radius = int(4.0 * sigma + 0.5)
    x = np.arange(-radius, radius + 1)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def blur(m: torch.Tensor, sigma: float) -> torch.Tensor:
    """Gaussian blur of [n,64,64] masks, equal to scipy's gaussian_filter with its 'reflect' border."""
    k = torch.tensor(blur_kernel(sigma), dtype=torch.float64, device=m.device)
    r = (len(k) - 1) // 2
    x = m.double()
    for axis in (1, 2):
        # scipy 'reflect' repeats the edge pixel: (d c b a | a b c d | d c b a)
        before = x.narrow(axis, 0, r).flip(axis)
        after = x.narrow(axis, x.shape[axis] - r, r).flip(axis)
        x = (torch.cat([before, x, after], dim=axis).unfold(axis, len(k), 1) @ k).float().double()
    return x.float()                           # single precision after each axis, as scipy does here


def background(dev: torch.device) -> torch.Tensor:
    """Pixels outside the outer disk (radius 28 px): no cell, hence no signal."""
    cfg = Config.default()
    return tensor(~_build_central_ellipse(cfg.PAD_SIZE, cfg.ELLIPSE_OUTER_R), dev)


def noise_ceiling(real: torch.Tensor, m: torch.Tensor, bg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(in-mask SD of the real map, SD of its background)."""
    return masked_std(real, m), masked_std(real, bg.expand_as(m))


def write_table(df: pd.DataFrame, name: str, out: Path, decimals: int = 5) -> None:
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fine = {c: 8 for c in df.columns if c.startswith("hf_")}       # shares of order 1e-4
    digits = {c: fine.get(c, decimals) for c in df.columns}
    df.round(digits).to_csv(path, index=False, compression={"method": "gzip", "mtime": 0} if name.endswith(".gz") else None,
                              lineterminator="\n")
    print(f"wrote {path}  ({len(df):,} rows, {path.stat().st_size / 1e6:.1f} MB)", flush=True)
