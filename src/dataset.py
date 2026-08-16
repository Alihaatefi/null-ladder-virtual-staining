from __future__ import annotations
import pickle
import gzip
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import binary_fill_holes as _fill_holes
from torch.utils.data import Dataset
from tqdm import tqdm

from src.config import Config


# Morphological kernels (module-level, allocated once)
_CLOSE_KERNEL  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_DILATE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

# Column order for the composite cell key used across dicts and DataFrames
_KEY_COLS = [
    "class", "class_name", "time_value", "time_unit",
    "time_label", "sample", "cell_id",
]

# Fold -> split -> biological sample number  (never a random per-image split)
_FOLD_SAMPLES: dict[int, dict[str, int]] = {
    0: {"train": 1, "test": 2},
    1: {"train": 2, "test": 1},
}


# ---------------------------------------------------------------------------
# Low-level image helpers
# ---------------------------------------------------------------------------

def load_gray(path: str | Path) -> np.ndarray:
    """Load one .ome.bmp file as a single-channel uint8 array, shape (H, W).

    Each file is stored as a 3-channel BGR image whose three planes are
    identical grayscale replicas (verified on the full dataset: max channel
    diff = 0).  IMREAD_GRAYSCALE collapses them to one plane efficiently.
    """
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img  # uint8 (H, W)


def cell_mask(gray: np.ndarray, cfg: Config) -> tuple[np.ndarray, bool]:
    """Return (foreground_mask, mask_ok) for one brightfield image.

    mask    : bool (H, W) -- cell-body foreground
    mask_ok : bool        -- True when mask quality is acceptable

    Algorithm
    ---------
    1. Estimate background as the median of the outer cfg.MASK_BORDER_PX-pixel
       border frame.  Avoids being fooled by the cell body itself.
    2. Compute per-pixel absolute deviation: |gray - bg|.  Both the dark cell
       body and the bright halo ring produce high deviation.
    3. Half-Otsu threshold: compute Otsu on the deviation image to find the
       natural high-contrast cut, then apply max(3.0, 0.5*otsu_val) so that
       weak-deviation cytoplasm (nearly same grey as background) is included.
       Floor at 3 prevents thresholding at zero on near-uniform images.
    4. Morphological close (5x5 ellipse, 2 iterations) to bridge the wider
       gaps in the broken halo ring BEFORE fill_holes.
    5. binary_fill_holes: fill the interior of the now-closed ring so the full
       soma (including low-contrast cytoplasm) becomes foreground.
    6. connectedComponentsWithStats: keep the component whose centroid is
       nearest the image centre (centre-biased; robust to gaps at centre pixel).
    7. Dilate by 1 px to recover cell-edge pixels trimmed by earlier steps.

    mask_ok is False when:
      - foreground coverage < cfg.MASK_COV_LO  or  > cfg.MASK_COV_HI
      - foreground area     < cfg.MASK_MIN_AREA pixels
      - the chosen component touches any image border
    """
    h, w = gray.shape
    bp   = cfg.MASK_BORDER_PX

    # 1. Background estimate from border frame
    frame = np.concatenate([
        gray[:bp, :].ravel(),
        gray[-bp:, :].ravel(),
        gray[:, :bp].ravel(),
        gray[:, -bp:].ravel(),
    ])
    bg = int(np.median(frame))

    # 2. Absolute deviation from background
    dev = np.abs(gray.astype(np.int16) - bg).astype(np.uint8)

    # 3. Half-Otsu threshold: include weak-deviation cytoplasm pixels
    otsu_val, _ = cv2.threshold(dev, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = max(3.0, 0.5 * otsu_val)
    _, binary = cv2.threshold(dev, thresh, 255, cv2.THRESH_BINARY)

    # 4. Large close (5x5, 2 iter) to bridge halo-ring gaps before fill_holes
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, _CLOSE_KERNEL, iterations=2)

    # 5. Fill holes inside any closed ring (captures cell body within halo)
    binary = _fill_holes(binary.astype(bool)).astype(np.uint8) * 255

    # 6. Keep component nearest image centre
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(binary)
    if n == 1:  # only background — return empty mask
        return np.zeros((h, w), dtype=bool), False

    cy, cx = h / 2.0, w / 2.0
    dists  = np.hypot(centroids[1:, 0] - cx, centroids[1:, 1] - cy)
    best   = int(np.argmin(dists)) + 1  # +1: centroids[0] is background
    mask   = labels == best             # bool (H, W)

    # 7. Dilate 1 px to recover edge pixels
    mask = cv2.dilate(mask.astype(np.uint8), _DILATE_KERNEL,
                      iterations=1).astype(bool)

    # Quality checks
    area     = int(mask.sum())
    coverage = area / mask.size
    touches_border = (
        mask[0, :].any() or mask[-1, :].any() or
        mask[:, 0].any() or mask[:, -1].any()
    )
    mask_ok = (
        cfg.MASK_COV_LO <= coverage <= cfg.MASK_COV_HI
        and area >= cfg.MASK_MIN_AREA
        and not touches_border
    )
    return mask, mask_ok


# ---------------------------------------------------------------------------
# Inventory building and caching
# ---------------------------------------------------------------------------

def build_cell_inventory(cfg: Config) -> pd.DataFrame:
    """Return a wide-format DataFrame with one row per cell (120 924 rows).

    Columns:
        class        str   folder letter: 'a' | 'n' | 'o'
        class_name   str   'Astrocyte' | 'Neuron' | 'Oligodendrocyte'
        time_value   int   numeric time value (e.g. 12, 1, 3)
        time_unit    str   'h' | 'd'
        time_label   str   canonical label e.g. '12h', '1d', '3d'
        sample       int   1 or 2  (biological replicate -- the split key)
        cell_id      str   folder-local ID (unique only within a folder)
        class_idx    int   0=Astro, 1=Neuron, 2=Oligo
        bf_path      str   absolute path to Ch1 file
        gfap_path    str   absolute path to Ch2 file
        olig2_path   str   absolute path to Ch3 file
        neun_path    str   absolute path to Ch11 file

    Reads from cfg.cell_cache (pkl.gz) if present; otherwise pivots
    eda_outputs/inventory_full.csv, writes the cache, and returns the result.
    Creates cfg.cache_dir if it does not exist.
    """
    if cfg.cell_cache.exists():
        return pd.read_pickle(cfg.cell_cache)

    print(f"[dataset] Building cell inventory from {cfg.inventory_csv} ...")
    inv = pd.read_csv(
        cfg.inventory_csv,
        dtype={"cell_id": str, "channel": int, "sample": int, "time_value": int},
    )

    ch_to_col: dict[int, str] = {
        cfg.CH_BF:    "bf_path",
        cfg.CH_GFAP:  "gfap_path",
        cfg.CH_OLIG2: "olig2_path",
        cfg.CH_NEUN:  "neun_path",
    }

    sub = inv[inv["channel"].isin(ch_to_col)].copy()
    sub["path_col"] = sub["channel"].map(ch_to_col)

    cells = (
        sub.pivot_table(
            index=_KEY_COLS,
            columns="path_col",
            values="path",
            aggfunc="first",
        )
        .reset_index()
    )
    cells.columns.name = None

    # Ensure all four path columns are present
    path_cols = list(ch_to_col.values())
    for col in path_cols:
        if col not in cells.columns:
            cells[col] = np.nan

    n_before = len(cells)
    cells = cells.dropna(subset=path_cols).reset_index(drop=True)
    if len(cells) < n_before:
        print(f"[dataset] Warning: dropped {n_before - len(cells)} cells with missing channels.")

    cells["class_idx"] = cells["class"].map(cfg.CLASS_TO_IDX).astype(int)

    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    cells.to_pickle(cfg.cell_cache)
    print(f"[dataset] Cached {len(cells)} cells -> {cfg.cell_cache}")
    return cells


def precompute_masks(
    cfg: Config,
    cells_df: pd.DataFrame,
) -> dict[str, tuple[np.ndarray, bool]]:
    """Compute cell_mask for every cell and write cache/masks.pkl.gz.

    Key format: "{class}_{time_label}_{sample}_{cell_id}"
    Value:      (mask: np.ndarray bool (H,W), mask_ok: bool)

    Returns the dict and writes it to cfg.mask_cache.
    Calling this once before training avoids per-iteration mask computation.
    """
    masks: dict[str, tuple[np.ndarray, bool]] = {}
    for _, row in tqdm(cells_df.iterrows(), total=len(cells_df),
                       desc="precompute masks", unit="cell"):
        key = f"{row['class']}_{row['time_label']}_{row['sample']}_{row['cell_id']}"
        masks[key] = cell_mask(load_gray(row["bf_path"]), cfg)

    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(cfg.mask_cache, "wb") as fh:
        pickle.dump(masks, fh, protocol=4)
    print(f"[dataset] Cached {len(masks)} masks -> {cfg.mask_cache}")
    return masks


def load_mask_cache(
    cfg: Config,
) -> dict[str, tuple[np.ndarray, bool]] | None:
    """Load the pre-computed mask dict from disk, or return None if absent."""
    if not cfg.mask_cache.exists():
        return None
    with gzip.open(cfg.mask_cache, "rb") as fh:
        return pickle.load(fh)


# ---------------------------------------------------------------------------
# Sample-level split  (NEVER a random per-image split)
# ---------------------------------------------------------------------------

def make_split(cells_df: pd.DataFrame, fold: int, split: str) -> pd.DataFrame:
    """Filter the cell table to one cross-validation fold and split.

    fold 0:  train = sample 1,  test = sample 2
    fold 1:  train = sample 2,  test = sample 1

    Args:
        cells_df: output of build_cell_inventory()
        fold:     0 or 1
        split:    'train' or 'test'

    Returns a filtered DataFrame with the index reset.
    Stage-1 pretext training uses all cells (no call to make_split needed).
    Raises ValueError for invalid arguments.
    """
    if fold not in _FOLD_SAMPLES:
        raise ValueError(f"fold must be 0 or 1, got {fold!r}")
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    target_sample = _FOLD_SAMPLES[fold][split]
    return cells_df[cells_df["sample"] == target_sample].reset_index(drop=True)


def make_inner_val_split(
    train_df: pd.DataFrame,
    frac: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified split of a fold's train sample into (train_inner, val_inner).

    Stratify by (class_idx, time_label) so each sub-group is proportionally
    represented in val_inner. Deterministic via seed.

    Args:
        train_df: output of make_split(..., split="train") — S_train cells only.
        frac:     fraction of train_df to reserve as val_inner (e.g. 0.15).
        seed:     random seed for StratifiedShuffleSplit.

    Returns:
        (train_inner, val_inner) — both with reset index; cell sets are disjoint.
        Disjointness is asserted on positional indices before reset.

    Note: train_df must contain 'class_idx' and 'time_label' columns, which are
    present after build_labels() has been joined (as done in train_stage1/2).
    """
    from sklearn.model_selection import StratifiedShuffleSplit
    strat_key = (
        train_df["class_idx"].astype(str) + "_" + train_df["time_label"].astype(str)
    )
    sss = StratifiedShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
    train_idx, val_idx = next(sss.split(train_df, strat_key))
    assert set(train_idx).isdisjoint(val_idx), (
        "StratifiedShuffleSplit produced overlapping train/val indices"
    )
    train_inner = train_df.iloc[train_idx].reset_index(drop=True)
    val_inner   = train_df.iloc[val_idx].reset_index(drop=True)
    return train_inner, val_inner


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------

class StemCellDataset(Dataset):
    """PyTorch Dataset returning raw 4-channel cell tensors at native resolution.

    No transforms are applied here; pass a transform callable to apply
    padding, normalisation, and augmentation (see transforms.py).

    Args:
        cells_df:   output of build_cell_inventory() or make_split()
        cfg:        Config instance (required for on-the-fly cell_mask calls)
        transform:  optional callable that receives and returns the sample dict
        mask_cache: optional dict from precompute_masks() / load_mask_cache().
                    Falls back to on-the-fly cell_mask() when None or key absent.

    __getitem__ returns a dict with keys:
        image      torch.Tensor  float32 [4, H, W]  values in [0, 1]
                                 plane order: BF, GFAP, Olig2, NeuN
        mask       torch.Tensor  bool    [H, W]      cell-body foreground mask
        mask_ok    bool                  True when mask passes quality checks
        class_idx  int           dish-label index (0=Astro, 1=Neuron, 2=Oligo)
        class_name str
        time_label str           e.g. '12h', '1d', '5d'
        sample     int           1 or 2
        cell_id    str
    """

    def __init__(
        self,
        cells_df: pd.DataFrame,
        cfg: Config,
        transform=None,
        mask_cache: dict[str, tuple[np.ndarray, bool]] | None = None,
    ) -> None:
        self.cells   = cells_df.reset_index(drop=True)
        self._cfg    = cfg
        self.transform = transform
        self._masks  = mask_cache

    def __len__(self) -> int:
        return len(self.cells)

    def __getitem__(self, idx: int) -> dict:
        row = self.cells.iloc[idx]

        # Load four channels as single-plane uint8 arrays. olig2_path may be NaN
        # for inducer cells from conditions that lack an Olig2/Ch3 acquisition
        # (e.g. nt4/mt/ngf/cntf) -- zero-fill rather than load in that case.
        bf_plane = load_gray(row["bf_path"])
        olig2_path = row["olig2_path"]
        planes = [
            bf_plane,
            load_gray(row["gfap_path"]),
            np.zeros_like(bf_plane) if pd.isna(olig2_path) else load_gray(olig2_path),
            load_gray(row["neun_path"]),
        ]

        # Stack to [4, H, W] float32 in [0, 1]
        image = np.stack(planes, axis=0).astype(np.float32) / 255.0

        # Cell mask and quality flag
        cell_key = (
            f"{row['class']}_{row['time_label']}"
            f"_{row['sample']}_{row['cell_id']}"
        )
        if self._masks is not None and cell_key in self._masks:
            mask, mask_ok = self._masks[cell_key]
        else:
            mask, mask_ok = cell_mask(planes[0], self._cfg)

        sample = {
            "image":      torch.from_numpy(image),
            "mask":       torch.from_numpy(mask),
            "mask_ok":    mask_ok,
            "class_idx":  int(row["class_idx"]),
            "class_name": str(row["class_name"]),
            "time_label": str(row["time_label"]),
            "sample":     int(row["sample"]),
            "cell_id":    str(row["cell_id"]),
        }

        if self.transform is not None:
            sample = self.transform(sample)

        return sample
