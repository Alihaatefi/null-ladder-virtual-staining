"""Model, loss, preprocessing and dataset for label-free marker reconstruction.

A lightweight U-Net (encoder 2,353,312 + decoder 996,451 = 3,349,763 parameters)
mapping one brightfield plane to three grayscale marker maps, with the staining
loss L = 0.5*L1 + 0.5*(1-SSIM) + 2.0*(1-Pearson) and the per-image z-score and
Otsu-mask preprocessing the paper describes.
"""

from __future__ import annotations

import csv
import cv2
import dataclasses
import gzip
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pickle
import random
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from pathlib import Path
from scipy.ndimage import binary_fill_holes as _fill_holes
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from tqdm import tqdm
from typing import Any


# ------------------------------------------------------------------------
# from config.py
# ------------------------------------------------------------------------
# Fields whose values are Path objects (written as str in YAML)
_PATH_FIELDS: frozenset[str] = frozenset(
    {"data_root", "eda_dir", "cache_dir", "outputs_dir", "checkpoints_dir"}
)
# Fields whose values are tuples (YAML round-trips them as lists)
_TUPLE_FIELDS: frozenset[str] = frozenset(
    {"CHANNEL_ORDER", "CLASS_NAMES", "MARKER_COLORS"}
)


@dataclass
class Config:
    """Single source of truth for all paths, constants, and hyperparameters.

    Usage:
        cfg = Config.default()                          # standard defaults
        cfg = dataclasses.replace(cfg, LR=5e-4) # per-experiment override
        cfg.save_yaml("outputs/run_01/config.yaml")     # log every run
        cfg = Config.from_yaml("outputs/run_01/config.yaml")  # reload
    """

    # --- Paths ---
    data_root: Path = Path("data")
    eda_dir: Path = Path("eda_outputs")
    cache_dir: Path = Path("cache")
    outputs_dir: Path = Path("outputs")
    checkpoints_dir: Path = Path("checkpoints")

    # --- Channel IDs (as they appear in filenames) ---
    CH_BF: int = 1        # brightfield → model INPUT
    CH_GFAP: int = 2      # GFAP / AF488  → astrocyte marker target
    CH_OLIG2: int = 3     # Olig2 / PE    → oligodendrocyte marker target
    CH_NEUN: int = 11     # NeuN / APC    → neuron marker target
    # Plane order in the assembled [4, H, W] tensor: BF, GFAP, Olig2, NeuN
    CHANNEL_ORDER: tuple[int, ...] = (1, 2, 3, 11)
    N_MARKER_CH: int = 3  # number of fluorescence targets (Decoder out_ch)

    # --- Class encoding ---
    # Index 0-2 map to dish/treatment class; every cell is assigned one of these.
    CLASS_TO_IDX: dict[str, int] = field(
        default_factory=lambda: {"a": 0, "n": 1, "o": 2}
    )
    N_DISH_CLASSES: int = 3     # dish-label classes (selects the own-channel target)
    CLASS_NAMES: tuple[str, ...] = (
        "Astrocyte", "Neuron", "Oligodendrocyte"
    )
    # Display colors for marker composites — used only in visualize.py, never in training
    MARKER_COLORS: tuple[str, ...] = ("green", "yellow", "red")  # GFAP, Olig2, NeuN

    # --- Image ---
    PAD_SIZE: int = 64  # center-pad target for both H and W

    # --- Marker channel normalization percentiles (used in transforms.py) ---
    NORM_LO_PCT: float = 1.0
    NORM_HI_PCT: float = 99.0

    # --- DataLoader ---
    BATCH_SIZE: int = 64
    NUM_WORKERS: int = 4

    # --- Reproducibility ---
    SEED: int = 42

    # --- Cell mask quality thresholds ---
    MASK_COV_LO:    float = 0.03  # minimum acceptable foreground coverage
    MASK_COV_HI:    float = 0.95  # maximum acceptable foreground coverage
    MASK_MIN_AREA:  int   = 20    # minimum absolute foreground area in pixels
    MASK_BORDER_PX: int   = 3     # border frame width for background estimation

    # --- Label-derivation geometry (applied on 64×64 padded images) ---
    ELLIPSE_INNER_R:          int   = 24    # measurement ellipse semi-radius (~44% of 64x64)
    ELLIPSE_OUTER_R:          int   = 28    # background-exclusion zone semi-radius (~60%)

    # --- U-Net architecture ---
    BASE_CH: int = 32  # base channel width; encoder doubles at each stage

    # --- Training ---
    LR: float = 1e-3
    EPOCHS: int = 50
    PATIENCE: int = 10  # early-stopping patience in epochs

    # --- Replicate-swap cross-validation ---
    FOLD: int = 0              # 0 = train sample1/test sample2; 1 = train sample2/test sample1
    CKPT_STEM: str = "model"  # checkpoint stem
    VAL_INNER_FRAC: float = 0.15  # fraction of S_train held out as val_inner for early stopping
    INNER_SPLIT_SEED: int = 42    # seed for stratified val_inner split (class × time_label)

    # --- StainingLoss component weights ---
    STAINING_L1_W:      float = 0.5   # was 1.0 — de-emphasise raw pixel error
    STAINING_SSIM_W:    float = 0.5   # was 1.0
    STAINING_PEARSON_W: float = 2.0   # was 1.0 — reward spatial localisation
    STAINING_BG_WEIGHT: float = 0.1   # soft-mask background pixel weight

    # -----------------------------------------------------------------------
    # Derived paths — always computed from stored fields; not serialised
    # -----------------------------------------------------------------------

    @property
    def inventory_csv(self) -> Path:
        """Long-format EDA inventory: 483 696 rows, 4 rows per cell."""
        return self.eda_dir / "inventory_full.csv"

    @property
    def cell_cache(self) -> Path:
        """Wide-format cell table (1 row/cell) cached as pkl.gz."""
        return self.cache_dir / "cell_inventory.pkl.gz"

    @property
    def labels_cache(self) -> Path:
        """Derived per-cell label columns cached as pkl.gz."""
        return self.cache_dir / "labels.pkl.gz"

    @property
    def mask_cache(self) -> Path:
        """Per-cell Otsu masks keyed by cell_key string; cached as pkl.gz."""
        return self.cache_dir / "masks.pkl.gz"

    # -----------------------------------------------------------------------
    # Construction helpers
    # -----------------------------------------------------------------------

    @classmethod
    def default(cls) -> Config:
        """Return a Config instance with all default values."""
        return cls()

    # -----------------------------------------------------------------------
    # YAML round-trip (experiment reproducibility)
    # -----------------------------------------------------------------------

    def save_yaml(self, path: str | Path) -> None:
        """Write all stored fields to a YAML file.

        Path fields are serialised as strings.
        Tuple fields are serialised as YAML sequences.
        Derived properties (inventory_csv, cell_cache, labels_cache) are
        intentionally omitted — they are always recomputed from stored fields.
        """
        import yaml  # lazy import; pyyaml is optional for pure config use

        data: dict[str, Any] = {}
        for f in dataclasses.fields(self):
            val = getattr(self, f.name)
            if isinstance(val, Path):
                data[f.name] = str(val)
            elif isinstance(val, tuple):
                data[f.name] = list(val)
            else:
                data[f.name] = val

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(data, fh, sort_keys=True)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        """Construct a Config from a YAML file written by save_yaml().

        String path values are converted back to Path objects.
        List values that correspond to tuple fields are converted back to tuples.
        """
        import yaml

        with open(path, encoding="utf-8") as fh:
            data: dict[str, Any] = yaml.safe_load(fh)

        for name in _PATH_FIELDS:
            if name in data:
                data[name] = Path(data[name])
        for name in _TUPLE_FIELDS:
            if name in data:
                data[name] = tuple(data[name])

        return cls(**data)


# ------------------------------------------------------------------------
# from transforms.py
# ------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def center_pad(
    arr: np.ndarray,
    target: int = 64,
    pad_mode: str = "reflect",
    constant_value: float = 0.0,
) -> np.ndarray:
    """Resize a (H, W) or (C, H, W) array so both spatial dims equal `target`.

    When a dimension is smaller than target: symmetric padding (off-center by
    1 px when the amount is odd).
    When a dimension is larger than target: center-crop, keeping the cell (which
    is always centered) intact.  This can happen for a small fraction of images
    whose native height exceeds the pad target.

    Args:
        arr:            Input array.
        target:         Desired spatial size for both H and W.
        pad_mode:       'reflect' for images, 'constant' for the mask.
        constant_value: Value used when pad_mode='constant' (use False for bool mask).
    """
    if arr.ndim == 2:
        h, w = arr.shape
    elif arr.ndim == 3:
        _, h, w = arr.shape
    else:
        raise ValueError(f"Expected 2-D or 3-D array, got shape {arr.shape}")

    # --- center-crop oversized axes first ---
    if h > target:
        crop_start = (h - target) // 2
        arr = arr[crop_start: crop_start + target] if arr.ndim == 2 \
              else arr[:, crop_start: crop_start + target, :]
        h = target
    if w > target:
        crop_start = (w - target) // 2
        arr = arr[:, crop_start: crop_start + target] if arr.ndim == 2 \
              else arr[:, :, crop_start: crop_start + target]
        w = target

    # --- pad undersized axes ---
    ph_before = (target - h) // 2
    ph_after  = target - h - ph_before
    pw_before = (target - w) // 2
    pw_after  = target - w - pw_before

    if arr.ndim == 2:
        pad_width = ((ph_before, ph_after), (pw_before, pw_after))
    else:
        pad_width = ((0, 0), (ph_before, ph_after), (pw_before, pw_after))

    if pad_mode == "constant":
        return np.pad(arr, pad_width, mode="constant",
                      constant_values=constant_value)
    return np.pad(arr, pad_width, mode=pad_mode)


def standardize_bf(channel: np.ndarray) -> np.ndarray:
    """Per-image z-score a (H, W) float32 brightfield plane.

    Returns (channel - mean) / std.  Returns zeros when std < 1e-6 (uniform image).
    This is the batch-effect defence: do NOT use this on marker channels.
    """
    mu  = float(channel.mean())
    std = float(channel.std())
    if std < 1e-6:
        return np.zeros_like(channel)
    return (channel - mu) / std


def robust_normalize(
    channel: np.ndarray,
    lo: float = 1.0,
    hi: float = 99.0,
) -> np.ndarray:
    """Clip a (H, W) float32 marker plane to [lo, hi] percentile then rescale to [0, 1].

    Used exclusively for fluorescence marker target channels.
    Do NOT apply to the brightfield channel.
    """
    lo_val = float(np.percentile(channel, lo))
    hi_val = float(np.percentile(channel, hi))
    if hi_val <= lo_val:
        return np.zeros_like(channel)
    clipped = np.clip(channel, lo_val, hi_val)
    return ((clipped - lo_val) / (hi_val - lo_val)).astype(np.float32)


# ---------------------------------------------------------------------------
# Transform classes
# ---------------------------------------------------------------------------

class TrainTransform:
    """Full augmentation pipeline for training.

    Applied to the sample dict from StemCellDataset.__getitem__ (torch tensors).

    Pipeline
    --------
    1. center_pad: image [4,H,W] → [4,64,64] (reflect); mask [H,W] → [64,64] (False).
    2. standardize_bf on image[0] (BF channel only).
    3. robust_normalize on image[1], image[2], image[3] (GFAP, Olig2, NeuN).
    4. Random geometric augmentation: H-flip, V-flip, 90°-rotation multiples,
       applied IDENTICALLY to all 4 image channels AND the mask.
    5. Photometric jitter on image[0] (BF) ONLY:
       brightness shift (additive), contrast scale (multiplicative), Gaussian noise.
       Markers are NOT touched by photometric jitter.
    6. Non-image keys (mask_ok, class_idx, class_name, ...) pass through unchanged.

    Args:
        cfg:      Config instance.  If given, overrides pad_size, lo, hi.
        pad_size: Spatial target size (default 64).
        lo, hi:   Percentile bounds for robust_normalize (default 1.0, 99.0).
        seed:     Seed for the per-instance random state (geometric + brightness/contrast).
                  None = non-deterministic.  The Gaussian noise draws from np.random
                  which is seeded globally by the training script.
    """

    def __init__(
        self,
        cfg: Config | None = None,
        pad_size: int = 64,
        lo: float = 1.0,
        hi: float = 99.0,
        seed: int | None = None,
        raw_bf: bool = False,
    ) -> None:
        if cfg is not None:
            pad_size = cfg.PAD_SIZE
            lo       = cfg.NORM_LO_PCT
            hi       = cfg.NORM_HI_PCT
        self._pad = pad_size
        self._lo  = lo
        self._hi  = hi
        self._rng = random.Random(seed)
        # raw_bf=True skips the per-image BF z-score (the ablations anti-confound ablation).
        # Default False preserves the exact production behavior.
        self._raw_bf = raw_bf

    def __call__(self, sample: dict) -> dict:
        image = sample["image"].numpy().copy()   # [4, H, W] float32
        mask  = sample["mask"].numpy().copy()    # [H, W]    bool

        # 1. Pad
        image = center_pad(image, self._pad, "reflect")
        mask  = center_pad(mask,  self._pad, "constant", constant_value=False)

        # 2–3. Normalize (strictly separate per channel role)
        if not self._raw_bf:
            image[0] = standardize_bf(image[0])
        for c in (1, 2, 3):
            image[c] = robust_normalize(image[c], self._lo, self._hi)

        # 4. Geometric augmentation — identical transform on image AND mask
        hflip = self._rng.random() < 0.5
        vflip = self._rng.random() < 0.5
        k_rot = self._rng.randint(0, 3)   # 0=0°, 1=90°, 2=180°, 3=270°

        if hflip:
            image = image[:, :, ::-1]
            mask  = mask[:,    ::-1]
        if vflip:
            image = image[:, ::-1, :]
            mask  = mask[::-1,    :]
        if k_rot:
            image = np.rot90(image, k=k_rot, axes=(1, 2))
            mask  = np.rot90(mask,  k=k_rot, axes=(0, 1))

        # 5. Photometric jitter — BF only
        brightness = self._rng.uniform(-0.15, 0.15)
        contrast   = self._rng.uniform(0.85, 1.15)
        noise      = (np.random.standard_normal(image[0].shape)
                      .astype(np.float32) * 0.05)
        image[0]   = image[0] * contrast + brightness + noise

        # 6. Convert back to torch
        image = np.ascontiguousarray(image)
        mask  = np.ascontiguousarray(mask)

        out = dict(sample)
        out["image"] = torch.from_numpy(image)
        out["mask"]  = torch.from_numpy(mask)
        return out


class ValTransform:
    """Deterministic pipeline for validation / test (no augmentation, no jitter).

    Pipeline
    --------
    1. center_pad
    2. standardize_bf on image[0]
    3. robust_normalize on image[1:4]

    Non-image keys pass through unchanged.

    Args:
        cfg:      Config instance.  If given, overrides pad_size, lo, hi.
        pad_size: Spatial target size (default 64).
        lo, hi:   Percentile bounds for robust_normalize (default 1.0, 99.0).
    """

    def __init__(
        self,
        cfg: Config | None = None,
        pad_size: int = 64,
        lo: float = 1.0,
        hi: float = 99.0,
        raw_bf: bool = False,
    ) -> None:
        if cfg is not None:
            pad_size = cfg.PAD_SIZE
            lo       = cfg.NORM_LO_PCT
            hi       = cfg.NORM_HI_PCT
        self._pad = pad_size
        self._lo  = lo
        self._hi  = hi
        # raw_bf=True skips the per-image BF z-score (the ablations anti-confound ablation).
        # Default False preserves the exact production behavior.
        self._raw_bf = raw_bf

    def __call__(self, sample: dict) -> dict:
        image = sample["image"].numpy().copy()   # [4, H, W] float32
        mask  = sample["mask"].numpy().copy()    # [H, W]    bool

        image = center_pad(image, self._pad, "reflect")
        mask  = center_pad(mask,  self._pad, "constant", constant_value=False)

        if not self._raw_bf:
            image[0] = standardize_bf(image[0])
        for c in (1, 2, 3):
            image[c] = robust_normalize(image[c], self._lo, self._hi)

        out = dict(sample)
        out["image"] = torch.from_numpy(np.ascontiguousarray(image))
        out["mask"]  = torch.from_numpy(np.ascontiguousarray(mask))
        return out


# ------------------------------------------------------------------------
# from losses.py
# ------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# SSIM helpers (no external dependency)
# ---------------------------------------------------------------------------

def _gaussian_window(size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Return a normalized [size, size] Gaussian kernel."""
    coords = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g /= g.sum()
    return g.unsqueeze(0) * g.unsqueeze(1)   # [size, size]


# ---------------------------------------------------------------------------
# Loss classes
# ---------------------------------------------------------------------------

class StainingLoss(nn.Module):
    """Soft-weighted L1 + (1 − SSIM) + (1 − Pearson) over fluorescence marker maps.

    pred, target: [B, 3, H, W] float32 in [0, 1]
    mask:         [B, 1, H, W] bool  (Otsu foreground)

    Soft weight map: foreground pixels = 1.0, background = bg_weight (never zero).
    Normalized so spatial weights sum to 1 per image; degenerate masks (< 10 px)
    fall back to uniform without NaN.

    SSIM is computed via a hand-rolled Gaussian-windowed convolution; no
    external library required.
    """

    def __init__(
        self,
        l1_w:      float = 1.0,
        ssim_w:    float = 1.0,
        pearson_w: float = 1.0,
        bg_weight: float = 0.1,
    ) -> None:
        super().__init__()
        self.l1_w      = l1_w
        self.ssim_w    = ssim_w
        self.pearson_w = pearson_w
        self.bg_weight = bg_weight
        win = _gaussian_window()   # [11, 11]
        self.register_buffer("_ssim_win", win[None, None])   # [1, 1, 11, 11]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _soft_weight(self, mask: torch.Tensor) -> torch.Tensor:
        """Build a normalized soft weight map from a bool foreground mask.

        mask: [B, 1, H, W] bool
        Returns [B, 1, H, W] float32; each image's spatial weights sum to 1.
        """
        fgd = mask.float().sum((-2, -1), keepdim=True)          # [B, 1, 1, 1]
        w   = torch.where(
            fgd >= 10,
            mask.float() * (1.0 - self.bg_weight) + self.bg_weight,   # fg->1.0, bg->bg_weight
            torch.ones_like(mask.float()),                             # fallback: uniform
        )
        return w / (w.sum((-2, -1), keepdim=True) + 1e-8)

    def _ssim_map(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute per-pixel SSIM map for [B, C, H, W] inputs in [0, 1].

        Returns [B, C, H, W]; values typically in [0, 1] for natural images.
        """
        C1 = 0.01 ** 2   # (k1 * L)^2 with L=1
        C2 = 0.03 ** 2
        pad  = self._ssim_win.shape[-1] // 2
        C_in = x.shape[1]
        win  = self._ssim_win.expand(C_in, 1, -1, -1)           # [C, 1, 11, 11]
        kw   = {"groups": C_in, "padding": pad}

        mu_x  = F.conv2d(x,       win, **kw)
        mu_y  = F.conv2d(y,       win, **kw)
        mu_xx = mu_x * mu_x
        mu_yy = mu_y * mu_y
        mu_xy = mu_x * mu_y
        s_xx  = F.conv2d(x * x,   win, **kw) - mu_xx
        s_yy  = F.conv2d(y * y,   win, **kw) - mu_yy
        s_xy  = F.conv2d(x * y,   win, **kw) - mu_xy

        num = (2.0 * mu_xy + C1) * (2.0 * s_xy  + C2)
        den = (mu_xx + mu_yy + C1) * (s_xx + s_yy + C2)
        return num / den   # [B, C, H, W]

    def _weighted_pearson(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        w: torch.Tensor,
    ) -> torch.Tensor:
        """Soft-weighted Pearson correlation per (batch, channel).

        x, y: [B, C, H, W]
        w:    [B, 1, H, W] normalized weights (sum to 1)
        Returns [B, C] in [-1, 1].
        """
        mu_x = (w * x).sum((-2, -1), keepdim=True)   # [B, C, 1, 1]
        mu_y = (w * y).sum((-2, -1), keepdim=True)
        dx, dy = x - mu_x, y - mu_y
        cov   = (w * dx * dy).sum((-2, -1))           # [B, C]
        var_x = (w * dx * dx).sum((-2, -1))
        var_y = (w * dy * dy).sum((-2, -1))
        return cov / ((var_x * var_y).clamp(min=0.0).sqrt() + 1e-8)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        pred:   torch.Tensor,   # [B, 3, H, W] in [0, 1]
        target: torch.Tensor,   # [B, 3, H, W] in [0, 1]
        mask:   torch.Tensor,   # [B, 1, H, W] bool
    ) -> torch.Tensor:
        w = self._soft_weight(mask)                                # [B, 1, H, W]

        l1_val      = (w * (pred - target).abs()).sum((-2, -1)).mean()
        ssim_val    = (w * self._ssim_map(pred, target)).sum((-2, -1)).mean()
        pearson_val = self._weighted_pearson(pred, target, w).mean()

        return (self.l1_w      * l1_val
                + self.ssim_w  * (1.0 - ssim_val)
                + self.pearson_w * (1.0 - pearson_val))


# ------------------------------------------------------------------------
# from model.py
# ------------------------------------------------------------------------
class ConvBlock(nn.Module):
    """Two Conv2d → BatchNorm → ReLU layers; optional residual connection."""

    def __init__(self, in_ch: int, out_ch: int, residual: bool = False) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.shortcut: nn.Module | None = None
        if residual:
            if in_ch == out_ch:
                self.shortcut = nn.Identity()
            else:
                self.shortcut = nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, 1, bias=False),
                    nn.BatchNorm2d(out_ch),
                )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.shortcut is not None:
            out = out + self.shortcut(x)
        return out


class Encoder(nn.Module):
    """U-Net encoder: 4 downsampling stages on a single-channel (BF) input.

    forward() returns (bottleneck, skips):
        bottleneck: Tensor [B, base_ch*8, H/16, W/16]
        skips:      list of 4 tensors finest→coarsest, for decoder skip connections
                    [s1: B,base_ch,H,W], [s2: B,base_ch*2,H/2,W/2],
                    [s3: B,base_ch*4,H/4,W/4], [s4: B,base_ch*8,H/8,W/8]
    """

    def __init__(self, in_ch: int = 1, base_ch: int = 32) -> None:
        super().__init__()
        c = base_ch
        self.enc1 = ConvBlock(in_ch, c)
        self.enc2 = ConvBlock(c,     c * 2)
        self.enc3 = ConvBlock(c * 2, c * 4)
        self.enc4 = ConvBlock(c * 4, c * 8)
        self.bottleneck = ConvBlock(c * 8, c * 8)
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool(s1))
        s3 = self.enc3(self.pool(s2))
        s4 = self.enc4(self.pool(s3))
        bneck = self.bottleneck(self.pool(s4))
        return bneck, [s1, s2, s3, s4]


class Decoder(nn.Module):
    """U-Net decoder: 4 upsampling stages with skip connections.

    Produces 3 grayscale output planes (GFAP, Olig2, NeuN predicted maps).
    Output is sigmoid-activated → float32 in [0, 1].
    """

    def __init__(self, base_ch: int = 32, out_ch: int = 3) -> None:
        super().__init__()
        c = base_ch
        # Each stage: upsample bottleneck/prev, cat with skip, ConvBlock
        self.dec4 = ConvBlock(c * 8 + c * 8, c * 4)   # 256+256=512 → 128
        self.dec3 = ConvBlock(c * 4 + c * 4, c * 2)   # 128+128=256 → 64
        self.dec2 = ConvBlock(c * 2 + c * 2, c)        # 64+64=128  → 32
        self.dec1 = ConvBlock(c + c, c)                 # 32+32=64   → 32
        self.head = nn.Sequential(
            nn.Conv2d(c, out_ch, 1),
            nn.Sigmoid(),
        )

    def forward(
        self, bottleneck: torch.Tensor, skips: list[torch.Tensor]
    ) -> torch.Tensor:
        s1, s2, s3, s4 = skips   # finest → coarsest

        x = F.interpolate(bottleneck, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.dec4(torch.cat([x, s4], dim=1))

        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.dec3(torch.cat([x, s3], dim=1))

        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.dec2(torch.cat([x, s2], dim=1))

        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.dec1(torch.cat([x, s1], dim=1))

        return self.head(x)


class StemCellNet(nn.Module):
    """Virtual stainer: brightfield encoder + staining decoder (U-Net).

    forward(x) — x is [B, 1, 64, 64] standardised brightfield.

    Returns dict:
        staining: Tensor [B, 3, 64, 64]  predicted marker maps (sigmoid [0,1])
    """

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.encoder = Encoder(in_ch=1, base_ch=cfg.BASE_CH)
        self.decoder = Decoder(base_ch=cfg.BASE_CH, out_ch=cfg.N_MARKER_CH)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        bneck, skips = self.encoder(x)
        staining     = self.decoder(bneck, skips)
        return {"staining": staining}

    def freeze_decoder_for_ablation(self) -> None:
        """Freeze the decoder; used only for controlled ablation comparisons."""
        for p in self.decoder.parameters():
            p.requires_grad_(False)

    def unfreeze_all(self) -> None:
        """Re-enable gradients for all parameters."""
        for p in self.parameters():
            p.requires_grad_(True)


def load_weights(model: StemCellNet, state: dict) -> None:
    """Load a trained state dict, leaving out weights this network does not have.

    The checkpoints were written by a training build with auxiliary heads that took no part
    in the reconstruction. A weight of this network that is missing is still an error.
    """
    wanted = model.state_dict().keys()
    model.load_state_dict({k: v for k, v in state.items() if k in wanted}, strict=True)


# ------------------------------------------------------------------------
# from dataset.py
# ------------------------------------------------------------------------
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
       weak-deviation cytoplasm (nearly same gray as background) is included.
       Floor at 3 prevents thresholding at zero on near-uniform images.
    4. Morphological close (5x5 ellipse, 2 iterations) to bridge the wider
       gaps in the broken halo ring BEFORE fill_holes.
    5. binary_fill_holes: fill the interior of the now-closed ring so the full
       soma (including low-contrast cytoplasm) becomes foreground.
    6. connectedComponentsWithStats: keep the component whose centroid is
       nearest the image center (center-biased; robust to gaps at center pixel).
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

    # 6. Keep component nearest image center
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
    present after build_labels() has been joined (as done during training).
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
    padding, normalization, and augmentation (see transforms.py).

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


# ------------------------------------------------------------------------
# training loop
# ------------------------------------------------------------------------
matplotlib.use("Agg")   # non-interactive backend; safe on headless servers



# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# class_idx → own marker channel in the 3-channel target tensor
# astro(0)→ch0=GFAP, neuron(1)→ch2=NeuN, oligo(2)→ch1=Olig2
_OWN_CH = [0, 2, 1]

# Central ellipse — cached; same formula as labels.py::_build_ellipse
_ELLIPSE_CACHE: dict[tuple[int, int], np.ndarray] = {}

def _build_central_ellipse(pad: int, semi_r: int) -> np.ndarray:
    """Return bool [pad, pad] circle centered at (pad/2, pad/2)."""
    key = (pad, semi_r)
    if key not in _ELLIPSE_CACHE:
        cy, cx = pad / 2.0, pad / 2.0
        Y, X   = np.ogrid[:pad, :pad]
        _ELLIPSE_CACHE[key] = ((X - cx) ** 2 + (Y - cy) ** 2) <= semi_r ** 2
    return _ELLIPSE_CACHE[key]


def _masked_pearson(
    pred:    torch.Tensor,   # [B, C, H, W] CPU
    target:  torch.Tensor,   # [B, C, H, W] CPU
    mask:    torch.Tensor,   # [B, 1, H, W] bool CPU
    mask_ok: torch.Tensor,   # [B] bool CPU
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel within-(healthy-)mask Pearson.

    Returns (sum_pearson [C], count [C]) for cross-batch accumulation.
    """
    B, C = pred.shape[:2]
    pearson = torch.zeros(C)
    counts  = torch.zeros(C)
    for b in range(B):
        if not bool(mask_ok[b]):
            continue
        m = mask[b, 0]
        if int(m.sum()) < 20:
            continue
        for c in range(C):
            p = pred[b, c][m];  t = target[b, c][m]
            pc = p - p.mean();  tc = t - t.mean()
            r  = (pc * tc).sum() / (pc.norm() * tc.norm() + 1e-8)
            pearson[c] += float(r)
            counts[c]  += 1
    return pearson, counts


def _masked_ssim(
    stain_fn: StainingLoss,
    pred:    torch.Tensor,   # [B, C, H, W] on device
    target:  torch.Tensor,
    mask:    torch.Tensor,   # [B, 1, H, W] bool
    mask_ok: torch.Tensor,   # [B] bool
) -> torch.Tensor:
    """Per-channel mean SSIM within healthy-mask cells. Returns [C] CPU."""
    ssim_map = stain_fn._ssim_map(pred, target)          # [B, C, H, W]
    ok = mask_ok.view(-1, 1, 1, 1).float()
    m  = mask.float() * ok                               # [B, 1, H, W]
    num = (ssim_map * m).sum((-2, -1))                   # [B, C]
    den = m.sum((-2, -1)).expand_as(num) + 1e-8
    return (num / den).mean(0).cpu()                     # [C]


def _to_bool_tensor(x: Any, device: torch.device) -> torch.Tensor:
    if isinstance(x, (list, tuple)):
        return torch.tensor(x, dtype=torch.bool, device=device)
    return x.bool().to(device)


def _compute_positivity_batch(
    imgs:       torch.Tensor,   # [B, 3, H, W] CPU float32, values in [0, 1]
    inner_flat: np.ndarray,     # [H*W] bool — inner ellipse (measurement region)
    bg_flat:    np.ndarray,     # [H*W] bool — background pixels (outside outer ellipse)
) -> np.ndarray:                # [B, 3] float32
    """P4 positivity on per-image-normalized maps.

    For each (cell, marker): mean(top-10% inner-ellipse pixels) - median(background pixels).
    Do NOT divide by bg_MAD — z-score across the population handles scale differences.
    """
    B    = imgs.shape[0]
    flat = np.clip(imgs.reshape(B, 3, -1).numpy(), 0.0, 1.0)   # [B, 3, H*W]
    bg_med   = np.median(flat[:, :, bg_flat],  axis=-1)         # [B, 3]
    region   = flat[:, :, inner_flat]                           # [B, 3, n_inner]
    n_top    = max(1, int(region.shape[-1] * 0.10))
    top_mean = np.partition(region, -n_top, axis=-1)[:, :, -n_top:].mean(-1)   # [B, 3]
    return (top_mean - bg_med).astype(np.float32)


def _compute_val_metrics(
    model:       StemCellNet,
    loader:      DataLoader,
    stain_fn:    StainingLoss,
    device:      torch.device,
    inner_ell:   np.ndarray,
    outer_ell:   np.ndarray,
    max_batches: int | None = None,
    gt_dom_arr:  np.ndarray | None = None,  # [N] int64 from labels_cache — skips GT P4
) -> tuple[dict[str, float], np.ndarray]:
    """Val staining loss + per-marker Pearson/SSIM + P4 channel-specificity.

    Returns (metrics_dict, cm) where cm is a [3, 3] int64 numpy array with
    rows = GT dominant channel and cols = predicted dominant channel
    (0=GFAP, 1=Olig2, 2=NeuN).

    Spec metric uses P4 positivity recipe: mean(top-10% inner pixels) - bg_median,
    then z-scored across the full evaluation set before argmax.
    """
    model.eval()
    total_loss    = 0.0
    n_steps       = 0
    pearl_sum     = torch.zeros(3)
    pearl_cnt     = torch.zeros(3)
    ssim_sum      = torch.zeros(3)
    pearl_own_sum = torch.zeros(3)   # per-class own-marker Pearson
    pearl_own_cnt = torch.zeros(3)

    inner_flat = inner_ell.ravel()
    bg_flat    = ~outer_ell.ravel()   # background = outside outer ellipse
    all_pos_gt  : list[np.ndarray] = []
    all_pos_pred: list[np.ndarray] = []
    all_cls_idx : list[np.ndarray] = []

    with torch.no_grad():
        for i, batch in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break

            bf        = batch["image"][:, 0:1].to(device)
            target    = batch["image"][:, 1:4].to(device)
            mask      = batch["mask"].unsqueeze(1).to(device)
            mask_ok   = _to_bool_tensor(batch["mask_ok"], device)
            class_idx = batch["class_idx"].to(device)

            pred  = model(bf)["staining"]                         # [B, 3, H, W]
            B_loc = pred.shape[0]
            own_ch_v = torch.tensor([_OWN_CH[int(c)] for c in class_idx.cpu()],
                                    dtype=torch.long, device=device)
            idx_ = torch.arange(B_loc, device=device)
            loss = stain_fn(
                pred[idx_, own_ch_v].unsqueeze(1),
                target[idx_, own_ch_v].unsqueeze(1),
                mask,
            )
            total_loss += float(loss)
            n_steps    += 1

            pr_sum, pr_cnt = _masked_pearson(
                pred.cpu(), target.cpu(), mask.cpu(), mask_ok.cpu()
            )
            pearl_sum += pr_sum
            pearl_cnt += pr_cnt

            ssim_sum += _masked_ssim(stain_fn, pred, target, mask, mask_ok)

            # Per-class own-marker Pearson (inline, avoids extra function)
            pred_cpu    = pred.cpu()
            target_cpu  = target.cpu()
            mask_cpu    = mask.cpu()
            mask_ok_cpu = mask_ok.cpu()
            cls_cpu     = class_idx.cpu()
            for b in range(B_loc):
                if not bool(mask_ok_cpu[b]):
                    continue
                m_b = mask_cpu[b, 0]
                if int(m_b.sum()) < 20:
                    continue
                cls = int(cls_cpu[b])
                if cls >= 3:
                    continue
                ch = _OWN_CH[cls]
                p  = pred_cpu[b, ch][m_b];   t = target_cpu[b, ch][m_b]
                pc = p - p.mean();            tc = t - t.mean()
                r  = (pc * tc).sum() / (pc.norm() * tc.norm() + 1e-8)
                pearl_own_sum[cls] += float(r)
                pearl_own_cnt[cls] += 1

            if gt_dom_arr is None:
                all_pos_gt.append(_compute_positivity_batch(target.cpu(), inner_flat, bg_flat))
            all_pos_pred.append(_compute_positivity_batch(pred.cpu(),  inner_flat, bg_flat))
            all_cls_idx.append(class_idx.cpu().numpy())

    # --- P4 spec: population z-score then argmax ---
    pos_pred = np.concatenate(all_pos_pred, axis=0)   # [N, 3]
    cls_all  = np.concatenate(all_cls_idx,  axis=0)   # [N]
    n_items  = len(pos_pred)

    if gt_dom_arr is not None:
        gt_dom = gt_dom_arr[:n_items]   # trim to items actually processed (max_batches)
    else:
        pos_gt = np.concatenate(all_pos_gt, axis=0)   # [N, 3]
        for c in range(3):
            pos_gt[:, c] = (pos_gt[:, c] - pos_gt[:, c].mean()) / (pos_gt[:, c].std() + 1e-8)
        gt_dom = pos_gt.argmax(axis=1)

    for c in range(3):
        pos_pred[:, c] = (pos_pred[:, c] - pos_pred[:, c].mean()) / (pos_pred[:, c].std() + 1e-8)
    pred_dom = pos_pred.argmax(axis=1)
    match    = gt_dom == pred_dom
    cm_arr   = np.zeros((3, 3), dtype=np.int64)
    for i in range(len(gt_dom)):
        cm_arr[gt_dom[i], pred_dom[i]] += 1
    spec_agree   = float(match.mean())
    spec_agree_a = float(match[cls_all == 0].mean()) if (cls_all == 0).any() else 0.0
    spec_agree_n = float(match[cls_all == 1].mean()) if (cls_all == 1).any() else 0.0
    spec_agree_o = float(match[cls_all == 2].mean()) if (cls_all == 2).any() else 0.0

    safe_n  = max(n_steps, 1)
    metrics = {
        "val_loss":      total_loss / safe_n,
        "pearson_gfap":  float(pearl_sum[0] / pearl_cnt[0].clamp(min=1)),
        "pearson_olig2": float(pearl_sum[1] / pearl_cnt[1].clamp(min=1)),
        "pearson_neun":  float(pearl_sum[2] / pearl_cnt[2].clamp(min=1)),
        "ssim_gfap":     float(ssim_sum[0] / safe_n),
        "ssim_olig2":    float(ssim_sum[1] / safe_n),
        "ssim_neun":     float(ssim_sum[2] / safe_n),
        "spec_agree":    spec_agree,
        "spec_agree_a":  spec_agree_a,
        "spec_agree_n":  spec_agree_n,
        "spec_agree_o":  spec_agree_o,
        "own_pearson_a": float(pearl_own_sum[0] / pearl_own_cnt[0].clamp(min=1)),
        "own_pearson_n": float(pearl_own_sum[1] / pearl_own_cnt[1].clamp(min=1)),
        "own_pearson_o": float(pearl_own_sum[2] / pearl_own_cnt[2].clamp(min=1)),
    }
    return metrics, cm_arr


def _brightness_baseline(
    loader:   DataLoader,
    stain_fn: StainingLoss,
    device:   torch.device,
) -> dict[str, float]:
    """Predict per-cell per-channel spatial mean as a constant map.

    Pearson = 0 by construction (constant prediction has zero variance).
    Used as a reference floor for the loss and Pearson curves.
    """
    batch = next(iter(loader))

    target  = batch["image"][:, 1:4].to(device)
    mask    = batch["mask"].unsqueeze(1).to(device)
    mask_ok = _to_bool_tensor(batch["mask_ok"], device)

    with torch.no_grad():
        pred_const = target.mean((-2, -1), keepdim=True).expand_as(target).contiguous()
        loss       = stain_fn(pred_const, target, mask)

        pr_sum, pr_cnt = _masked_pearson(
            pred_const.cpu(), target.cpu(), mask.cpu(), mask_ok.cpu()
        )
        ssim_ch = _masked_ssim(stain_fn, pred_const, target, mask, mask_ok)

    safe = pr_cnt.clamp(min=1)
    return {
        "val_loss":      float(loss),
        "pearson_gfap":  float(pr_sum[0] / safe[0]),
        "pearson_olig2": float(pr_sum[1] / safe[1]),
        "pearson_neun":  float(pr_sum[2] / safe[2]),
        "ssim_gfap":     float(ssim_ch[0]),
        "ssim_olig2":    float(ssim_ch[1]),
        "ssim_neun":     float(ssim_ch[2]),
    }


def _save_panels(
    model:      StemCellNet,
    val_loader: DataLoader,
    cfg:        Config,
    device:     torch.device,
    tag:        str,
    n_panels:   int = 6,
) -> None:
    """Save a (n_panels x 3) figure: BF | predicted composite | GT composite."""
    model.eval()
    batch  = next(iter(val_loader))
    n      = min(n_panels, batch["image"].shape[0])
    bf_in  = batch["image"][:n, 0:1]
    gt_ch  = batch["image"][:n, 1:4]

    with torch.no_grad():
        pred_ch = model(bf_in.to(device))["staining"].cpu()

    fig, axes = plt.subplots(n, 3, figsize=(9, 1.8 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    for j, title in enumerate(["BF (input)", "Pred composite", "GT composite"]):
        axes[0, j].set_title(title, fontsize=8)

    for b in range(n):
        bf_np = bf_in[b, 0].numpy()
        bf_np = (bf_np - bf_np.min()) / (bf_np.max() - bf_np.min() + 1e-8)

        pred_np  = pred_ch[b].numpy()
        gt_np    = gt_ch[b].numpy()
        pred_rgb = colorize_markers(pred_np[0], pred_np[1], pred_np[2])
        gt_rgb   = colorize_markers(gt_np[0],   gt_np[1],   gt_np[2])

        axes[b, 0].imshow(bf_np, cmap="gray", vmin=0, vmax=1)
        axes[b, 1].imshow(pred_rgb)
        axes[b, 2].imshow(gt_rgb)
        for j in range(3):
            axes[b, j].axis("off")

    plt.tight_layout()
    out_path = cfg.outputs_dir / f"training_panels_{tag}.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[train] panels saved -> {out_path}")


# ---------------------------------------------------------------------------
# CSV formatting helper
# ---------------------------------------------------------------------------

_CSV_FLOAT_KEYS = (
    "pearson_gfap", "pearson_olig2", "pearson_neun",
    "ssim_gfap",    "ssim_olig2",    "ssim_neun",
    "spec_agree",   "spec_agree_a",  "spec_agree_n",  "spec_agree_o",
    "own_pearson_a", "own_pearson_n", "own_pearson_o",
)

def _fmt_row(
    epoch: int,
    phase: str,
    loss:  float,
    m:     dict | None = None,
    lr:    str = "",
) -> dict:
    row: dict = {
        "epoch": epoch,
        "phase": phase,
        "loss":  f"{loss:.6f}",
        "lr":    lr,
    }
    for key in _CSV_FLOAT_KEYS:
        val = (m or {}).get(key, "")
        row[key] = f"{val:.6f}" if isinstance(val, float) else val
    return row


# ---------------------------------------------------------------------------
# Curve plot
# ---------------------------------------------------------------------------

def _plot_training_curves(log_path: "Path", out_path: "Path") -> None:
    """Read training_log.csv and save a 3-panel training-curve figure."""
    from pathlib import Path as _Path
    df  = pd.read_csv(_Path(log_path))
    val = df[df["phase"] == "val"].copy()
    trn = df[df["phase"] == "train"].copy()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(trn["epoch"], trn["loss"].astype(float), label="train")
    axes[0].plot(val["epoch"], val["loss"].astype(float), label="val")
    axes[0].set_title("Staining loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()

    for cls, color, label in [("a", "green",     "astro/GFAP"),
                               ("n", "red",        "neuron/NeuN"),
                               ("o", "goldenrod",  "oligo/Olig2")]:
        col = f"own_pearson_{cls}"
        if col in val.columns:
            axes[1].plot(val["epoch"], val[col].astype(float), label=label, color=color)
    axes[1].set_title("Own-marker Pearson per class (val)")
    axes[1].set_xlabel("epoch")
    axes[1].legend()

    for col, label, lw, ls in [
        ("spec_agree",   "overall", 2.0, "-"),
        ("spec_agree_a", "astro",   1.0, "--"),
        ("spec_agree_n", "neuron",  1.0, "--"),
        ("spec_agree_o", "oligo",   1.0, "--"),
    ]:
        if col in val.columns:
            axes[2].plot(val["epoch"], val[col].astype(float),
                         label=label, lw=lw, ls=ls)
    axes[2].axhline(1 / 3, color="gray", ls=":", label="chance (0.33)")
    axes[2].set_ylim(0, 1)
    axes[2].set_title("Spec-agree (val, corrected GT)")
    axes[2].set_xlabel("epoch")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(_Path(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[train] curves saved -> {out_path}")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def train(
    cfg: Config,
    max_cells: int = 0,
    supervise_all_channels: bool = False,
    raw_bf_input: bool = False,
) -> None:
    """Train the network of one replicate-swap fold.

    The training replicate is split into an inner training set and an inner validation
    set (15 %, stratified by lineage and time point), which selects the checkpoint and
    stops the training. The test replicate is never read.

    Checkpoints:
        cfg.checkpoints_dir / 'model.pt'   — best val staining loss
        cfg.checkpoints_dir / 'model_last.pt'   — final epoch
    Logs (CSV):
        cfg.outputs_dir / 'training_log.csv'
    Panels:
        cfg.outputs_dir / 'training_panels_final.png'

    Args:
        cfg:       Config instance.
        max_cells: If > 0, truncate train to this many cells distributed evenly
                   across the 3 dish-label classes, and val to max_cells // 5.
                   Used for smoke runs.
    """
    _seed_everything(cfg.SEED)
    cfg.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    cfg.outputs_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] device={device}  max_cells={max_cells or 'all'}")

    # ── Data ──────────────────────────────────────────────────────────────────
    cells    = build_cell_inventory(cfg)
    masks    = load_mask_cache(cfg)
    s_train  = make_split(cells, fold=cfg.FOLD, split="train")
    train_df, val_df = make_inner_val_split(
        s_train, cfg.VAL_INNER_FRAC, cfg.INNER_SPLIT_SEED)
    # Guard: S_test must never appear in training
    test_sample = {0: 2, 1: 1}[cfg.FOLD]
    assert not (val_df["sample"] == test_sample).any(), (
        f"val_inner contains test sample {test_sample} — leakage!"
    )

    if max_cells > 0:
        # Class-balanced truncation applied to train_inner only
        n_per_class = max_cells // 3
        train_df = (
            pd.concat([
                train_df[train_df["class"] == c].sample(
                    n=min(n_per_class, int((train_df["class"] == c).sum())),
                    random_state=cfg.SEED,
                )
                for c in ["a", "n", "o"]
            ])
            .sample(frac=1, random_state=cfg.SEED)
            .reset_index(drop=True)
        )

    print(f"[train] train={len(train_df):,}  val={len(val_df):,}")

    # Precompute GT dominant marker from labels_cache (raw-pixel P4, validated).
    # Passed to _compute_val_metrics each epoch so spec_agree uses the corrected GT
    # rather than P4 on per-image-normalized maps (which fails for GFAP autofluorescence).
    gt_dom_all: np.ndarray | None = None
    if cfg.labels_cache.exists():
        labels_df  = pd.read_pickle(cfg.labels_cache)
        cells_keys = (cells["class"] + "_" + cells["time_label"] + "_"
                      + cells["sample"].astype(str) + "_" + cells["cell_id"])
        labels_df.index = cells_keys.values
        val_keys     = (val_df["class"] + "_" + val_df["time_label"] + "_"
                        + val_df["sample"].astype(str) + "_" + val_df["cell_id"]).values
        gt_specs_all = labels_df.loc[val_keys,
                           ["spec_gfap", "spec_olig2", "spec_neun"]].values
        gt_dom_all   = gt_specs_all.argmax(axis=1).astype(np.int64)  # [N_val]
        print(f"[train] gt_dom precomputed from labels_cache for {len(val_keys):,} val cells")

    train_ds = StemCellDataset(train_df, cfg=cfg,
                               transform=TrainTransform(cfg, raw_bf=raw_bf_input),
                               mask_cache=masks)
    val_ds   = StemCellDataset(val_df, cfg=cfg,
                               transform=ValTransform(cfg, raw_bf=raw_bf_input),
                               mask_cache=masks)

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True,
        num_workers=cfg.NUM_WORKERS, pin_memory=pin, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False,
        num_workers=cfg.NUM_WORKERS, pin_memory=pin,
    )

    # ── Ellipses for P4 channel-specificity metric ────────────────────────────
    inner_ell = _build_central_ellipse(cfg.PAD_SIZE, cfg.ELLIPSE_INNER_R)
    outer_ell = _build_central_ellipse(cfg.PAD_SIZE, cfg.ELLIPSE_OUTER_R)

    # ── Model + optimizer (encoder + decoder only) ────────────────────────────
    model    = StemCellNet(cfg).to(device)
    stain_fn = StainingLoss(
        l1_w=cfg.STAINING_L1_W,
        ssim_w=cfg.STAINING_SSIM_W,
        pearson_w=cfg.STAINING_PEARSON_W,
        bg_weight=cfg.STAINING_BG_WEIGHT,
    ).to(device)

    params = (list(model.encoder.parameters()) +
              list(model.decoder.parameters()))
    opt    = torch.optim.Adam(params, lr=cfg.LR)
    sched  = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min",
        patience=max(1, cfg.PATIENCE // 2),
        factor=0.5,
    )

    # ── CSV log ───────────────────────────────────────────────────────────────
    log_path   = cfg.outputs_dir / "training_log.csv"
    csv_fields = [
        "epoch", "phase", "loss",
        "pearson_gfap", "pearson_olig2", "pearson_neun",
        "ssim_gfap",    "ssim_olig2",    "ssim_neun",
        "spec_agree",   "spec_agree_a",  "spec_agree_n",  "spec_agree_o",
        "own_pearson_a", "own_pearson_n", "own_pearson_o",
        "lr",
    ]

    best_val   = float("inf")
    patience_c = 0
    epoch      = 0
    val_m:  dict[str, float] = {}
    val_cm: np.ndarray       = np.zeros((3, 3), dtype=np.int64)

    with open(log_path, "w", newline="") as log_fh:
        writer = csv.DictWriter(log_fh, fieldnames=csv_fields)
        writer.writeheader()

        # ── Brightness baseline ───────────────────────────────────────────────
        print("[train] computing brightness baseline ...")
        baseline = _brightness_baseline(val_loader, stain_fn, device)
        writer.writerow(_fmt_row(0, "baseline", baseline["val_loss"],
                                 baseline, lr=f"{cfg.LR:.2e}"))
        log_fh.flush()
        print(f"[train] baseline  loss={baseline['val_loss']:.4f}  "
              f"P_gfap={baseline['pearson_gfap']:.3f}  "
              f"P_olig2={baseline['pearson_olig2']:.3f}  "
              f"P_neun={baseline['pearson_neun']:.3f}")

        # ── Training loop ─────────────────────────────────────────────────────
        for epoch in range(1, cfg.EPOCHS + 1):
            t0 = time.time()

            model.train()
            train_loss = 0.0
            for batch in train_loader:
                bf        = batch["image"][:, 0:1].to(device)
                target    = batch["image"][:, 1:4].to(device)
                mask      = batch["mask"].unsqueeze(1).to(device)
                class_idx = batch["class_idx"]                       # [B] CPU

                opt.zero_grad()
                pred = model(bf)["staining"]                         # [B, 3, H, W]

                # Own-lineage masking: each sample is supervised on its dish-label channel.
                # supervise_all_channels=True (the ablations allch ablation) instead supervises all
                # three marker channels for every cell; default False keeps own-channel only.
                B_tr   = pred.shape[0]
                if supervise_all_channels:
                    loss = stain_fn(pred, target, mask)
                else:
                    own_ch = torch.tensor([_OWN_CH[int(c)] for c in class_idx],
                                          dtype=torch.long, device=device)
                    idx_tr = torch.arange(B_tr, device=device)
                    loss   = stain_fn(
                        pred[idx_tr, own_ch].unsqueeze(1),
                        target[idx_tr, own_ch].unsqueeze(1),
                        mask,
                    )
                loss.backward()
                clip_grad_norm_(params, max_norm=1.0)
                opt.step()
                train_loss += float(loss)
            train_loss /= max(len(train_loader), 1)

            val_m, val_cm = _compute_val_metrics(
                model, val_loader, stain_fn, device, inner_ell, outer_ell,
                gt_dom_arr=gt_dom_all,
            )
            sched.step(val_m["val_loss"])
            current_lr = float(opt.param_groups[0]["lr"])
            elapsed    = time.time() - t0

            print(
                f"[train] epoch {epoch:03d}/{cfg.EPOCHS}  "
                f"train={train_loss:.4f}  val={val_m['val_loss']:.4f}  "
                f"ownP(a={val_m['own_pearson_a']:.3f} "
                f"n={val_m['own_pearson_n']:.3f} "
                f"o={val_m['own_pearson_o']:.3f})  "
                f"spec={val_m['spec_agree']:.3f}"
                f"(a={val_m['spec_agree_a']:.2f} "
                f"n={val_m['spec_agree_n']:.2f} "
                f"o={val_m['spec_agree_o']:.2f})  "
                f"lr={current_lr:.2e}  t={elapsed:.0f}s"
            )

            writer.writerow(_fmt_row(epoch, "train", train_loss,
                                     lr=f"{current_lr:.2e}"))
            writer.writerow(_fmt_row(epoch, "val",   val_m["val_loss"],
                                     val_m, lr=f"{current_lr:.2e}"))
            log_fh.flush()

            if val_m["val_loss"] < best_val:
                best_val   = val_m["val_loss"]
                patience_c = 0
                torch.save({
                    "epoch":                epoch,
                    "model_state_dict":     model.state_dict(),
                    "optimizer_state_dict": opt.state_dict(),
                    "val_loss":             best_val,
                }, cfg.checkpoints_dir / f"{cfg.CKPT_STEM}.pt")
            else:
                patience_c += 1
                if patience_c >= cfg.PATIENCE:
                    print(f"[train] early stopping at epoch {epoch} "
                          f"(no improvement for {cfg.PATIENCE} epochs)")
                    break

    # ── Persist marker confusion matrix from the last completed epoch ───────────────
    cm_path = cfg.outputs_dir / "confusion_matrix.npy"
    np.save(cm_path, val_cm)

    # ── Last checkpoint ───────────────────────────────────────────────────────
    torch.save({
        "epoch":            epoch,
        "model_state_dict": model.state_dict(),
        "val_loss":         val_m.get("val_loss", float("nan")),
    }, cfg.checkpoints_dir / f"{cfg.CKPT_STEM}_last.pt")

    _save_panels(model, val_loader, cfg, device, tag="final")
    _plot_training_curves(log_path, cfg.outputs_dir / "training_curves.png")

    print(f"[train] done.  best_val={best_val:.4f}  "
          f"ckpt={cfg.checkpoints_dir / f'{cfg.CKPT_STEM}.pt'}")


# ---------------------------------------------------------------------------
# Standalone evaluation on a saved checkpoint
# ---------------------------------------------------------------------------

def eval_spec_on_checkpoint(
    cfg:             Config,
    checkpoint_path: "Path | str",
    max_cells:       int = 0,
) -> dict:
    """Load a checkpoint and evaluate the P4 channel-specificity metric.

    GT dominant marker: loaded from cfg.labels_cache (raw-pixel P4, validated).
    Predicted dominant: P4 positivity on model output maps, per-channel z-scored
    across the eval set, then argmax.

    Prints a GT-dominance sanity table (astro->GFAP, neuron->NeuN, oligo->Olig2)
    and the 3x3 predicted-vs-GT confusion matrix.  Raises AssertionError if the
    plurality sanity check fails for any class.

    Returns dict with keys: gt_sanity_a/n/o, cm, spec_agree, spec_agree_a/n/o.
    """
    from pathlib import Path as _Path
    checkpoint_path = _Path(checkpoint_path)

    _seed_everything(cfg.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cells  = build_cell_inventory(cfg)
    masks  = load_mask_cache(cfg)
    val_df = make_split(cells, fold=0, split="test")
    if max_cells > 0:
        n_per = max(1, (max_cells // 5) // 3)
        val_df = (
            pd.concat([
                val_df[val_df["class"] == c].sample(
                    n=min(n_per, int((val_df["class"] == c).sum())),
                    random_state=cfg.SEED,
                )
                for c in ["a", "n", "o"]
            ])
            .sample(frac=1, random_state=cfg.SEED)
            .reset_index(drop=True)
        )

    pin        = device.type == "cuda"
    val_ds     = StemCellDataset(val_df, cfg=cfg, transform=ValTransform(cfg),
                                 mask_cache=masks)
    val_loader = DataLoader(val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False,
                            num_workers=cfg.NUM_WORKERS, pin_memory=pin)

    inner_ell = _build_central_ellipse(cfg.PAD_SIZE, cfg.ELLIPSE_INNER_R)
    outer_ell = _build_central_ellipse(cfg.PAD_SIZE, cfg.ELLIPSE_OUTER_R)

    # --- GT dominant from labels_cache (raw-pixel P4, no model needed) ---
    assert cfg.labels_cache.exists(), (
        f"Labels cache not found: {cfg.labels_cache}\n"
        "Run assign_labels() on the full cell inventory first."
    )
    labels_df  = pd.read_pickle(cfg.labels_cache)
    cells_keys = (cells["class"] + "_" + cells["time_label"] + "_"
                  + cells["sample"].astype(str) + "_" + cells["cell_id"])
    labels_df.index = cells_keys.values   # re-index by cell_key string

    val_keys = (val_df["class"] + "_" + val_df["time_label"] + "_"
                + val_df["sample"].astype(str) + "_" + val_df["cell_id"]).values
    missing = [k for k in val_keys if k not in labels_df.index]
    assert not missing, (
        f"{len(missing)} val cells not found in labels_cache "
        f"(first few: {missing[:5]})"
    )

    gt_specs       = labels_df.loc[val_keys, ["spec_gfap", "spec_olig2", "spec_neun"]].values
    is_uncommitted = labels_df.loc[val_keys, "is_uncommitted"].values  # [N] bool
    gt_dom         = gt_specs.argmax(axis=1)    # [N] in {0=GFAP, 1=Olig2, 2=NeuN}
    cls_all        = val_df["class_idx"].values # [N]

    # --- GT sanity check ---
    markers      = ["GFAP", "Olig2", "NeuN"]
    EXPECTED_DOM = [("a", 0, 0), ("n", 1, 2), ("o", 2, 1)]
    print()
    print("[spec_eval] GT dominance sanity check (plurality must match expected):")
    sanity_ok = True
    gt_sanity: dict[str, float] = {}
    for cls_letter, cls_idx, exp_ch in EXPECTED_DOM:
        m = cls_all == cls_idx
        if not m.any():
            continue
        counts   = np.bincount(gt_dom[m], minlength=3)
        frac_exp = float((gt_dom[m] == exp_ch).mean())

        if cls_letter == "n":
            # Neuron: two-part check — NeuN >= 40% overall AND plurality among
            # committed cells (uncommitted progenitors are legitimately GFAP+).
            ok_frac = frac_exp >= 0.40
            m_comm  = m & ~is_uncommitted
            if m_comm.any():
                comm_counts  = np.bincount(gt_dom[m_comm], minlength=3)
                ok_plurality = int(comm_counts.argmax()) == exp_ch
                comm_detail  = markers[int(comm_counts.argmax())]
            else:
                ok_plurality = False
                comm_detail  = "none"
            ok     = ok_frac and ok_plurality
            status = "OK  " if ok else "FAIL"
            print(f"  [{status}] class=n  "
                  f"frac(NeuN)={frac_exp:.1%}>=40%:{ok_frac}  "
                  f"committed_plurality={comm_detail}  "
                  f"counts={dict(zip(markers, counts.tolist()))}")
        else:
            plurality = int(counts.argmax())
            ok        = plurality == exp_ch
            status    = "OK  " if ok else "FAIL"
            print(f"  [{status}] class={cls_letter}  "
                  f"GT-plurality={markers[plurality]}  "
                  f"frac({markers[exp_ch]})={frac_exp:.1%}  "
                  f"counts={dict(zip(markers, counts.tolist()))}")

        sanity_ok &= ok
        gt_sanity[f"gt_sanity_{cls_letter}"] = frac_exp

    if not sanity_ok:
        raise AssertionError(
            "[spec_eval] SANITY FAILED: GT dominant marker does not track dish class. "
            "Key mismatch or unexpected biology -- inspect counts above."
        )

    # --- Model forward pass: collect predicted positivity ---
    model = StemCellNet(cfg).to(device)
    ckpt  = torch.load(checkpoint_path, map_location=device, weights_only=True)
    load_weights(model, ckpt["model_state_dict"])
    print(f"\n[spec_eval] loaded epoch={ckpt.get('epoch', '?')}  "
          f"val_loss={ckpt.get('val_loss', float('nan')):.4f}  "
          f"checkpoint={checkpoint_path}")

    inner_flat = inner_ell.ravel()
    bg_flat    = ~outer_ell.ravel()
    all_pos_pred: list[np.ndarray] = []

    model.eval()
    with torch.no_grad():
        for batch in val_loader:
            bf   = batch["image"][:, 0:1].to(device)
            pred = model(bf)["staining"].cpu()   # [B, 3, H, W]
            all_pos_pred.append(
                _compute_positivity_batch(pred, inner_flat, bg_flat)
            )

    pos_pred = np.concatenate(all_pos_pred, axis=0)   # [N, 3]
    for c in range(3):
        pos_pred[:, c] = ((pos_pred[:, c] - pos_pred[:, c].mean())
                          / (pos_pred[:, c].std() + 1e-8))
    pred_dom = pos_pred.argmax(axis=1)   # [N]

    # --- Marker agreement + confusion matrix ---
    match  = pred_dom == gt_dom
    cm_arr = np.zeros((3, 3), dtype=np.int64)
    for i in range(len(gt_dom)):
        cm_arr[gt_dom[i], pred_dom[i]] += 1

    spec_agree   = float(match.mean())
    spec_agree_a = float(match[cls_all == 0].mean()) if (cls_all == 0).any() else 0.0
    spec_agree_n = float(match[cls_all == 1].mean()) if (cls_all == 1).any() else 0.0
    spec_agree_o = float(match[cls_all == 2].mean()) if (cls_all == 2).any() else 0.0

    print()
    print("[spec_eval] Confusion matrix (rows=GT dominant, cols=predicted dominant):")
    print(f"         {'  '.join(f'{m:>6}' for m in markers)}")
    for i, m_name in enumerate(markers):
        n_row  = int(cm_arr[i].sum())
        pct_ok = 100 * int(cm_arr[i, i]) / max(n_row, 1)
        print(f"  {m_name:>5} : {'  '.join(f'{int(cm_arr[i,j]):>6}' for j in range(3))}"
              f"   ({pct_ok:.0f}% correct, n={n_row})")

    print(f"[spec_eval] spec_agree={spec_agree:.3f}"
          f"  (a={spec_agree_a:.3f}"
          f"  n={spec_agree_n:.3f}"
          f"  o={spec_agree_o:.3f})")

    return {
        **gt_sanity,
        "cm":           cm_arr,
        "spec_agree":   spec_agree,
        "spec_agree_a": spec_agree_a,
        "spec_agree_n": spec_agree_n,
        "spec_agree_o": spec_agree_o,
    }
