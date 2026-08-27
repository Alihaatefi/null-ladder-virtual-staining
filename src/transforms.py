from __future__ import annotations
import random

import numpy as np
import torch

from src.config import Config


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

    When a dimension is smaller than target: symmetric padding (off-centre by
    1 px when the amount is odd).
    When a dimension is larger than target: centre-crop, keeping the cell (which
    is always centred) intact.  This can happen for a small fraction of images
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

    # --- centre-crop oversized axes first ---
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
        # Default False preserves the exact production behaviour.
        self._raw_bf = raw_bf

    def __call__(self, sample: dict) -> dict:
        image = sample["image"].numpy().copy()   # [4, H, W] float32
        mask  = sample["mask"].numpy().copy()    # [H, W]    bool

        # 1. Pad
        image = center_pad(image, self._pad, "reflect")
        mask  = center_pad(mask,  self._pad, "constant", constant_value=False)

        # 2–3. Normalise (strictly separate per channel role)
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
        # Default False preserves the exact production behaviour.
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
