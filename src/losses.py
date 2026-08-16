from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# SSIM helpers (no external dependency)
# ---------------------------------------------------------------------------

def _gaussian_window(size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Return a normalised [size, size] Gaussian kernel."""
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
    Normalised so spatial weights sum to 1 per image; degenerate masks (< 10 px)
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
        """Build a normalised soft weight map from a bool foreground mask.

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
        w:    [B, 1, H, W] normalised weights (sum to 1)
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
