from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import Config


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
