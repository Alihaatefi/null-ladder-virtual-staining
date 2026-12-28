"""Train the networks of the paper: its own two folds, the baselines, the seeds and the ablations.

Nothing here is needed to check a number: the trained weights are released. The script states
how each of them was made. All runs share the preprocessing, the replicate-swap split and the
inner validation split (15 % of the training replicate) of `src/model.py`; the test replicate
is never read.

    run           supervision   loss                                  epochs  selected on
    main          own marker    0.5 L1 + 0.5 (1-SSIM) + 2 (1-r)       50      validation loss
    own           own marker    same                                  50      validation loss
    allch         all three     same                                  50      validation loss
    regression    all three     masked L1                             50      masked L1
    pix2pix       all three     least-squares GAN + 100 x masked L1   60      masked L1
    earlymid      own marker    same as main, last time point left out 50     own-marker masked L1
    ablation:<v>  see VARIANTS  fold 0, 36,000 cells                  20      validation loss

Adam at 1e-3 with batches of 64 and gradient norms clipped at 1 (pix2pix: 2e-4 and betas 0.5,
0.999). `main`, `own`, `allch` and the ablations halve the learning rate after five epochs
without improvement. Weights go to `trained/`, never to `checkpoints/` or `weights/`.

Seeds. `main` and the ablations use seed 42. For `own` and `allch` the seed was set after the
initial weights had been drawn, so it fixes the order of the data and the augmentation and the
initial weights differ from run to run. The first run of each baseline and the `earlymid` runs
were not seeded; the other two baseline runs used 123 and 456. A repeated run therefore gives
an independent sample of the same procedure, not the same weights.

Run from the repository root, after `python -m analyses.prepare`, for example:
    python -m training.train own --seed 123 --fold 0
    python -m training.train ablation:l1_only
"""
from __future__ import annotations

import argparse
import dataclasses
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from src.model import (_OWN_CH, Config, StainingLoss, StemCellDataset, StemCellNet, TrainTransform, ValTransform,
                       build_cell_inventory, load_mask_cache, make_inner_val_split, make_split, precompute_masks)
from src.model import train as train_main

OUT = Path("trained")
LATE = {"a": "2d", "n": "5d", "o": "3d"}
# ablation -> weights of L1, 1-SSIM and 1-r; all-channel supervision; brightfield without the z-score
VARIANTS = {"full": (0.5, 0.5, 2.0, False, False), "l1_heavy": (2.0, 0.5, 0.5, False, False),
            "l1_ssim": (0.5, 0.5, 0.0, False, False), "l1_only": (1.0, 0.0, 0.0, False, False),
            "allch": (0.5, 0.5, 2.0, True, False), "raw_bf": (0.5, 0.5, 2.0, False, True)}


class PatchGAN(nn.Module):
    """The pix2pix discriminator on the brightfield plane and three marker maps (0.66 M parameters)."""

    def __init__(self, in_ch: int = 4, base: int = 64) -> None:
        super().__init__()

        def block(i: int, o: int, norm: bool = True) -> list[nn.Module]:
            layers: list[nn.Module] = [nn.Conv2d(i, o, 4, 2, 1)]
            if norm:
                layers.append(nn.BatchNorm2d(o))
            return layers + [nn.LeakyReLU(0.2, inplace=True)]

        self.net = nn.Sequential(*block(in_ch, base, norm=False), *block(base, base * 2), *block(base * 2, base * 4),
                                 nn.Conv2d(base * 4, 1, 4, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.expand_as(pred)
    return (torch.abs(pred - target) * m).sum() / (m.sum() + 1e-6)


def own_marker(x: torch.Tensor, class_idx: torch.Tensor) -> torch.Tensor:
    """The channel each cell is supervised on, as [B, 1, H, W]."""
    ch = torch.tensor([_OWN_CH[int(c)] for c in class_idx], device=x.device)
    return x[torch.arange(len(x), device=x.device), ch].unsqueeze(1)


def masks_for(cfg: Config, cells: pd.DataFrame) -> dict:
    if not cfg.mask_cache.exists():
        precompute_masks(cfg, cells)
    return load_mask_cache(cfg)


def loaders(cfg: Config, early_only: bool) -> tuple[DataLoader, DataLoader]:
    cells = build_cell_inventory(cfg)
    masks = masks_for(cfg, cells)
    pool = make_split(cells, fold=cfg.FOLD, split="train")
    if early_only:
        pool = pool[pool["time_label"] != pool["class"].map(LATE)].reset_index(drop=True)
    tr, va = make_inner_val_split(pool, cfg.VAL_INNER_FRAC, cfg.INNER_SPLIT_SEED)
    opts = dict(batch_size=cfg.BATCH_SIZE, num_workers=cfg.NUM_WORKERS, pin_memory=torch.cuda.is_available())
    return (DataLoader(StemCellDataset(tr, cfg, TrainTransform(cfg), masks), shuffle=True, drop_last=True, **opts),
            DataLoader(StemCellDataset(va, cfg, ValTransform(cfg), masks), shuffle=False, **opts))


def batch_to(b: dict, dev: torch.device) -> tuple:
    return b["image"][:, 0:1].to(dev), b["image"][:, 1:4].to(dev), b["mask"].unsqueeze(1).to(dev), b["class_idx"]


def make_losses(kind: str, cfg: Config, dev: torch.device):
    """(training loss, validation loss), each called as f(pred, target, mask, class_idx)."""
    stain = StainingLoss(l1_w=cfg.STAINING_L1_W, ssim_w=cfg.STAINING_SSIM_W, pearson_w=cfg.STAINING_PEARSON_W,
                         bg_weight=cfg.STAINING_BG_WEIGHT).to(dev)

    def own_loss(p, t, m, c):
        return stain(own_marker(p, c), own_marker(t, c), m)

    def all_loss(p, t, m, c):
        return stain(p, t, m)

    def l1_all(p, t, m, c):
        return masked_l1(p, t, m)

    def l1_own(p, t, m, c):
        return masked_l1(own_marker(p, c), own_marker(t, c), m)

    return {"own": (own_loss, own_loss), "allch": (all_loss, all_loss), "regression": (l1_all, l1_all),
            "pix2pix": (l1_all, l1_all), "earlymid": (own_loss, l1_own)}[kind]


def fit(kind: str, fold: int, seed: int | None, name: str) -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = dataclasses.replace(Config.default(), FOLD=fold)
    if seed is not None and kind in ("regression", "pix2pix"):
        seed_all(seed)
    train_loader, val_loader = loaders(cfg, early_only=(kind == "earlymid"))
    net = StemCellNet(cfg).to(dev)
    params = list(net.parameters())
    loss_fn, val_fn = make_losses(kind, cfg, dev)
    gan = kind == "pix2pix"
    if gan:
        disc, mse = PatchGAN(1 + cfg.N_MARKER_CH).to(dev), nn.MSELoss()
        opt = torch.optim.Adam(params, lr=2e-4, betas=(0.5, 0.999))
        opt_d = torch.optim.Adam(disc.parameters(), lr=2e-4, betas=(0.5, 0.999))
    else:
        opt = torch.optim.Adam(params, lr=cfg.LR)
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", patience=max(1, cfg.PATIENCE // 2), factor=0.5) \
        if kind in ("own", "allch") else None
    if seed is not None and kind in ("own", "allch"):
        seed_all(seed)                              # after the initial weights; see the docstring

    best, epochs = float("inf"), 60 if gan else 50
    for epoch in range(1, epochs + 1):
        net.train()
        t0 = time.time()
        for b in train_loader:
            bf, target, mask, cls = batch_to(b, dev)
            pred = net(bf)["staining"]
            if gan:
                opt_d.zero_grad()
                real_d, fake_d = disc(torch.cat([bf, target], 1)), disc(torch.cat([bf, pred.detach()], 1))
                (0.5 * (mse(real_d, torch.ones_like(real_d)) + mse(fake_d, torch.zeros_like(fake_d)))).backward()
                opt_d.step()
            opt.zero_grad()
            loss = loss_fn(pred, target, mask, cls)
            if gan:
                fooled = disc(torch.cat([bf, pred], 1))
                loss = mse(fooled, torch.ones_like(fooled)) + 100.0 * loss
            loss.backward()
            clip_grad_norm_(params, 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            val = float(np.mean([val_fn(net(x)["staining"], t, m, c).item()
                                 for x, t, m, c in (batch_to(b, dev) for b in val_loader)]))
        if plateau is not None:
            plateau.step(val)
        if val < best:
            best = val
            torch.save({"model_state_dict": net.state_dict(), "epoch": epoch}, OUT / f"{name}.pt")
        print(f"[{name}] epoch {epoch:02d}/{epochs}  val {val:.4f}  best {best:.4f}  {time.time() - t0:.0f} s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="main, own, allch, regression, pix2pix, earlymid or ablation:<variant>")
    ap.add_argument("--fold", type=int, choices=(0, 1), default=0)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    cfg = dataclasses.replace(Config.default(), FOLD=args.fold, checkpoints_dir=OUT, outputs_dir=OUT / "logs")
    if args.run == "main" or args.run.startswith("ablation:"):
        masks_for(cfg, build_cell_inventory(cfg))
    if args.run == "main":
        train_main(dataclasses.replace(cfg, CKPT_STEM=f"main_fold{args.fold}"))
    elif args.run.startswith("ablation:"):
        variant = args.run.split(":", 1)[1]
        l1, ssim, r, all_channels, raw = VARIANTS[variant]
        train_main(dataclasses.replace(cfg, FOLD=0, EPOCHS=20, PATIENCE=20, STAINING_L1_W=l1, STAINING_SSIM_W=ssim,
                                       STAINING_PEARSON_W=r, CKPT_STEM=f"ablation_{variant}_fold0"),
                   max_cells=36_000, supervise_all_channels=all_channels, raw_bf_input=raw)
    elif args.run in ("own", "allch", "regression", "pix2pix", "earlymid"):
        tag = f"_seed{args.seed}" if args.seed is not None else ""
        fit(args.run, args.fold, args.seed, f"{args.run}{tag}_fold{args.fold}")
    else:
        ap.error(f"unknown run {args.run!r}")


if __name__ == "__main__":
    main()
