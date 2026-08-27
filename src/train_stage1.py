from __future__ import annotations

import csv
import random
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")   # non-interactive backend; safe on headless servers
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from src.config import Config
from src.dataset import build_cell_inventory, load_mask_cache, make_split, make_inner_val_split, StemCellDataset
from src.losses import StainingLoss
from src.model import StemCellNet
from src.transforms import TrainTransform, ValTransform
from src.visualize import colorize_markers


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
    """Return bool [pad, pad] circle centred at (pad/2, pad/2)."""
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
    out_path = cfg.outputs_dir / f"stage1_panels_{tag}.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[stage1] panels saved -> {out_path}")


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
    """Read stage1_log.csv and save a 3-panel training-curve figure."""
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
    print(f"[stage1] curves saved -> {out_path}")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def train_stage1(
    cfg: Config,
    max_cells: int = 0,
    supervise_all_channels: bool = False,
    raw_bf_input: bool = False,
) -> None:
    """Self-supervised virtual-staining pretraining (Stage 1).

    Uses fold-0 split: sample 1 = train, sample 2 = val (consistent with the
    Stage-2 evaluation protocol; training on both samples is equally valid for
    SSL since no labels are used).

    Only encoder + decoder parameters are updated; task heads receive no
    gradients and remain at their random initialisation.

    Checkpoints:
        cfg.checkpoints_dir / 'stage1_best.pt'   — best val staining loss
        cfg.checkpoints_dir / 'stage1_last.pt'   — final epoch
    Logs (CSV):
        cfg.outputs_dir / 'stage1_log.csv'
    Panels:
        cfg.outputs_dir / 'stage1_panels_final.png'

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
    print(f"[stage1] device={device}  max_cells={max_cells or 'all'}")

    # ── Data ──────────────────────────────────────────────────────────────────
    cells    = build_cell_inventory(cfg)
    masks    = load_mask_cache(cfg)
    s_train  = make_split(cells, fold=cfg.FOLD, split="train")
    train_df, val_df = make_inner_val_split(
        s_train, cfg.VAL_INNER_FRAC, cfg.INNER_SPLIT_SEED)
    # Guard: S_test must never appear in Stage-1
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

    print(f"[stage1] train={len(train_df):,}  val={len(val_df):,}")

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
        print(f"[stage1] gt_dom precomputed from labels_cache for {len(val_keys):,} val cells")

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

    # ── Model + optimiser (encoder + decoder only) ────────────────────────────
    model    = StemCellNet(cfg).to(device)
    stain_fn = StainingLoss(
        l1_w=cfg.STAINING_L1_W,
        ssim_w=cfg.STAINING_SSIM_W,
        pearson_w=cfg.STAINING_PEARSON_W,
        bg_weight=cfg.STAINING_BG_WEIGHT,
    ).to(device)

    params = (list(model.encoder.parameters()) +
              list(model.decoder.parameters()))
    opt    = torch.optim.Adam(params, lr=cfg.LR_STAGE1)
    sched  = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min",
        patience=max(1, cfg.PATIENCE_STAGE1 // 2),
        factor=0.5,
    )

    # ── CSV log ───────────────────────────────────────────────────────────────
    log_path   = cfg.outputs_dir / "stage1_log.csv"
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
        print("[stage1] computing brightness baseline ...")
        baseline = _brightness_baseline(val_loader, stain_fn, device)
        writer.writerow(_fmt_row(0, "baseline", baseline["val_loss"],
                                 baseline, lr=f"{cfg.LR_STAGE1:.2e}"))
        log_fh.flush()
        print(f"[stage1] baseline  loss={baseline['val_loss']:.4f}  "
              f"P_gfap={baseline['pearson_gfap']:.3f}  "
              f"P_olig2={baseline['pearson_olig2']:.3f}  "
              f"P_neun={baseline['pearson_neun']:.3f}")

        # ── Training loop ─────────────────────────────────────────────────────
        for epoch in range(1, cfg.EPOCHS_STAGE1 + 1):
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
                f"[stage1] epoch {epoch:03d}/{cfg.EPOCHS_STAGE1}  "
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
                }, cfg.checkpoints_dir / f"{cfg.STAGE1_CKPT_NAME}.pt")
            else:
                patience_c += 1
                if patience_c >= cfg.PATIENCE_STAGE1:
                    print(f"[stage1] early stopping at epoch {epoch} "
                          f"(no improvement for {cfg.PATIENCE_STAGE1} epochs)")
                    break

    # ── Persist marker confusion matrix from the last completed epoch ───────────────
    cm_path = cfg.outputs_dir / "stage1_cm.npy"
    np.save(cm_path, val_cm)

    # ── Last checkpoint ───────────────────────────────────────────────────────
    torch.save({
        "epoch":            epoch,
        "model_state_dict": model.state_dict(),
        "val_loss":         val_m.get("val_loss", float("nan")),
    }, cfg.checkpoints_dir / f"{cfg.STAGE1_CKPT_NAME}_last.pt")

    _save_panels(model, val_loader, cfg, device, tag="final")
    _plot_training_curves(log_path, cfg.outputs_dir / "stage1_curves.png")

    print(f"[stage1] done.  best_val={best_val:.4f}  "
          f"ckpt={cfg.checkpoints_dir / f'{cfg.STAGE1_CKPT_NAME}.pt'}")


# ---------------------------------------------------------------------------
# Standalone evaluation on a saved checkpoint
# ---------------------------------------------------------------------------

def eval_spec_on_checkpoint(
    cfg:             Config,
    checkpoint_path: "Path | str",
    max_cells:       int = 0,
) -> dict:
    """Load a Stage-1 checkpoint and evaluate the P4 channel-specificity metric.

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
    model.load_state_dict(ckpt["model_state_dict"])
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
