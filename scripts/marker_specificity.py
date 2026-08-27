"""Marker specificity: is the reconstruction marker-aware or just "a stain"?

Confusion matrix reuses the P4 positivity vectors already cached by the fidelity analysis
(pos_pred_gfap/olig2/neun, pos_real_gfap/olig2/neun) -- no GPU pass needed.
Cross-channel bleed (predicted own channel vs the REAL *other* channels)
needs one light inference pass since the fidelity analysis only cached same-channel Pearson.

Requires outputs/paper_recon/percell/r1_f{0,1}.pkl.gz (run reconstruction_fidelity.py first).

Run from project root:
    python scripts/marker_specificity.py [--max-cells N]
"""
from __future__ import annotations

import argparse
import dataclasses
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, ".")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import Config
from src.dataset import build_cell_inventory, load_mask_cache, make_split, StemCellDataset
from src.model import StemCellNet
from src.transforms import ValTransform
from src.train_stage1 import _OWN_CH

from _common import (
    PERCELDIR, TABDIR, SEED, SINGLE_W, OKABE_ITO,
    bootstrap_ci, metrics_leaf, update_metrics_json, save_fig,
)

MARKER_NAMES = ["GFAP", "Olig2", "NeuN"]   # index order 0,1,2
IDX_TO_CLASS = {0: "a", 1: "n", 2: "o"}


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64); b = b.astype(np.float64)
    if a.size < 2:
        return float("nan")
    ac = a - a.mean(); bc = b - b.mean()
    denom = np.sqrt((ac * ac).sum() * (bc * bc).sum())
    if denom < 1e-12:
        return float("nan")
    return float((ac * bc).sum() / denom)


def compute_bleed(fold: int, device: torch.device, max_cells: int = 0) -> pd.DataFrame:
    """Per cell: pearson of predicted own channel vs each of the two REAL other channels."""
    cfg = dataclasses.replace(Config.default(), FOLD=fold)
    cells = build_cell_inventory(cfg)
    masks = load_mask_cache(cfg)
    test_df = make_split(cells, fold=fold, split="test")
    if max_cells > 0:
        test_df = test_df.sample(n=min(max_cells, len(test_df)), random_state=SEED).reset_index(drop=True)

    ckpt_path = cfg.checkpoints_dir / f"stage1_f{fold}_best.pt"
    model = StemCellNet(cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    ds = StemCellDataset(test_df, cfg, ValTransform(cfg), masks)
    loader = DataLoader(ds, batch_size=cfg.BATCH_SIZE, shuffle=False,
                        num_workers=cfg.NUM_WORKERS, pin_memory=(device.type == "cuda"))

    rows = []
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"r4 bleed fold{fold}", unit="batch"):
            bf     = batch["image"][:, 0:1].to(device)
            target = batch["image"][:, 1:4].numpy()
            mask   = batch["mask"].numpy().astype(bool)
            pred   = model(bf)["staining"].cpu().numpy()
            class_idx = batch["class_idx"].numpy()
            B = pred.shape[0]
            for b in range(B):
                cls = int(class_idx[b])
                own_ch = _OWN_CH[cls]
                other_chs = [c for c in range(3) if c != own_ch]
                m = mask[b]
                if int(m.sum()) < 2:
                    continue
                bleed = {
                    f"bleed_{MARKER_NAMES[oc].lower()}": _pearson(pred[b, own_ch][m], target[b, oc][m])
                    for oc in other_chs
                }
                rows.append({
                    "cell_key": f"{IDX_TO_CLASS[cls]}_{batch['time_label'][b]}_{int(batch['sample'][b])}_{batch['cell_id'][b]}",
                    "fold": fold, "class": IDX_TO_CLASS[cls], **bleed,
                })
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def fig_spec_confmat(cm: np.ndarray) -> None:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(SINGLE_W, SINGLE_W))
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels(MARKER_NAMES); ax.set_yticklabels(MARKER_NAMES)
    ax.set_xlabel("Predicted dominant marker"); ax.set_ylabel("Real (GT) dominant marker")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i,j]}\n({100*cm_norm[i,j]:.0f}%)", ha="center", va="center",
                    fontsize=6.5, color="white" if cm_norm[i, j] > 0.6 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, label="row-normalised fraction")
    ax.set_title("the specificity analysis: marker-identity confusion", fontsize=8)
    fig.tight_layout()
    save_fig(fig, "F_spec_confmat")


def fig_spec_bars(per_class_agree: dict) -> None:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(SINGLE_W, 2.4))
    labels = list(per_class_agree.keys())
    vals = [per_class_agree[k] for k in labels]
    colors = [OKABE_ITO["green"], OKABE_ITO["vermillion"], OKABE_ITO["orange"]]
    ax.bar(range(len(labels)), vals, color=colors, width=0.55)
    ax.axhline(1 / 3, color="gray", ls=":", label="chance (0.333)")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels)
    ax.set_ylabel("Specificity agreement")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=6)
    ax.set_title("the specificity analysis: per-class agreement vs chance", fontsize=8)
    fig.tight_layout()
    save_fig(fig, "F_spec_bars")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-cells", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[r4] device={device}")

    r1_paths = {f: PERCELDIR / f"r1_f{f}.pkl.gz" for f in (0, 1)}
    for f in (0, 1):
        assert r1_paths[f].exists(), f"the fidelity analysis must run first: missing {r1_paths[f]}"
    r1_df = pd.concat([pd.read_pickle(r1_paths[f]) for f in (0, 1)], ignore_index=True)

    # --- confusion matrix from the fidelity analysis' cached positivity vectors (no GPU pass) ---
    pos_pred = r1_df[["pos_pred_gfap", "pos_pred_olig2", "pos_pred_neun"]].values.astype(np.float64)
    pos_real = r1_df[["pos_real_gfap", "pos_real_olig2", "pos_real_neun"]].values.astype(np.float64)

    def _zscore_argmax(pos: np.ndarray) -> np.ndarray:
        z = (pos - pos.mean(axis=0, keepdims=True)) / (pos.std(axis=0, keepdims=True) + 1e-8)
        return z.argmax(axis=1)

    pred_dom = _zscore_argmax(pos_pred)
    real_dom = _zscore_argmax(pos_real)

    cm = np.zeros((3, 3), dtype=np.int64)
    for i in range(len(pred_dom)):
        cm[real_dom[i], pred_dom[i]] += 1
    match = pred_dom == real_dom
    agree_overall = float(match.mean())
    per_class_agree = {}
    class_names = {"a": "Astrocyte", "n": "Neuron", "o": "Oligodendrocyte"}
    for cls, g_idx in r1_df.groupby("class").groups.items():
        idx = np.array(g_idx)
        per_class_agree[class_names[cls]] = float(match[idx].mean())

    print("\n[r4] === marker-identity confusion (rows=real, cols=predicted; GFAP/Olig2/NeuN) ===")
    for i in range(3):
        print(f"  {MARKER_NAMES[i]:>6}: {cm[i].tolist()}  (n={cm[i].sum()})")
    print(f"  overall agreement: {agree_overall:.4f}  (chance=0.333)")
    for cls_name, v in per_class_agree.items():
        print(f"  {cls_name}: {v:.4f}")

    # --- cross-channel bleed (fresh light inference pass) ---
    bleed_dfs = [compute_bleed(f, device, max_cells=args.max_cells) for f in (0, 1)]
    bleed_df = pd.concat(bleed_dfs, ignore_index=True)
    bleed_path = PERCELDIR / "r4_bleed.pkl.gz"
    bleed_df.to_pickle(bleed_path)
    print(f"\n[r4] wrote {bleed_path}")

    bleed_summary = {}
    for col in [c for c in bleed_df.columns if c.startswith("bleed_")]:
        v, lo, hi = bootstrap_ci(bleed_df[col].values)
        bleed_summary[col] = metrics_leaf(v, lo, hi, int(bleed_df[col].notna().sum()))
        print(f"  {col}: {v:.4f} [{lo:.4f},{hi:.4f}]  (0 = no bleed, i.e. pure marker-specific signal)")

    r4_metrics = {
        "spec_agree_overall": metrics_leaf(agree_overall, *bootstrap_ci((match).astype(float))[1:], len(match)),
        "spec_agree_per_class": per_class_agree,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_order": MARKER_NAMES,
        "cross_channel_bleed": bleed_summary,
        "chance": 1 / 3,
    }
    update_metrics_json("r4", r4_metrics)

    agg_df = pd.DataFrame([
        {"class": "overall", "agreement": agree_overall, "n": len(match)},
        *[{"class": k, "agreement": v, "n": int((r1_df["class"] == {"Astrocyte": "a", "Neuron": "n", "Oligodendrocyte": "o"}[k]).sum())}
          for k, v in per_class_agree.items()],
    ])
    agg_path = TABDIR / "T_r4_specificity.csv"
    agg_df.round(4).to_csv(agg_path, index=False)
    print(f"[r4] wrote {agg_path}")

    print("\n[r4] === GREEN-LIGHT CHECK ===")
    print(f"  overall agreement {agree_overall:.4f} vs chance 0.333: "
         f"{'PASS' if agree_overall > 0.333 else 'FAIL'}")

    print("\n[r4] plotting figures ...")
    fig_spec_confmat(cm)
    fig_spec_bars(per_class_agree)
    print("[r4] done.")


if __name__ == "__main__":
    main()
