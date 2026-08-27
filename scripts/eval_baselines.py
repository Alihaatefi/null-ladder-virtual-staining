"""Evaluate the learned baselines (regression, pix2pix) and the main own-channel
model under the SAME replicate-swap protocol and the SAME metrics, on the full
held-out test set. Inference only. Produces the paper's comparison table.

Metrics per model (2-fold average): own-marker Pearson (overall + per lineage),
per-channel Pearson (GFAP/Olig2/NeuN), color angular error (overall + per lineage),
own-channel MAE.
"""
from __future__ import annotations
import sys, dataclasses
sys.path.insert(0, ".")
import numpy as np
import torch
import pandas as pd
from torch.utils.data import DataLoader
from src.config import Config
from src.dataset import build_cell_inventory, load_mask_cache, make_split, StemCellDataset
from src.transforms import ValTransform
from src.model import StemCellNet

OWN = {"a": 0, "o": 1, "n": 2}          # cell class -> own marker channel
LINE = {"a": "Astro", "n": "Neuron", "o": "Oligo"}
IDX2CLS = {0: "a", 1: "n", 2: "o"}      # class_idx -> class (cfg.CLASS_TO_IDX)

MODELS = {
    "main (own-ch)":   lambda f: (f"checkpoints/stage1_f{f}_best.pt", "model_state_dict"),
    "regression":      lambda f: (f"checkpoints/baseline/regression_f{f}_best.pt", "model"),
    "pix2pix":         lambda f: (f"checkpoints/baseline/pix2pix_f{f}_best.pt", "model"),
}


def masked_pearson(a, b, m):
    x = a[m]; y = b[m]
    if x.size < 5 or x.std() < 1e-6 or y.std() < 1e-6:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def angular(pred3, real3, mask):        # [3,H,W],[3,H,W],[H,W]
    dot = (pred3 * real3).sum(0)
    pn = np.linalg.norm(pred3, axis=0); rn = np.linalg.norm(real3, axis=0)
    valid = mask & (pn > 1e-2) & (rn > 1e-2)
    if valid.sum() < 5:
        return np.nan
    cos = np.clip(dot[valid] / (pn[valid] * rn[valid] + 1e-8), -1, 1)
    return float(np.degrees(np.arccos(cos)).mean())


def eval_model(path, key, dev):
    recs = []
    for fold in [0, 1]:
        cfg = dataclasses.replace(Config.default(), FOLD=fold)
        cells = build_cell_inventory(cfg); masks = load_mask_cache(cfg)
        test = make_split(cells, fold=fold, split="test")
        model = StemCellNet(cfg).to(dev)
        st = torch.load(path(fold)[0], map_location=dev)
        model.load_state_dict(st[path(fold)[1]]); model.eval()
        ds = StemCellDataset(test.reset_index(drop=True), cfg=cfg, transform=ValTransform(cfg), mask_cache=masks)
        loader = DataLoader(ds, batch_size=256, num_workers=cfg.NUM_WORKERS, pin_memory=True)
        with torch.no_grad():
            for b in loader:
                bf = b["image"][:, 0:1].to(dev)
                real3 = b["image"][:, 1:4].numpy()
                mask = b["mask"].numpy().astype(bool)
                pred3 = model(bf)["staining"].cpu().numpy()
                cidx = b["class_idx"].numpy()
                for i in range(bf.shape[0]):
                    cls = IDX2CLS[int(cidx[i])]; own = OWN[cls]; m = mask[i]
                    recs.append(dict(
                        cls=cls,
                        own_r=masked_pearson(pred3[i, own], real3[i, own], m),
                        r_g=masked_pearson(pred3[i, 0], real3[i, 0], m),
                        r_o=masked_pearson(pred3[i, 1], real3[i, 1], m),
                        r_n=masked_pearson(pred3[i, 2], real3[i, 2], m),
                        ang=angular(pred3[i], real3[i], m),
                        mae_own=float(np.abs(pred3[i, own] - real3[i, own])[m].mean()) if m.sum() else np.nan,
                    ))
    return pd.DataFrame(recs)


def summarize(df):
    s = {}
    s["own_rho"] = df["own_r"].mean()
    s["GFAP"] = df["r_g"].mean(); s["Olig2"] = df["r_o"].mean(); s["NeuN"] = df["r_n"].mean()
    s["angular"] = df["ang"].mean()
    s["MAE_own"] = df["mae_own"].mean()
    for c in ["a", "n", "o"]:
        sub = df[df.cls == c]
        s[f"rho_{LINE[c]}"] = sub["own_r"].mean()
        s[f"ang_{LINE[c]}"] = sub["ang"].mean()
    return s


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev, flush=True)
    rows = {}
    for name, path in MODELS.items():
        print(f"[eval] {name} ...", flush=True)
        df = eval_model(path, None, dev)
        rows[name] = summarize(df.dropna(subset=["own_r"]))
        print(f"  {name}: own_rho={rows[name]['own_rho']:.3f}  angular={rows[name]['angular']:.2f}", flush=True)
    tab = pd.DataFrame(rows).T
    cols = ["own_rho", "GFAP", "Olig2", "NeuN", "angular", "MAE_own",
            "rho_Astro", "rho_Neuron", "rho_Oligo", "ang_Astro", "ang_Neuron", "ang_Oligo"]
    tab = tab[cols].round(3)
    print("\n===== BASELINE COMPARISON (2-fold, full test set) =====")
    print(tab.to_string())
    out = "outputs/baseline"; import os; os.makedirs(out, exist_ok=True)
    tab.to_csv(f"{out}/baseline_comparison.csv")
    with open(f"{out}/baseline_comparison.md", "w", encoding="utf-8") as fh:
        fh.write("# Baseline comparison (2-fold replicate-swap, full test set)\n\n")
        fh.write("own_rho, per-channel rho, angular error (deg, lower=better), MAE.\n\n")
        fh.write(tab.to_markdown())
    print(f"\nsaved -> {out}/baseline_comparison.{{csv,md}}")


if __name__ == "__main__":
    main()
