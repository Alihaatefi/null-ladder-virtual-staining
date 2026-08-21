"""Independent-inducer generalization (INFERENCE ONLY).

The frozen Stage-1 stainer was trained only on the lineage-directed cultures
(a/n/o media, samples 1 and 2). The dataset also ships cells differentiated by
independent inducers -- CNTF, NGF, NT-3, NT-4, MT, LN -- in folders that are NOT
in inventory_full.csv and were never seen in training. Those conditions carry
Ch1 (brightfield), Ch2 (GFAP) and Ch11 (NeuN) but NOT Ch3 (Olig2).

We run the frozen model on these cells and measure per-channel within-mask Pearson
for GFAP and NeuN -- an assumption-free generalization test (no intended-lineage
label needed). Compared to the in-distribution per-channel fidelity
(GFAP 0.885, NeuN 0.856; paper Table III).

Never trains, never writes to checkpoints/. Loads stage1_f{0,1}_best.pt read-only.
Output -> outputs/inducer/inducer_eval.csv , outputs/inducer/inducer_percell.pkl.gz

Run from repo root:  python scripts/inducer/eval_inducer.py
"""
from __future__ import annotations
import os, re, sys, glob, dataclasses
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.config import Config
from src.dataset import StemCellDataset
from src.transforms import ValTransform
from src.model import StemCellNet

DATA = "data"
MAIN_CLASSES = {"a", "n", "o"}          # lineage-directed media (in training)
CH_SUFFIX = {"bf_path": "Ch1", "gfap_path": "Ch2", "neun_path": "Ch11"}   # Olig2 (Ch3) absent
OUTDIR = "outputs/inducer"

# in-distribution per-channel reference (paper Table III / metrics.json r10)
REF = {"gfap": 0.885, "neun": 0.856}


def _pearson(a, b):
    a = a.astype(np.float64); b = b.astype(np.float64)
    if a.size < 2:
        return float("nan")
    ac = a - a.mean(); bc = b - b.mean()
    d = np.sqrt((ac * ac).sum() * (bc * bc).sum())
    return float((ac * bc).sum() / d) if d > 1e-12 else float("nan")


def _parse_time_sample(folder: str):
    """'cntf_1d' -> ('1d', 0);  'nt3_1d1' -> ('1d', 1)."""
    m = re.search(r"(\d+[hd])(\d*)$", folder)
    if not m:
        return "na", 0
    return m.group(1), (int(m.group(2)) if m.group(2) else 0)


def build_inducer_inventory() -> pd.DataFrame:
    rows = []
    for path in sorted(glob.glob(os.path.join(DATA, "*"))):
        if not os.path.isdir(path):
            continue
        folder = os.path.basename(path)
        inducer = folder.split("_")[0]
        if inducer in MAIN_CLASSES:
            continue                        # skip lineage-directed (training) folders
        time_label, sample = _parse_time_sample(folder)
        # group files by cell id
        cells: dict[str, dict] = {}
        for f in glob.glob(os.path.join(path, "*.ome.bmp")):
            base = os.path.basename(f)
            stem, ch = base.split("_Ch")
            ch = "Ch" + ch.split(".")[0]
            cell_id = stem[len(folder) + 1:]         # strip 'folder_'
            cells.setdefault(cell_id, {})[ch] = f
        for cell_id, chmap in cells.items():
            if not all(chmap.get(s) for s in CH_SUFFIX.values()):
                continue                     # require BF + GFAP + NeuN
            rows.append({
                "inducer": inducer, "condition": folder,
                "time_label": time_label, "sample": sample, "cell_id": cell_id,
                "class": "n", "class_name": "Inducer", "class_idx": 1,   # placeholders (unused for per-channel)
                "bf_path": chmap["Ch1"], "gfap_path": chmap["Ch2"],
                "neun_path": chmap["Ch11"], "olig2_path": np.nan,        # Olig2 absent -> zero-filled
            })
    df = pd.DataFrame(rows)
    return df


def run_model(fold: int, df: pd.DataFrame, dev) -> pd.DataFrame:
    cfg = Config.default()
    ckpt_path = f"{cfg.checkpoints_dir}/stage1_f{fold}_best.pt"
    assert os.path.exists(ckpt_path), f"missing {ckpt_path}"
    model = StemCellNet(cfg).to(dev)
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"]); model.eval()

    ds = StemCellDataset(df.reset_index(drop=True), cfg=cfg,
                         transform=ValTransform(cfg), mask_cache=None)   # masks on the fly
    loader = DataLoader(ds, batch_size=128, shuffle=False,
                        num_workers=cfg.NUM_WORKERS, pin_memory=(dev.type == "cuda"))
    out = []
    idx = 0
    with torch.no_grad():
        for b in loader:
            bf = b["image"][:, 0:1].to(dev)
            tg = b["image"][:, 1:4].numpy()                 # [B,3,H,W] = GFAP,Olig2,NeuN
            mk = b["mask"].numpy().astype(bool)
            p3 = model(bf)["staining"].cpu().numpy()
            for i in range(bf.shape[0]):
                m = mk[i]; area = int(m.sum())
                if area >= 2:
                    pg = _pearson(p3[i, 0][m], tg[i, 0][m])
                    pn = _pearson(p3[i, 2][m], tg[i, 2][m])
                    mae_g = float(np.abs(p3[i, 0][m] - tg[i, 0][m]).mean())
                    mae_n = float(np.abs(p3[i, 2][m] - tg[i, 2][m]).mean())
                else:
                    pg = pn = mae_g = mae_n = float("nan")
                r = df.iloc[idx + i]
                out.append({"fold": fold, "inducer": r["inducer"], "condition": r["condition"],
                            "time_label": r["time_label"], "cell_id": r["cell_id"],
                            "mask_area": area, "pearson_gfap": pg, "pearson_neun": pn,
                            "mae_gfap": mae_g, "mae_neun": mae_n})
            idx += bf.shape[0]
    return pd.DataFrame(out)


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev, flush=True)
    inv = build_inducer_inventory()
    if len(inv) == 0:
        raise SystemExit("no inducer cells found under data/")
    print(f"inducer cells found: {len(inv):,}", flush=True)
    print(inv.groupby("inducer")["cell_id"].count().to_string(), flush=True)

    per = pd.concat([run_model(f, inv, dev) for f in (0, 1)], ignore_index=True)
    os.makedirs(OUTDIR, exist_ok=True)
    per.to_pickle(f"{OUTDIR}/inducer_percell.pkl.gz")

    def agg(g):
        return pd.Series({
            "n": len(g),
            "gfap_rho": float(np.nanmean(g["pearson_gfap"])),
            "neun_rho": float(np.nanmean(g["pearson_neun"])),
            "gfap_mae": float(np.nanmean(g["mae_gfap"])),
            "neun_mae": float(np.nanmean(g["mae_neun"])),
        })

    # pooled over both fold models
    num = ["pearson_gfap", "pearson_neun", "mae_gfap", "mae_neun"]
    pooled = agg(per)
    by_fold = per.groupby("fold")[num].apply(agg)
    by_ind = per.groupby("inducer")[num].apply(agg)

    print("\n===== INDEPENDENT-INDUCER GENERALIZATION (frozen model, inference only) =====")
    print(f"cells (per-fold pass): {len(per)//2:,} x 2 folds")
    print(f"\nPOOLED per-channel within-cell Pearson:")
    print(f"  GFAP  rho = {pooled['gfap_rho']:.3f}   (in-distribution ref {REF['gfap']:.3f})")
    print(f"  NeuN  rho = {pooled['neun_rho']:.3f}   (in-distribution ref {REF['neun']:.3f})")
    print(f"\nby fold model:\n{by_fold.round(3).to_string()}")
    print(f"\nby inducer:\n{by_ind.round(3).to_string()}")

    rows = [{"group": "pooled", **pooled.to_dict()}]
    for f, s in by_fold.iterrows():
        rows.append({"group": f"fold{f}", **s.to_dict()})
    for ind, s in by_ind.iterrows():
        rows.append({"group": f"inducer:{ind}", **s.to_dict()})
    outcsv = f"{OUTDIR}/inducer_eval.csv"
    pd.DataFrame(rows).to_csv(outcsv, index=False)
    print(f"\nsaved -> {outcsv}\nsaved -> {OUTDIR}/inducer_percell.pkl.gz")

    dg = pooled["gfap_rho"] - REF["gfap"]; dn = pooled["neun_rho"] - REF["neun"]
    print(f"\nDelta vs in-distribution:  GFAP {dg:+.3f}   NeuN {dn:+.3f}")
    print("verdict:", "GENERALIZES (small drop)" if (dg > -0.08 and dn > -0.08)
          else "MEANINGFUL DROP -- inspect")


if __name__ == "__main__":
    main()
