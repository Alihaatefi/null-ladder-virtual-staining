"""Prepare the images of Zhu et al. (2021) for the image-level analyses.

Download the image folders from figshare (doi:10.6084/m9.figshare.13070666) and unpack
them under `data/`, one folder per culture condition and replicate:

    data/a_1d1/a_1d1_10_Ch1.ome.bmp       <condition>_<cell>_<channel>.ome.bmp

a, n, o are the astrocyte, neuron and oligodendrocyte cultures (120,924 cells, used for
training and testing); cntf, ln, mt, ngf, nt3 and nt4 are the independent experiments
(86,632 cells, never used in training). Ch1 is brightfield, Ch2 GFAP, Ch3 Olig2 and
Ch11 NeuN. Ch3 is used for the independent experiments only on NT-3 and LN.

The script writes
    cache/cell_inventory.pkl.gz            the cell table that src/ reads
    cache/planes/{main,independent}/       padded 8-bit planes, masks and per-cell metadata

Run from the repository root:  python -m analyses.prepare [--data data] [--workers 8]
"""
from __future__ import annotations

import argparse
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.shared import ROOT, STORE
from src.model import Config, cell_mask, center_pad, load_gray

CHANNEL = {"Ch1": "bf_path", "Ch2": "gfap_path", "Ch3": "olig2_path", "Ch11": "neun_path"}
PLANES = ["bf_path", "gfap_path", "olig2_path", "neun_path"]
CLASS_NAME = {"a": "Astrocyte", "n": "Neuron", "o": "Oligodendrocyte"}
CLASS_IDX = {"a": 0, "n": 1, "o": 2}
WITH_OLIG2 = ("nt3", "ln")                     # the independent experiments whose Ch3 is scored
BF_STATS = ["bf_mean", "bf_std", "bf_p5", "bf_p25", "bf_p50", "bf_p75", "bf_p95"]


def read_folder(folder: Path) -> list[dict]:
    """The cells of one condition folder, with the paths of their channels."""
    m = re.fullmatch(r"([a-z]+\d*)_(\d+)([hd])(\d*)", folder.name)
    if m is None:
        return []
    group, value, unit, sample = m.groups()
    cells: dict[str, dict] = {}
    for f in sorted(os.listdir(folder)):
        hit = re.fullmatch(re.escape(folder.name) + r"_(.+)_(Ch\d+)\.ome\.bmp", f)
        if hit and hit.group(2) in CHANNEL:
            cells.setdefault(hit.group(1), {})[CHANNEL[hit.group(2)]] = f"{folder.as_posix()}/{f}"
    base = {"group": group, "time_value": int(value), "time_unit": unit, "time_label": value + unit,
            "sample": int(sample) if sample else 0, "condition": folder.name}
    return [{**base, "cell_id": c, **paths} for c, paths in cells.items()]


def inventory(data: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(main, independent) cell tables. Row order is part of the protocol: the partner of a
    cell in the shuffled pairing is drawn with a fixed seed over the rows of its stratum."""
    folders = sorted((p for p in data.iterdir() if p.is_dir()), key=lambda p: p.name)
    rows = pd.DataFrame([r for f in folders for r in read_folder(f)])
    if rows.empty:
        raise SystemExit(f"no image folders under {data}; see the docstring of analyses/prepare.py")
    main = rows[rows["group"].isin(list(CLASS_NAME))].dropna(subset=PLANES).copy()
    main["class"] = main["group"]
    main["class_name"] = main["class"].map(CLASS_NAME)
    main["class_idx"] = main["class"].map(CLASS_IDX)
    main = main.sort_values(["class", "time_value", "time_unit", "sample", "cell_id"], kind="stable")
    cols = ["class", "class_name", "time_value", "time_unit", "time_label", "sample", "cell_id",
            "bf_path", "gfap_path", "neun_path", "olig2_path", "class_idx"]
    other = rows[~rows["group"].isin(list(CLASS_NAME))].dropna(subset=["bf_path", "gfap_path", "neun_path"]).copy()
    other = other.rename(columns={"group": "inducer"})
    other.loc[~other["inducer"].isin(WITH_OLIG2), "olig2_path"] = np.nan
    return main[cols].reset_index(drop=True), other.reset_index(drop=True)


def prepare_cell(paths: tuple) -> tuple[np.ndarray, np.ndarray, list]:
    """Padded planes, padded mask and the native-resolution measurements of one cell."""
    cfg = Config.default()
    bf = load_gray(paths[0])
    planes = np.stack([bf] + [np.zeros_like(bf) if not isinstance(p, str) else load_gray(p) for p in paths[1:]])
    mask, ok = cell_mask(bf, cfg)
    pix = bf[mask].astype(np.float32)
    stats = [float(pix.mean()), float(pix.std()), *np.percentile(pix, [5, 25, 50, 75, 95]).astype(float)] \
        if pix.size >= 2 else [np.nan] * 7
    return (center_pad(planes, cfg.PAD_SIZE, "reflect"),
            center_pad(mask, cfg.PAD_SIZE, "constant", constant_value=False),
            [bool(ok), int(mask.sum()), *stats])


def store(df: pd.DataFrame, name: str, id_cols: list[str], workers: int) -> None:
    n, p = len(df), Config.default().PAD_SIZE
    out = STORE / name
    out.mkdir(parents=True, exist_ok=True)
    planes = np.lib.format.open_memmap(out / "planes.npy", mode="w+", dtype=np.uint8, shape=(n, 4, p, p))
    masks = np.lib.format.open_memmap(out / "mask.npy", mode="w+", dtype=bool, shape=(n, p, p))
    measured = []
    with ProcessPoolExecutor(workers) as pool:
        paths = df[PLANES].itertuples(index=False, name=None)
        for i, (x, m, s) in enumerate(pool.map(prepare_cell, paths, chunksize=256)):
            planes[i], masks[i] = x, m
            measured.append(s)
            if (i + 1) % 20000 == 0:
                print(f"  {name}: {i + 1:,} / {n:,}", flush=True)
    planes.flush()
    masks.flush()
    meta = df[id_cols].copy()
    meta[["mask_ok", "mask_area_native", *BF_STATS]] = pd.DataFrame(measured)
    meta["mask_area"] = np.asarray(masks).reshape(n, -1).sum(axis=1)
    meta.to_csv(out / "meta.csv.gz", index=False)
    print(f"{name}: {n:,} cells -> {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = ap.parse_args()
    cells, other = inventory(args.data)
    print(f"{len(cells):,} training/test cells, {len(other):,} independent-experiment cells", flush=True)
    (ROOT / "cache").mkdir(exist_ok=True)
    cells.to_pickle(ROOT / "cache" / "cell_inventory.pkl.gz")
    cells["cell_key"] = (cells["class"] + "_" + cells["time_label"] + "_"
                         + cells["sample"].astype(str) + "_" + cells["cell_id"])
    store(cells, "main", ["cell_key", "class", "time_label", "sample", "cell_id"], args.workers)
    store(other, "independent", ["inducer", "condition", "time_label", "cell_id"], args.workers)


if __name__ == "__main__":
    main()
