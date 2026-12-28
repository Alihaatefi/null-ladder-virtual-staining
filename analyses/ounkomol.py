"""The two rungs that apply to the released fibrillarin data of Ounkomol et al. (2018).

Their score is a whole-image Pearson correlation on volumes that are z-scored per image, with
no mask, so the shape prior has no counterpart. The shuffled pairing (one real target against
another) and the leave-one-out population template need only their target volumes; their
network is not run. Volumes of different size are cropped to the common extent.

Data: downloads.allencell.org/publication-data/label-free-prediction/ (fibrillarin, .czi).
The eight acquisitions used are listed in FILES. Needs `pip install czifile`.
Writes data/percell/ounkomol_fibrillarin.csv with the signed correlations.

Run from the repository root:  python -m analyses.ounkomol --dir <folder with the .czi files>
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

FILES = ["3500001432_100X_20171020_4-Scene-11-P46-F06.czi", "3500001494_100X_20171103_3-Scene-06-P46-F04.czi",
         "3500001538_100X_20171114_1-Scene-04-P4-E04.czi", "3500001539_100X_20171114_5-Scene-3-P18-E08.czi",
         "3500001541_100X_20171114_2-Scene-21-P40-F07.czi", "3500001543_10X_20171114_2-Scene-09-P39-F05.czi",
         "3500001549_100X_20171117_2r-Scene-06-P47-E05.czi", "3500001560_100X_20171120_1r-Scene-03-P8-E04.czi"]
TARGET = "EGFP"                                # the channel of the tagged structure


def load_target(path: Path) -> np.ndarray:
    import czifile

    with czifile.CziFile(str(path)) as f:
        names = list(dict.fromkeys(re.findall(r'<Channel[^>]*Name="([^"]*)"', f.metadata())))
        volume = f.asarray()[names.index(TARGET)].astype(np.float32)
    return (volume - volume.mean()) / volume.std()


def corr(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a.ravel().astype(np.float64), b.ravel().astype(np.float64))[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/percell"))
    args = ap.parse_args()
    volumes = [load_target(args.dir / f) for f in FILES]
    z, y, x = (min(v.shape[i] for v in volumes) for i in range(3))
    volumes = [v[:z, :y, :x] for v in volumes]
    n = len(volumes)
    rows = [("shuffled", i, j, corr(volumes[i], volumes[j])) for i in range(n) for j in range(n) if i != j]
    for i in range(n):
        template = np.mean([volumes[j] for j in range(n) if j != i], axis=0)
        rows.append(("template", i, -1, corr(template, volumes[i])))
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["rung", "image", "partner", "r"]).to_csv(
        args.out / "ounkomol_fibrillarin.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
