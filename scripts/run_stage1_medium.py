"""Medium Stage-1 training run: 36k cells, 20 epochs.

Run from project root:
    python scripts/run_stage1_medium.py

Trains the SSL virtual-staining encoder+decoder on a class-balanced
random sample of 12k cells per dish-label class (36k total) for 20 epochs.
Early stopping is disabled (PATIENCE=20) so the full learning curve is
captured.  ReduceLROnPlateau still fires after 10 stale epochs.

Outputs:
    checkpoints/stage1_best.pt     -- best val staining loss
    checkpoints/stage1_last.pt     -- final epoch
    outputs/stage1_log.csv         -- per-epoch train/val metrics
    outputs/stage1_curves.png      -- 3-panel curve plot
    outputs/stage1_panels_final.png
"""
import dataclasses
import sys
sys.path.insert(0, ".")

from src.config import Config
from src.train_stage1 import train_stage1

if __name__ == "__main__":
    cfg = dataclasses.replace(
        Config.default(),
        EPOCHS_STAGE1   = 20,
        PATIENCE_STAGE1 = 20,   # disable early stopping for full observation window
        NUM_WORKERS     = 4,
    )

    train_stage1(cfg, max_cells=36_000)
