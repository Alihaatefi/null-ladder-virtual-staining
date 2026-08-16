#!/usr/bin/env python
"""Smoke test for src/train_stage1.py — P4 channel-specificity eval.

Run from the project root:
    python tests/smoke_train_stage1.py

Loads the existing Stage-1 checkpoint (from a previous training smoke run)
and evaluates the fixed P4 channel-specificity metric without retraining.

Checks:
  - Checkpoint exists (fail fast with a clear message if not)
  - GT dominant marker tracks dish-label class (plurality sanity check):
      astrocyte  -> GFAP    (marker 0)
      neuron     -> NeuN    (marker 2)
      oligodend  -> Olig2   (marker 1)
  - spec_agree in [0, 1]
  - 3x3 marker confusion matrix is printed
"""
import sys
import dataclasses

sys.path.insert(0, ".")

from src.config import Config
from src.train_stage1 import eval_spec_on_checkpoint

cfg = dataclasses.replace(
    Config.default(),
    NUM_WORKERS = 0,
)

print("=" * 60)
print("smoke_train_stage1: P4 spec eval on existing checkpoint")
print("=" * 60)

best_ckpt = cfg.checkpoints_dir / "stage1_best.pt"
assert best_ckpt.exists(), (
    f"\nCheckpoint not found: {best_ckpt}\n"
    "Create it first by running train_stage1 for at least 1 epoch:\n"
    "  from src.config import Config\n"
    "  from src.train_stage1 import train_stage1\n"
    "  import dataclasses\n"
    "  cfg = dataclasses.replace(Config.default(), EPOCHS_STAGE1=2, NUM_WORKERS=0)\n"
    "  train_stage1(cfg, max_cells=5_000)\n"
)

# eval_spec_on_checkpoint raises AssertionError if the GT plurality sanity check
# fails for any class — the test stops there with a diagnostic message.
result = eval_spec_on_checkpoint(cfg, best_ckpt, max_cells=5_000)

assert 0.0 <= result["spec_agree"] <= 1.0, (
    f"spec_agree={result['spec_agree']:.4f} out of [0, 1]"
)

print()
print("smoke_train_stage1: PASSED")
