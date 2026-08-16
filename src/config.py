from __future__ import annotations
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# Fields whose values are Path objects (written as str in YAML)
_PATH_FIELDS: frozenset[str] = frozenset(
    {"data_root", "eda_dir", "cache_dir", "outputs_dir", "checkpoints_dir"}
)
# Fields whose values are tuples (YAML round-trips them as lists)
_TUPLE_FIELDS: frozenset[str] = frozenset(
    {"CHANNEL_ORDER", "CLASS_NAMES", "MARKER_COLORS"}
)


@dataclass
class Config:
    """Single source of truth for all paths, constants, and hyperparameters.

    Usage:
        cfg = Config.default()                          # standard defaults
        cfg = dataclasses.replace(cfg, LR_STAGE1=5e-4) # per-experiment override
        cfg.save_yaml("outputs/run_01/config.yaml")     # log every run
        cfg = Config.from_yaml("outputs/run_01/config.yaml")  # reload
    """

    # --- Paths ---
    data_root: Path = Path("data")
    eda_dir: Path = Path("eda_outputs")
    cache_dir: Path = Path("cache")
    outputs_dir: Path = Path("outputs")
    checkpoints_dir: Path = Path("checkpoints")

    # --- Channel IDs (as they appear in filenames) ---
    CH_BF: int = 1        # brightfield → model INPUT
    CH_GFAP: int = 2      # GFAP / AF488  → astrocyte marker target
    CH_OLIG2: int = 3     # Olig2 / PE    → oligodendrocyte marker target
    CH_NEUN: int = 11     # NeuN / APC    → neuron marker target
    # Plane order in the assembled [4, H, W] tensor: BF, GFAP, Olig2, NeuN
    CHANNEL_ORDER: tuple[int, ...] = (1, 2, 3, 11)
    N_MARKER_CH: int = 3  # number of fluorescence targets (Decoder out_ch)

    # --- Class encoding ---
    # Index 0-2 map to dish/treatment class; every cell is assigned one of these.
    CLASS_TO_IDX: dict[str, int] = field(
        default_factory=lambda: {"a": 0, "n": 1, "o": 2}
    )
    N_DISH_CLASSES: int = 3     # dish-label classes (selects the own-channel target)
    CLASS_NAMES: tuple[str, ...] = (
        "Astrocyte", "Neuron", "Oligodendrocyte"
    )
    # Display colours for marker composites — used only in visualize.py, never in training
    MARKER_COLORS: tuple[str, ...] = ("green", "yellow", "red")  # GFAP, Olig2, NeuN

    # --- Image ---
    PAD_SIZE: int = 64  # center-pad target for both H and W

    # --- Marker channel normalisation percentiles (used in transforms.py) ---
    NORM_LO_PCT: float = 1.0
    NORM_HI_PCT: float = 99.0

    # --- DataLoader ---
    BATCH_SIZE: int = 64
    NUM_WORKERS: int = 4

    # --- Reproducibility ---
    SEED: int = 42

    # --- Cell mask quality thresholds ---
    MASK_COV_LO:    float = 0.03  # minimum acceptable foreground coverage
    MASK_COV_HI:    float = 0.95  # maximum acceptable foreground coverage
    MASK_MIN_AREA:  int   = 20    # minimum absolute foreground area in pixels
    MASK_BORDER_PX: int   = 3     # border frame width for background estimation

    # --- Label-derivation geometry (applied on 64×64 padded images) ---
    ELLIPSE_INNER_R:          int   = 24    # measurement ellipse semi-radius (~44% of 64x64)
    ELLIPSE_OUTER_R:          int   = 28    # background-exclusion zone semi-radius (~60%)

    # --- U-Net architecture ---
    BASE_CH: int = 32  # base channel width; encoder doubles at each stage

    # --- Training (self-supervised virtual staining, all cells) ---
    LR_STAGE1: float = 1e-3
    EPOCHS_STAGE1: int = 50
    PATIENCE_STAGE1: int = 10  # early-stopping patience in epochs

    # --- Replicate-swap cross-validation ---
    FOLD: int = 0              # 0 = train sample1/test sample2; 1 = train sample2/test sample1
    STAGE1_CKPT_NAME: str = "stage1_best"  # checkpoint stem
    VAL_INNER_FRAC: float = 0.15  # fraction of S_train held out as val_inner for early stopping
    INNER_SPLIT_SEED: int = 42    # seed for stratified val_inner split (class × time_label)

    # --- StainingLoss component weights ---
    STAINING_L1_W:      float = 0.5   # was 1.0 — de-emphasise raw pixel error
    STAINING_SSIM_W:    float = 0.5   # was 1.0
    STAINING_PEARSON_W: float = 2.0   # was 1.0 — reward spatial localisation
    STAINING_BG_WEIGHT: float = 0.1   # soft-mask background pixel weight

    # -----------------------------------------------------------------------
    # Derived paths — always computed from stored fields; not serialised
    # -----------------------------------------------------------------------

    @property
    def inventory_csv(self) -> Path:
        """Long-format EDA inventory: 483 696 rows, 4 rows per cell."""
        return self.eda_dir / "inventory_full.csv"

    @property
    def cell_cache(self) -> Path:
        """Wide-format cell table (1 row/cell) cached as pkl.gz."""
        return self.cache_dir / "cell_inventory.pkl.gz"

    @property
    def labels_cache(self) -> Path:
        """Derived per-cell label columns cached as pkl.gz."""
        return self.cache_dir / "labels.pkl.gz"

    @property
    def mask_cache(self) -> Path:
        """Per-cell Otsu masks keyed by cell_key string; cached as pkl.gz."""
        return self.cache_dir / "masks.pkl.gz"

    # -----------------------------------------------------------------------
    # Construction helpers
    # -----------------------------------------------------------------------

    @classmethod
    def default(cls) -> Config:
        """Return a Config instance with all default values."""
        return cls()

    # -----------------------------------------------------------------------
    # YAML round-trip (experiment reproducibility)
    # -----------------------------------------------------------------------

    def save_yaml(self, path: str | Path) -> None:
        """Write all stored fields to a YAML file.

        Path fields are serialised as strings.
        Tuple fields are serialised as YAML sequences.
        Derived properties (inventory_csv, cell_cache, labels_cache) are
        intentionally omitted — they are always recomputed from stored fields.
        """
        import yaml  # lazy import; pyyaml is optional for pure config use

        data: dict[str, Any] = {}
        for f in dataclasses.fields(self):
            val = getattr(self, f.name)
            if isinstance(val, Path):
                data[f.name] = str(val)
            elif isinstance(val, tuple):
                data[f.name] = list(val)
            else:
                data[f.name] = val

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(data, fh, sort_keys=True)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        """Construct a Config from a YAML file written by save_yaml().

        String path values are converted back to Path objects.
        List values that correspond to tuple fields are converted back to tuples.
        """
        import yaml

        with open(path, encoding="utf-8") as fh:
            data: dict[str, Any] = yaml.safe_load(fh)

        for name in _PATH_FIELDS:
            if name in data:
                data[name] = Path(data[name])
        for name in _TUPLE_FIELDS:
            if name in data:
                data[name] = tuple(data[name])

        return cls(**data)
