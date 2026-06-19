"""Central configuration — every knob the project exposes lives here.

The CLI scripts (`train.py`, `evaluate.py`, `infer.py`) accept overrides for
the most-used fields, but defaulting from this module keeps notebook and
script runs in lockstep.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List

# ─── Canonical label schema ─────────────────────────────────────────────────
# This ordering is shared across both datasets and the trained model head.
LABEL2ID: Dict[str, int] = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL: Dict[int, str] = {v: k for k, v in LABEL2ID.items()}
LABEL_NAMES: List[str] = list(LABEL2ID.keys())
NUM_LABELS: int = len(LABEL_NAMES)

# ─── Paths ──────────────────────────────────────────────────────────────────
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR: Path = PROJECT_ROOT / "checkpoints"
DEFAULT_RESULTS_DIR: Path = PROJECT_ROOT / "results"


@dataclass
class TrainConfig:
    """All training-time hyperparameters in one place."""

    # ── Model ───────────────────────────────────────────────────────────────
    base_model: str = "microsoft/deberta-v3-base"   # 184M; T4-friendly
    max_length: int = 128

    # ── Optimisation ────────────────────────────────────────────────────────
    learning_rate: float = 1e-5
    batch_size: int = 16            # drop to 8 if OOM on T4
    eval_batch_size: int = 64
    num_epochs: int = 8
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    label_smoothing: float = 0.05
    grad_accum_steps: int = 1
    lr_scheduler_type: str = "cosine"
    early_stopping_patience: int = 3
    use_class_weights: bool = True
    fp16: bool = True               # set False on CPU / non-NVIDIA GPUs

    # ── Reproducibility ─────────────────────────────────────────────────────
    seed: int = 42

    # ── I/O ─────────────────────────────────────────────────────────────────
    output_dir: str = str(DEFAULT_OUTPUT_DIR)
    results_dir: str = str(DEFAULT_RESULTS_DIR)

    # ── Hub push (optional) ─────────────────────────────────────────────────
    push_to_hub: bool = False
    hub_model_id: str = "YOUR_USERNAME/finsentiment-deberta-v3-base"

    # ── Eval splits ─────────────────────────────────────────────────────────
    val_size: float = 0.10
    test_size: float = 0.10

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class DataConfig:
    """Dataset sources and split ratios."""

    phrasebank_repo: str = "nickmuchi/financial-classification"
    twitter_repo: str = "zeroshot/twitter-financial-news-sentiment"

    # Twitter native encoding is {0: Bearish, 1: Bullish, 2: Neutral}; we
    # remap it onto our canonical {0: negative, 1: neutral, 2: positive}.
    twitter_remap: Dict[int, int] = field(default_factory=lambda: {0: 0, 1: 2, 2: 1})

    drop_duplicates: bool = True

    # Optionally cap per-source rows for fast smoke runs.
    max_rows_phrasebank: int | None = None
    max_rows_twitter: int | None = None


# Default singletons — import these for "use defaults" style usage.
TRAIN_CONFIG = TrainConfig()
DATA_CONFIG = DataConfig()
