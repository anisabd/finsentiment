"""Reusable helpers: metric callbacks, ECE, and plotting."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from src.config import LABEL_NAMES


# ─────────────────────────────────────────────────────────────────────────────
# Metric callback for `Trainer`
# ─────────────────────────────────────────────────────────────────────────────
def compute_metrics(eval_pred) -> Dict[str, float]:
    """Macro-F1 + accuracy + per-class F1, ready for `Trainer(compute_metrics=...)`."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average=None, labels=range(len(LABEL_NAMES)), zero_division=0,
    )
    metrics = {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro", zero_division=0),
        "f1_weighted": f1_score(labels, preds, average="weighted", zero_division=0),
    }
    for i, name in enumerate(LABEL_NAMES):
        metrics[f"f1_{name}"] = float(f1[i])
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Calibration
# ─────────────────────────────────────────────────────────────────────────────
def expected_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error (Naeini et al. 2015) over confidence bins."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == labels).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for lo, hi in zip(bins[:-1], bins[1:]):
        in_bin = (confidences > lo) & (confidences <= hi)
        if not in_bin.any():
            continue
        ece += in_bin.mean() * abs(correct[in_bin].mean() - confidences[in_bin].mean())
    return float(ece)


# ─────────────────────────────────────────────────────────────────────────────
# Plot helpers
# ─────────────────────────────────────────────────────────────────────────────
def plot_confusion_matrices(
    matrices: Iterable[tuple],
    out_path: str | Path,
    figsize_per: tuple = (5, 4.5),
) -> Path:
    """Render a row of confusion matrices side-by-side and save to disk.

    `matrices` is an iterable of (title, np.ndarray) pairs.
    """
    matrices = list(matrices)
    n = len(matrices)
    fig, axes = plt.subplots(1, n, figsize=(figsize_per[0] * n, figsize_per[1]))
    if n == 1:
        axes = [axes]
    for ax, (title, cm) in zip(axes, matrices):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=LABEL_NAMES,
            yticklabels=LABEL_NAMES,
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def confusion_matrix_for(preds: np.ndarray, labels: np.ndarray) -> np.ndarray:
    return confusion_matrix(labels, preds, labels=range(len(LABEL_NAMES)))
