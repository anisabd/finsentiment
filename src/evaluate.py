"""Evaluate a fine-tuned checkpoint against the FinBERT baseline.

Loads a trained checkpoint, runs it (and optionally `ProsusAI/finbert` and an
untrained-head DeBERTa-v3) on the held-out test split, then writes:
  • a JSON summary with macro / weighted F1, per-class F1, accuracy, and ECE
  • a side-by-side confusion-matrix figure
  • a per-source breakdown table

    python -m src.evaluate \
        --model-dir checkpoints/run1 \
        --include-finbert \
        --include-random-head
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    pipeline,
)

from src.config import (
    DATA_CONFIG,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_RESULTS_DIR,
    ID2LABEL,
    LABEL2ID,
    LABEL_NAMES,
    TRAIN_CONFIG,
)
from src.data import build_combined_df, stratified_split
from src.utils import (
    confusion_matrix_for,
    expected_calibration_error,
    plot_confusion_matrices,
)

log = logging.getLogger("finsentiment.evaluate")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", default=str(DEFAULT_OUTPUT_DIR),
                   help="Path to a trained checkpoint or a Hub repo id.")
    p.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-length", type=int, default=TRAIN_CONFIG.max_length)
    p.add_argument("--seed", type=int, default=TRAIN_CONFIG.seed)
    p.add_argument("--val-size", type=float, default=TRAIN_CONFIG.val_size)
    p.add_argument("--test-size", type=float, default=TRAIN_CONFIG.test_size)
    p.add_argument("--include-finbert", action="store_true",
                   help="Also run ProsusAI/finbert as a zero-shot baseline.")
    p.add_argument("--include-random-head", action="store_true",
                   help="Also run untrained-head DeBERTa-v3 as a sanity check.")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Prediction helpers
# ─────────────────────────────────────────────────────────────────────────────
def _device() -> int:
    return 0 if torch.cuda.is_available() else -1


def _build_pipeline(model, tokenizer, batch_size: int, max_length: int):
    return pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        device=_device(),
        top_k=None,
        truncation=True,
        max_length=max_length,
        batch_size=batch_size,
    )


def _scores_to_arrays(
    pipe_outputs: List[List[Dict[str, float]]],
    label_to_canonical: Dict[str, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert pipeline output (list of [{label, score}, ...]) → (probs, preds)."""
    n = len(pipe_outputs)
    probs = np.zeros((n, len(LABEL_NAMES)), dtype=np.float64)
    for i, scores in enumerate(pipe_outputs):
        for s in scores:
            canonical = label_to_canonical.get(s["label"])
            if canonical is None:
                continue
            probs[i, canonical] = s["score"]
    preds = probs.argmax(axis=1)
    return probs, preds


def predict_with_finetuned(
    model_dir: str, texts: List[str], batch_size: int, max_length: int,
) -> Tuple[np.ndarray, np.ndarray]:
    log.info("Loading fine-tuned model from %s", model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    pipe = _build_pipeline(model, tokenizer, batch_size, max_length)
    outputs = pipe(texts)
    label_map = {f"LABEL_{i}": i for i in range(len(LABEL_NAMES))}
    label_map.update({name: i for name, i in LABEL2ID.items()})
    return _scores_to_arrays(outputs, label_map)


def predict_with_finbert(
    texts: List[str], batch_size: int, max_length: int,
) -> Tuple[np.ndarray, np.ndarray]:
    log.info("Loading ProsusAI/finbert (zero-shot baseline)")
    pipe = pipeline(
        "text-classification",
        model="ProsusAI/finbert",
        device=_device(),
        top_k=None,
        truncation=True,
        max_length=max_length,
        batch_size=batch_size,
    )
    outputs = pipe(texts)
    label_map = {name: i for name, i in LABEL2ID.items()}
    return _scores_to_arrays(outputs, label_map)


def predict_with_random_head(
    base_model: str, texts: List[str], batch_size: int, max_length: int,
) -> Tuple[np.ndarray, np.ndarray]:
    log.info("Loading %s with a randomly-initialised head", base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model,
        num_labels=len(LABEL_NAMES),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    pipe = _build_pipeline(model, tokenizer, batch_size, max_length)
    outputs = pipe(texts)
    label_map = {f"LABEL_{i}": i for i in range(len(LABEL_NAMES))}
    label_map.update({name: i for name, i in LABEL2ID.items()})
    return _scores_to_arrays(outputs, label_map)


# ─────────────────────────────────────────────────────────────────────────────
# Metric aggregation
# ─────────────────────────────────────────────────────────────────────────────
def summarise(
    preds: np.ndarray, probs: np.ndarray, labels: np.ndarray,
) -> Dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average=None, labels=range(len(LABEL_NAMES)), zero_division=0,
    )
    out = {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1_macro": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(labels, preds, average="weighted", zero_division=0)),
        "ece": expected_calibration_error(probs, labels),
    }
    for i, name in enumerate(LABEL_NAMES):
        out[f"f1_{name}"] = float(f1[i])
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s  %(name)s  %(levelname)s  %(message)s",
        datefmt="%H:%M:%S",
    )

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    # ── Rebuild the exact same test split via the same seed ─────────────────
    df = build_combined_df(DATA_CONFIG)
    _, _, test_df = stratified_split(df, args.val_size, args.test_size, args.seed)
    texts = test_df["text"].tolist()
    labels = test_df["label_id"].to_numpy()

    # ── Run each model we want to compare ───────────────────────────────────
    results: Dict[str, Dict[str, float]] = {}
    matrices: List[Tuple[str, np.ndarray]] = []

    log.info("Evaluating fine-tuned model")
    ft_probs, ft_preds = predict_with_finetuned(
        args.model_dir, texts, args.batch_size, args.max_length,
    )
    results["finetuned"] = summarise(ft_preds, ft_probs, labels)
    matrices.append((
        f"Fine-tuned\nmacro-F1: {results['finetuned']['f1_macro']:.3f}",
        confusion_matrix_for(ft_preds, labels),
    ))

    if args.include_finbert:
        fb_probs, fb_preds = predict_with_finbert(texts, args.batch_size, args.max_length)
        results["finbert_zero_shot"] = summarise(fb_preds, fb_probs, labels)
        matrices.append((
            f"FinBERT (zero-shot)\nmacro-F1: {results['finbert_zero_shot']['f1_macro']:.3f}",
            confusion_matrix_for(fb_preds, labels),
        ))

    if args.include_random_head:
        # Recover the base model name from the trained checkpoint if possible.
        try:
            base_name = AutoModelForSequenceClassification.from_pretrained(
                args.model_dir,
            ).config._name_or_path or TRAIN_CONFIG.base_model
        except Exception:
            base_name = TRAIN_CONFIG.base_model
        rh_probs, rh_preds = predict_with_random_head(
            TRAIN_CONFIG.base_model, texts, args.batch_size, args.max_length,
        )
        results["random_head"] = summarise(rh_preds, rh_probs, labels)
        matrices.append((
            f"Random head\nmacro-F1: {results['random_head']['f1_macro']:.3f}",
            confusion_matrix_for(rh_preds, labels),
        ))

    # ── Per-source breakdown (fine-tuned model only) ────────────────────────
    per_source = {}
    test_df = test_df.copy()
    test_df["pred"] = ft_preds
    for source, sub in test_df.groupby("source"):
        from sklearn.metrics import f1_score, accuracy_score
        per_source[source] = {
            "n": int(len(sub)),
            "accuracy": float(accuracy_score(sub["label_id"], sub["pred"])),
            "f1_macro": float(f1_score(sub["label_id"], sub["pred"],
                                       average="macro", zero_division=0)),
        }
    results["finetuned_per_source"] = per_source

    # ── Persist ─────────────────────────────────────────────────────────────
    (results_dir / "evaluation.json").write_text(json.dumps(results, indent=2))
    cm_path = plot_confusion_matrices(
        matrices, results_dir / "confusion_matrices.png",
    )
    pd.DataFrame(per_source).T.to_csv(results_dir / "per_source.csv")

    log.info("✓ Evaluation written to %s", results_dir / "evaluation.json")
    log.info("✓ Confusion matrices → %s", cm_path)
    log.info("\n=== Summary ===")
    for model, metrics in results.items():
        if model == "finetuned_per_source":
            continue
        log.info("%-22s  macro-F1=%.3f  acc=%.3f  ECE=%.3f",
                 model, metrics["f1_macro"], metrics["accuracy"], metrics["ece"])


if __name__ == "__main__":
    main()
