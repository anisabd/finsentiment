"""Train DeBERTa-v3 on combined Financial PhraseBank + Twitter financial news.

Run from the repo root:

    python -m src.train \
        --output-dir checkpoints/run1 \
        --epochs 8 \
        --batch-size 16

Use `--push-to-hub` together with `--hub-model-id` to push the final model
to the HuggingFace Hub.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
from pathlib import Path

import numpy as np
import torch
from transformers import (
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    TrainingArguments,
)

from src.config import DATA_CONFIG, TRAIN_CONFIG, NUM_LABELS, TrainConfig
from src.data import build_combined_df, stratified_split, to_hf_dataset
from src.model import (
    WeightedTrainer,
    build_model,
    build_tokenizer,
    compute_class_weights,
)
from src.utils import compute_metrics

log = logging.getLogger("finsentiment.train")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    d = TRAIN_CONFIG
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-model", default=d.base_model)
    p.add_argument("--output-dir", default=d.output_dir)
    p.add_argument("--results-dir", default=d.results_dir)
    p.add_argument("--max-length", type=int, default=d.max_length)
    p.add_argument("--learning-rate", type=float, default=d.learning_rate)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--eval-batch-size", type=int, default=d.eval_batch_size)
    p.add_argument("--epochs", type=int, default=d.num_epochs)
    p.add_argument("--weight-decay", type=float, default=d.weight_decay)
    p.add_argument("--warmup-ratio", type=float, default=d.warmup_ratio)
    p.add_argument("--label-smoothing", type=float, default=d.label_smoothing)
    p.add_argument("--grad-accum-steps", type=int, default=d.grad_accum_steps)
    p.add_argument("--lr-scheduler", default=d.lr_scheduler_type)
    p.add_argument("--early-stopping-patience", type=int, default=d.early_stopping_patience)
    p.add_argument("--no-class-weights", action="store_true",
                   help="Disable class-weighted CE loss.")
    p.add_argument("--no-fp16", action="store_true",
                   help="Disable mixed-precision training (use on CPU/non-CUDA).")
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--val-size", type=float, default=d.val_size)
    p.add_argument("--test-size", type=float, default=d.test_size)
    p.add_argument("--push-to-hub", action="store_true")
    p.add_argument("--hub-model-id", default=d.hub_model_id)
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args()


def args_to_config(args: argparse.Namespace) -> TrainConfig:
    return TrainConfig(
        base_model=args.base_model,
        max_length=args.max_length,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        num_epochs=args.epochs,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        label_smoothing=args.label_smoothing,
        grad_accum_steps=args.grad_accum_steps,
        lr_scheduler_type=args.lr_scheduler,
        early_stopping_patience=args.early_stopping_patience,
        use_class_weights=not args.no_class_weights,
        fp16=not args.no_fp16 and torch.cuda.is_available(),
        seed=args.seed,
        output_dir=args.output_dir,
        results_dir=args.results_dir,
        push_to_hub=args.push_to_hub,
        hub_model_id=args.hub_model_id,
        val_size=args.val_size,
        test_size=args.test_size,
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
    cfg = args_to_config(args)
    set_seed(cfg.seed)

    output_dir = Path(cfg.output_dir)
    results_dir = Path(cfg.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    log.info("Device: %s", "cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        log.info("GPU: %s (%.1f GB)",
                 torch.cuda.get_device_name(0),
                 torch.cuda.get_device_properties(0).total_memory / 1e9)

    # ── Data ────────────────────────────────────────────────────────────────
    df = build_combined_df(DATA_CONFIG)
    train_df, val_df, test_df = stratified_split(
        df, cfg.val_size, cfg.test_size, cfg.seed,
    )
    ds = to_hf_dataset(train_df, val_df, test_df)

    # ── Tokenisation ────────────────────────────────────────────────────────
    tokenizer = build_tokenizer(cfg.base_model)

    def tok_fn(batch):
        return tokenizer(
            batch["text"], truncation=True, max_length=cfg.max_length,
        )

    ds_tok = ds.map(tok_fn, batched=True, remove_columns=["text", "source"])
    ds_tok = ds_tok.rename_column("label_id", "labels")
    # NOTE: we intentionally do NOT call `set_format("torch", ...)`. Recent
    # versions of `datasets` (3.x) import `torchvision.io.VideoReader` inside
    # the torch formatter, which was removed in newer `torchvision` — so
    # calling set_format("torch") crashes at the first batch. The Trainer +
    # DataCollatorWithPadding handle tensorization correctly without it.

    # ── Model + class weights ───────────────────────────────────────────────
    model = build_model(cfg.base_model)
    class_weights = (
        compute_class_weights(train_df["label_id"].to_numpy())
        if cfg.use_class_weights else None
    )
    if class_weights is not None:
        log.info("Class weights: %s", class_weights.tolist())

    # ── TrainingArguments ───────────────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        save_total_limit=2,
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.eval_batch_size,
        num_train_epochs=cfg.num_epochs,
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
        gradient_accumulation_steps=cfg.grad_accum_steps,
        lr_scheduler_type=cfg.lr_scheduler_type,
        fp16=cfg.fp16,
        seed=cfg.seed,
        report_to="none",
        push_to_hub=cfg.push_to_hub,
        hub_model_id=cfg.hub_model_id if cfg.push_to_hub else None,
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=ds_tok["train"],
        eval_dataset=ds_tok["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
        class_weights=class_weights,
        label_smoothing=cfg.label_smoothing,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg.early_stopping_patience)],
    )

    # ── Train ───────────────────────────────────────────────────────────────
    log.info("Starting training")
    trainer.train()

    # ── Final test-set eval ─────────────────────────────────────────────────
    log.info("Evaluating on test split")
    test_metrics = trainer.evaluate(ds_tok["test"], metric_key_prefix="test")
    log.info("Test metrics: %s", json.dumps(test_metrics, indent=2))

    # ── Save model + tokenizer + metrics ────────────────────────────────────
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    (results_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2))
    (results_dir / "train_config.json").write_text(json.dumps(cfg.as_dict(), indent=2))
    log.info("Saved model → %s", output_dir)
    log.info("Saved metrics → %s", results_dir / "test_metrics.json")

    if cfg.push_to_hub:
        log.info("Pushing to Hub: %s", cfg.hub_model_id)
        trainer.push_to_hub(commit_message="End of training")


if __name__ == "__main__":
    main()
