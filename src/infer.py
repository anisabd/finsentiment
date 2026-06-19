"""Run inference on one or more sentences with a trained checkpoint.

    # Inline text
    python -m src.infer \
        --model-dir checkpoints/run1 \
        --text "Apple beat earnings expectations on iPhone strength."

    # Multiple texts at once
    python -m src.infer --model-dir checkpoints/run1 \
        --text "Tesla missed delivery guidance." \
        --text "Microsoft raised its dividend by 10%."

    # From a file (one sentence per line)
    python -m src.infer --model-dir checkpoints/run1 --input-file headlines.txt

    # Force JSON output (for piping into other tools)
    python -m src.infer --model-dir my-ckpt --input-file h.txt --format json
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

from src.config import DEFAULT_OUTPUT_DIR, LABEL2ID, LABEL_NAMES, TRAIN_CONFIG

log = logging.getLogger("finsentiment.infer")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", default=str(DEFAULT_OUTPUT_DIR),
                   help="Path to a trained checkpoint or a Hub repo id.")
    p.add_argument("--text", action="append", default=[],
                   help="A sentence to classify. May be passed multiple times.")
    p.add_argument("--input-file", type=Path, default=None,
                   help="File with one sentence per line. Combined with --text.")
    p.add_argument("--max-length", type=int, default=TRAIN_CONFIG.max_length)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--format", choices=("table", "json"), default="table")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args()


def gather_texts(args: argparse.Namespace) -> List[str]:
    texts = list(args.text)
    if args.input_file is not None:
        with args.input_file.open() as f:
            texts.extend(line.strip() for line in f if line.strip())
    if not texts:
        log.error("No input — pass --text or --input-file.")
        sys.exit(2)
    return texts


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s  %(name)s  %(levelname)s  %(message)s",
        datefmt="%H:%M:%S",
    )

    texts = gather_texts(args)
    log.info("Classifying %d sentence(s) with %s", len(texts), args.model_dir)

    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    device = 0 if torch.cuda.is_available() else -1

    pipe = pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        device=device,
        top_k=None,
        truncation=True,
        max_length=args.max_length,
        batch_size=args.batch_size,
    )

    raw_outputs = pipe(texts)
    results = []
    for text, scores in zip(texts, raw_outputs):
        # `top_k=None` returns *all* class scores; normalise to canonical labels
        per_label = {}
        for s in scores:
            lab = s["label"]
            if lab.startswith("LABEL_"):
                lab = LABEL_NAMES[int(lab.split("_")[1])]
            per_label[lab] = float(s["score"])
        best = max(per_label, key=per_label.get)
        results.append({
            "text": text,
            "predicted": best,
            "confidence": per_label[best],
            "scores": per_label,
        })

    if args.format == "json":
        print(json.dumps(results, indent=2))
        return

    # Pretty table
    print(f"\n{'#':>3}  {'pred':<9}  {'conf':>5}   text")
    print("─" * 80)
    for i, r in enumerate(results, 1):
        snippet = r["text"][:60] + ("…" if len(r["text"]) > 60 else "")
        print(f"{i:>3}  {r['predicted']:<9}  {r['confidence']*100:4.1f}%   {snippet}")


if __name__ == "__main__":
    main()
