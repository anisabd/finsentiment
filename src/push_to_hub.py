"""Push a trained checkpoint + auto-generated model card to the HuggingFace Hub.

Usage (typical):

    # 1. Log in once (interactive, stores token in ~/.cache/huggingface/token)
    huggingface-cli login

    # 2. Push the checkpoint
    python -m src.push_to_hub \
        --model-dir checkpoints/run1 \
        --repo-id   YOUR_USERNAME/finsentiment-deberta-v3-base

Non-interactive use (CI, scripts):

    python -m src.push_to_hub \
        --model-dir checkpoints/run1 \
        --repo-id   YOUR_USERNAME/finsentiment-deberta-v3-base \
        --token     "$HF_TOKEN" \
        --private

The script will:
  1. Validate the checkpoint directory (model + tokenizer files).
  2. Build a model card from `results/evaluation.json` if it exists, otherwise
     from `results/test_metrics.json`, otherwise a minimal card.
  3. Create or update the target repo.
  4. Push the model, tokenizer, and `README.md` (the model card).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Optional

from huggingface_hub import HfApi, create_repo, login
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import (
    DATA_CONFIG,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_RESULTS_DIR,
    LABEL_NAMES,
    TRAIN_CONFIG,
)

log = logging.getLogger("finsentiment.push")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--model-dir", default=str(DEFAULT_OUTPUT_DIR),
                   help="Local path to the trained checkpoint.")
    p.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR),
                   help="Where to look for evaluation.json / test_metrics.json.")
    p.add_argument("--repo-id", required=True,
                   help='Hub repo id, e.g. "username/finsentiment-deberta-v3-base".')
    p.add_argument("--token", default=os.environ.get("HF_TOKEN"),
                   help="HF write token. Defaults to $HF_TOKEN; if neither is "
                        "set, uses the token stored by `huggingface-cli login`.")
    p.add_argument("--private", action="store_true",
                   help="Create the repo as private (no-op if it exists).")
    p.add_argument("--commit-message", default="Upload fine-tuned FinSentiment model")
    p.add_argument("--card-only", action="store_true",
                   help="Only (re)generate and push the README, not the weights.")
    p.add_argument("--dry-run", action="store_true",
                   help="Render the model card to stdout without pushing anything.")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Validation
# ─────────────────────────────────────────────────────────────────────────────
_REQUIRED_MODEL_FILES = (
    # At least one of these will exist; we just check the directory is a
    # plausible HF checkpoint by loading it.
    "config.json",
)


def validate_checkpoint(model_dir: Path) -> None:
    if not model_dir.exists():
        sys.exit(f"✗ Checkpoint directory not found: {model_dir}")
    missing = [f for f in _REQUIRED_MODEL_FILES if not (model_dir / f).exists()]
    if missing:
        sys.exit(f"✗ {model_dir} is missing required files: {missing}")
    # Sanity check: actually load the model + tokenizer.
    log.info("Validating checkpoint at %s ...", model_dir)
    AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    AutoTokenizer.from_pretrained(str(model_dir))
    log.info("✓ Checkpoint loads cleanly.")


# ─────────────────────────────────────────────────────────────────────────────
# Model card
# ─────────────────────────────────────────────────────────────────────────────
def _load_metrics(results_dir: Path) -> dict:
    """Prefer evaluation.json (multi-model); fall back to test_metrics.json."""
    for fname in ("evaluation.json", "test_metrics.json"):
        path = results_dir / fname
        if path.exists():
            log.info("Loading metrics from %s", path)
            return {"source": fname, "data": json.loads(path.read_text())}
    log.warning("No metrics file found in %s — card will be minimal.", results_dir)
    return {"source": None, "data": {}}


def _format_metric(v: float) -> str:
    return f"{v:.3f}" if isinstance(v, (int, float)) else str(v)


def build_model_card(repo_id: str, metrics: dict) -> str:
    """Render a HuggingFace-style README.md model card."""
    base = TRAIN_CONFIG.base_model
    pb = DATA_CONFIG.phrasebank_repo
    tw = DATA_CONFIG.twitter_repo

    # Pull headline numbers out of whichever metrics file we have.
    headline = ""
    metrics_table = ""
    if metrics["source"] == "evaluation.json":
        ft = metrics["data"].get("finetuned", {})
        fb = metrics["data"].get("finbert_zero_shot")
        if ft:
            headline = (
                f"Test macro-F1: **{_format_metric(ft.get('f1_macro', 0))}** "
                f"(accuracy {_format_metric(ft.get('accuracy', 0))}, "
                f"ECE {_format_metric(ft.get('ece', 0))})."
            )
            rows = [
                "| Metric | Fine-tuned | "
                + ("FinBERT (zero-shot) |" if fb else ""),
                "|---|:---:|"
                + (":---:|" if fb else ""),
            ]
            for key, label in [
                ("f1_macro", "macro-F1"),
                ("accuracy", "accuracy"),
                ("f1_negative", "F1 (negative)"),
                ("f1_neutral", "F1 (neutral)"),
                ("f1_positive", "F1 (positive)"),
                ("ece", "Expected Calibration Error"),
            ]:
                if key in ft:
                    row = f"| {label} | {_format_metric(ft[key])} |"
                    if fb and key in fb:
                        row += f" {_format_metric(fb[key])} |"
                    rows.append(row)
            metrics_table = "\n".join(rows)
    elif metrics["source"] == "test_metrics.json":
        data = metrics["data"]
        headline = (
            f"Test macro-F1: **{_format_metric(data.get('test_f1_macro', 0))}** "
            f"(accuracy {_format_metric(data.get('test_accuracy', 0))})."
        )

    card = f"""---
license: apache-2.0
base_model: {base}
tags:
  - financial-sentiment
  - sentiment-analysis
  - deberta-v3
  - transformers
  - text-classification
datasets:
  - {pb}
  - {tw}
metrics:
  - f1
  - accuracy
pipeline_tag: text-classification
language:
  - en
---

# {repo_id.split('/')[-1]}

Fine-tuned `{base}` for three-class financial sentiment classification
(`negative` / `neutral` / `positive`) on a combined corpus of:

- **Financial PhraseBank** (via the `{pb}` mirror)
- **Twitter Financial News Sentiment** (`{tw}`)

{headline}

## Evaluation

{metrics_table or "_(no metrics file found at push time)_"}

Evaluation was run on a stratified 10% test split of the combined corpus
(seed 42), with `ProsusAI/finbert` as a zero-shot domain-pretrained baseline.

## How to use

```python
from transformers import pipeline

clf = pipeline("text-classification", model="{repo_id}", top_k=None)
clf("Apple beat earnings expectations on iPhone strength.")
# → [{{'label': 'positive', 'score': 0.97}}, ...]
```

## Training details

Trained with `Trainer` (HuggingFace `transformers >= 4.46`) using:

- Class-weighted cross-entropy loss (sklearn `balanced` weighting on the
  training split)
- Label smoothing (factor 0.05)
- Cosine LR schedule with 10% warmup
- Mixed-precision (fp16) on a single NVIDIA T4 GPU

See the [project repository](https://github.com/) for the full training script
(`src/train.py`) and the analysis notebook.

## Intended use & limitations

Designed for short-form financial English text (headlines, tweets, brief
analyst notes). It has *not* been trained for:

- Languages other than English
- Long-form financial documents (10-Ks, earnings call transcripts)
- Fine-grained sentiment beyond three classes

Labels follow the `nickmuchi/financial-classification` mirror's convention,
which is itself derived from the original PhraseBank annotation scheme.
"""
    return card


# ─────────────────────────────────────────────────────────────────────────────
# Push
# ─────────────────────────────────────────────────────────────────────────────
def push(
    model_dir: Path,
    repo_id: str,
    token: Optional[str],
    private: bool,
    commit_message: str,
    card: str,
    card_only: bool,
) -> str:
    api = HfApi(token=token)

    log.info("Ensuring repo %s exists...", repo_id)
    create_repo(repo_id, token=token, private=private, exist_ok=True, repo_type="model")

    # Write the model card to a temp path next to the checkpoint.
    card_path = model_dir / "README.md"
    card_path.write_text(card, encoding="utf-8")
    log.info("Wrote model card → %s", card_path)

    if card_only:
        log.info("Pushing model card only...")
        api.upload_file(
            path_or_fileobj=str(card_path),
            path_in_repo="README.md",
            repo_id=repo_id,
            commit_message=commit_message,
        )
    else:
        log.info("Pushing full checkpoint directory %s ...", model_dir)
        api.upload_folder(
            folder_path=str(model_dir),
            repo_id=repo_id,
            commit_message=commit_message,
            ignore_patterns=["checkpoint-*", "*.tmp", "training_args.bin", "trainer_state.json"],
        )
    return f"https://huggingface.co/{repo_id}"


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

    model_dir = Path(args.model_dir)
    results_dir = Path(args.results_dir)
    validate_checkpoint(model_dir)
    metrics = _load_metrics(results_dir)
    card = build_model_card(args.repo_id, metrics)

    if args.dry_run:
        print(card)
        return

    if args.token:
        login(token=args.token, add_to_git_credential=False)

    url = push(
        model_dir=model_dir,
        repo_id=args.repo_id,
        token=args.token,
        private=args.private,
        commit_message=args.commit_message,
        card=card,
        card_only=args.card_only,
    )
    log.info("✓ Done. View at: %s", url)


if __name__ == "__main__":
    main()
