# FinSentiment — fine-tuning DeBERTa-v3 for financial sentiment

A from-scratch fine-tune of `microsoft/deberta-v3-base` (184M) on a combined
financial-sentiment corpus (Financial PhraseBank + Twitter Financial News),
trained with a class-weighted, label-smoothed loss and evaluated against
**ProsusAI/finbert** as a strong domain-pretrained baseline.

**Headline result.** Macro-F1 jumps from **0.717 → 0.862** versus the FinBERT
zero-shot baseline on the same held-out test split — a +14.5 point lift.

<p align="center">
  <img src="assets/confusion_matrices.png"
       alt="Confusion matrices for fine-tuned DeBERTa-v3, FinBERT zero-shot, and untrained-head DeBERTa-v3"
       width="100%">
</p>

## Performance overview

The fine-tuned model lands at **0.862 macro-F1 / 0.876 accuracy** on a stratified
10% test split (~2,472 examples, seed 42), beating zero-shot FinBERT by
**+14.5 macro-F1 points**.

| Model                         | macro-F1 | accuracy | F1 negative | F1 neutral | F1 positive |
|-------------------------------|:--------:|:--------:|:-----------:|:----------:|:-----------:|
| **DeBERTa-v3-base (ours)**    | **0.862**| **0.876**| **0.836**   | **0.911**  | **0.840**   |
| FinBERT (zero-shot)           |  0.717   |  0.755   |   0.749     |   0.806    |   0.595     |
| DeBERTa-v3 (random head)      |  0.084   |  0.144   |   0.253     |   0.000    |   0.000     |

A few things worth pulling out of the numbers:

The lift over FinBERT is **balanced across classes**, not just a majority-class
gain — per-class recall lands at 87% / 89% / 87% for negative / neutral / positive,
so the macro-F1 isn't being inflated by neutral alone.

**FinBERT's main failure mode is neutral-bias**: 189 of 358 true negatives and
123 of 551 true positives leak into the neutral bucket — it catches the polarity
direction but under-commits. Fine-tuning fixes both: positive recall jumps from
69% → 87%, neutral recall from 76% → 89%.

The **dominant remaining error** for the fine-tuned model is the neutral↔positive
boundary (105 neutral→positive, 60 positive→neutral). That's the classic Financial
PhraseBank failure mode — annotators themselves disagree on what counts as
"neutral" in mildly-positive earnings language, so the model is inheriting label
noise rather than failing on signal it could otherwise catch.

The **random-head row is a sanity check**: an untrained classification head on
top of pretrained DeBERTa-v3 collapses to a single class. That F1 of 0.084 ≈
2·P(neg)/(1+P(neg)) given our class distribution — exactly what a degenerate
single-class predictor produces. Confirms the 0.862 comes from the fine-tuning,
not from leakage through DeBERTa-v3's pretrained representations.

<p align="center">
  <img src="assets/training_curves.png"
       alt="Training and validation curves over 8 epochs"
       width="80%">
</p>

## Approach

| Axis | v1 | v2 (this repo) |
|---|---|---|
| **Data** | Financial PhraseBank only (~3.5k) | PhraseBank mirror + Twitter Financial News (~15k) |
| **Model** | `distilbert-base-uncased` (66M) | `microsoft/deberta-v3-base` (184M) |
| **Loss** | plain cross-entropy | class-weighted CE + label smoothing |
| **LR schedule** | linear | cosine + 10% warmup |
| **Eval** | macro-F1 only | macro-F1, per-class F1, per-source F1, ECE |

A few specifics worth flagging:

The PhraseBank source is the `nickmuchi/financial-classification` mirror.
The canonical `takala/financial_phrasebank` repo is script-based, and
`datasets` v3+ no longer runs dataset scripts. The mirror is parquet-native,
non-gated, contains the full PhraseBank, plus a small set of additional
Kaggle financial-text labels — slightly more lexical diversity for free.

The `WeightedTrainer` subclass in `src/model.py` combines class-weighted
cross-entropy with label smoothing in one go. The stock `Trainer` supports
either-or via `TrainingArguments.label_smoothing_factor`, but not both
together, so we override `compute_loss`.

Training was done on a free Colab T4 (16 GB). The notebook also runs locally
on any 12 GB+ NVIDIA GPU. Expect 8–12 minutes for 8 epochs of training on T4.

## Repository structure

```
finsentiment/
├── src/
│   ├── config.py          # all hyperparameters in one place
│   ├── data.py            # dataset loaders + stratified splits
│   ├── model.py           # WeightedTrainer + model factory
│   ├── train.py           # CLI training script
│   ├── evaluate.py        # CLI evaluation (fine-tuned vs FinBERT vs random)
│   ├── infer.py           # CLI inference on individual sentences
│   ├── push_to_hub.py     # CLI pusher — checkpoint + auto-generated model card
│   └── utils.py           # metrics, ECE, confusion-matrix plotting
├── notebooks/
│   └── finsentiment_training.ipynb   # full walkthrough with EDA + analysis
├── assets/                # README images (checked into git)
├── requirements.txt
├── .gitignore
└── README.md
```

## Quick start

Install PyTorch separately (pick the right wheel for your platform), then
the rest of the stack:

```bash
pip install torch                       # or the CUDA wheel from pytorch.org
pip install -r requirements.txt
```

### Train

```bash
python -m src.train --output-dir checkpoints/run1 --epochs 8 --batch-size 16
```

Useful flags:

```text
--no-class-weights           # disable class-weighted CE
--no-fp16                    # disable mixed-precision (CPU / non-NVIDIA)
--push-to-hub                # push the final model to HF Hub
--hub-model-id  user/repo
```

### Evaluate

```bash
python -m src.evaluate \
    --model-dir checkpoints/run1 \
    --include-finbert \
    --include-random-head
```

Writes `results/evaluation.json` (per-model metrics + per-source breakdown for
the fine-tuned model) and `results/confusion_matrices.png`.

### Inference

```bash
python -m src.infer --model-dir checkpoints/run1 \
    --text "Apple beat earnings expectations on iPhone strength." \
    --text "Tesla missed delivery guidance."
```

Or in batch mode from a file:

```bash
python -m src.infer --model-dir checkpoints/run1 --input-file headlines.txt
```

### Push to the HuggingFace Hub

Once you're happy with a checkpoint, `src/push_to_hub.py` will upload the model,
the tokenizer, and a fully-rendered model card to the Hub. The model card is
auto-populated from `results/evaluation.json` (multi-model comparison) or
`results/test_metrics.json` (training-only) if either is present, so a fresh
push always reflects the latest numbers.

```bash
# 1. One-time login (stores token under ~/.cache/huggingface/token)
huggingface-cli login

# 2. Push the checkpoint + auto-generated model card
python -m src.push_to_hub \
    --model-dir checkpoints/run1 \
    --repo-id   YOUR_USERNAME/finsentiment-deberta-v3-base
```

Useful flags:

```text
--token  "$HF_TOKEN"   # non-interactive auth (CI / scripts)
--private             # create the repo as private
--card-only           # only (re)push the model card, not the weights
--dry-run             # render the card to stdout, don't touch the Hub
```

The dry-run mode is handy for sanity-checking what your model card will look
like before you push anything — useful for iterating on metric formatting or
catching a typo in the repo id:

```bash
python -m src.push_to_hub \
    --model-dir checkpoints/run1 \
    --repo-id   YOUR_USERNAME/finsentiment-deberta-v3-base \
    --dry-run
```

If you forgot to run `src/evaluate.py` first, the script falls back to a
minimal card and warns rather than failing. Re-run with `--card-only` after
you have evaluation numbers to update just the README without re-uploading
the ~700 MB of weights.

## Notebook walkthrough

`notebooks/finsentiment_training.ipynb` is the long-form version: EDA, the
same training pipeline as `src/train.py`, side-by-side baseline comparison,
calibration analysis (reliability diagrams + ECE), and a hardest-examples
inspection.

## Reproducibility

Seed 42 throughout — same stratified split, same shuffle order, same
class-weight tensor. Re-running `src.train` followed by `src.evaluate`
against the same checkpoint should reproduce the test-set numbers in the
table above to within ~0.005 macro-F1 (training non-determinism on GPU).

## License & attribution

Datasets:

- **Financial PhraseBank** — Malo et al. 2014, *Good debt or bad debt:
  Detecting semantic orientations in economic texts.* Loaded here via the
  `nickmuchi/financial-classification` mirror.
- **Twitter Financial News Sentiment** — `zeroshot/twitter-financial-news-sentiment`.

Baseline:

- **FinBERT** — `ProsusAI/finbert`, Araci 2019.

Model:

- **DeBERTa-v3-base** — He et al. 2021, `microsoft/deberta-v3-base`.

This repository is provided as a portfolio reference. Adapt freely.
