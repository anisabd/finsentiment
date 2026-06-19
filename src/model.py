"""Model factory + a `Trainer` subclass that supports class-weighted loss
and label smoothing simultaneously.

`transformers.Trainer` supports either weighted CE *or* label smoothing via
`TrainingArguments.label_smoothing_factor`, but not both at once — so we
override `compute_loss` to combine them.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
)

from src.config import ID2LABEL, LABEL2ID, NUM_LABELS


def build_tokenizer(base_model: str):
    return AutoTokenizer.from_pretrained(base_model, use_fast=True)


def build_model(base_model: str):
    """Initialise a SequenceClassification head on top of `base_model`."""
    return AutoModelForSequenceClassification.from_pretrained(
        base_model,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )


def compute_class_weights(label_ids: np.ndarray) -> torch.Tensor:
    """sklearn-style balanced class weights, returned as a float tensor."""
    classes = np.array(sorted(set(label_ids)))
    w = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=label_ids,
    )
    return torch.tensor(w, dtype=torch.float32)


class WeightedTrainer(Trainer):
    """Trainer with optional class-weighted CE and label smoothing.

    Pass `class_weights=None` to disable weighting; pass `label_smoothing=0.0`
    to disable smoothing. Both default to off so the class behaves like the
    stock `Trainer` if you don't pass anything.
    """

    def __init__(
        self,
        *args,
        class_weights: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._class_weights = class_weights
        self._label_smoothing = float(label_smoothing)

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs: bool = False,
        **kwargs,                       # absorb num_items_in_batch (HF ≥ 4.46)
    ):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        weights = (
            self._class_weights.to(logits.device)
            if self._class_weights is not None
            else None
        )
        loss_fn = nn.CrossEntropyLoss(
            weight=weights,
            label_smoothing=self._label_smoothing,
        )
        loss = loss_fn(
            logits.view(-1, logits.size(-1)),
            labels.view(-1),
        )
        return (loss, outputs) if return_outputs else loss
