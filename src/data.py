"""Dataset loading + stratified splits.

Both sources are loaded from the HuggingFace Hub via `datasets.load_dataset`:
  • `nickmuchi/financial-classification`         — Financial PhraseBank mirror
  • `zeroshot/twitter-financial-news-sentiment`  — Twitter Financial News

The PhraseBank mirror is used instead of the canonical `takala/financial_phrasebank`
because the latter is script-based and its auto-conversion to parquet is broken,
so `datasets` v3+ refuses to load it.
"""
from __future__ import annotations

import logging
from typing import Tuple

import pandas as pd
from datasets import Dataset, DatasetDict, load_dataset
from sklearn.model_selection import train_test_split

from src.config import DataConfig, ID2LABEL

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# PhraseBank
# ─────────────────────────────────────────────────────────────────────────────
_TEXT_CANDIDATES = ("text", "sentence", "Sentence", "Text", "headline", "Headline")
_LABEL_CANDIDATES = (
    "label_id", "label", "Label",
    "sentiment", "Sentiment",
    "labels", "target", "class",
)
_STR_TO_ID = {
    "negative": 0, "neutral": 1, "positive": 2,
    "Negative": 0, "Neutral": 1, "Positive": 2,
    "NEGATIVE": 0, "NEUTRAL": 1, "POSITIVE": 2,
    "neg": 0, "neu": 1, "pos": 2,
    "0": 0, "1": 1, "2": 2,
}


def _normalise_columns(df: pd.DataFrame, repo: str) -> pd.DataFrame:
    """Best-effort rename so the dataframe ends up with `text` and `label_id`."""
    text_col = next((c for c in _TEXT_CANDIDATES if c in df.columns), None)
    if text_col is None:
        raise KeyError(
            f"None of {_TEXT_CANDIDATES} found in {repo} columns {df.columns.tolist()}"
        )
    if text_col != "text":
        df = df.rename(columns={text_col: "text"})

    label_col = next((c for c in _LABEL_CANDIDATES if c in df.columns), None)
    if label_col is None:
        raise KeyError(
            f"None of {_LABEL_CANDIDATES} found in {repo} columns {df.columns.tolist()}"
        )
    if label_col != "label_id":
        df = df.rename(columns={label_col: "label_id"})

    if df["label_id"].dtype == object:
        mapped = df["label_id"].map(_STR_TO_ID)
        if mapped.isna().any():
            unrecognised = df.loc[mapped.isna(), "label_id"].unique()[:10]
            raise ValueError(
                f"Unrecognised label values in {repo}: {unrecognised}. "
                "Extend src.data._STR_TO_ID to handle these."
            )
        df["label_id"] = mapped
    df["label_id"] = df["label_id"].astype(int)
    return df


def load_phrasebank(cfg: DataConfig) -> pd.DataFrame:
    """Load the PhraseBank mirror and return a canonical dataframe."""
    log.info("Loading PhraseBank from %s", cfg.phrasebank_repo)
    raw = load_dataset(cfg.phrasebank_repo, split="train")
    df = _normalise_columns(raw.to_pandas(), cfg.phrasebank_repo)
    df = df[["text", "label_id"]].dropna().reset_index(drop=True)
    df["source"] = "phrasebank"
    df["label"] = df["label_id"].map(ID2LABEL)
    if cfg.max_rows_phrasebank is not None:
        df = df.head(cfg.max_rows_phrasebank).copy()
    log.info("PhraseBank: %d rows", len(df))
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Twitter
# ─────────────────────────────────────────────────────────────────────────────
def _load_twitter_split(cfg: DataConfig, split: str) -> pd.DataFrame:
    raw = load_dataset(cfg.twitter_repo, split=split)
    df = raw.to_pandas().rename(columns={"label": "_orig_label"})
    df["label_id"] = df["_orig_label"].map(cfg.twitter_remap)
    df = df[["text", "label_id"]].copy()
    df["source"] = "twitter"
    df["label"] = df["label_id"].map(ID2LABEL)
    return df


def load_twitter(cfg: DataConfig) -> pd.DataFrame:
    """Load Twitter financial news (train + validation) as a single dataframe."""
    log.info("Loading Twitter from %s", cfg.twitter_repo)
    tw_train = _load_twitter_split(cfg, "train")
    tw_valid = _load_twitter_split(cfg, "validation")
    df = pd.concat([tw_train, tw_valid], ignore_index=True)
    if cfg.max_rows_twitter is not None:
        df = df.head(cfg.max_rows_twitter).copy()
    log.info("Twitter: %d rows", len(df))
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Combine + stratified split
# ─────────────────────────────────────────────────────────────────────────────
def build_combined_df(cfg: DataConfig) -> pd.DataFrame:
    """Load both sources, optionally drop duplicates, return one dataframe."""
    pb = load_phrasebank(cfg)
    tw = load_twitter(cfg)
    if cfg.drop_duplicates:
        pb = pb.drop_duplicates(subset=["text"]).reset_index(drop=True)
        tw = tw.drop_duplicates(subset=["text"]).reset_index(drop=True)
    df = pd.concat([pb, tw], ignore_index=True)
    log.info("Combined: %d rows", len(df))
    return df


def stratified_split(
    df: pd.DataFrame,
    val_size: float,
    test_size: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Two-stage stratified split: (train, val, test).

    Stratifies on `label_id` so each split preserves the class distribution
    of the combined corpus.
    """
    if not (0 < val_size < 1) or not (0 < test_size < 1):
        raise ValueError("val_size and test_size must be in (0, 1)")
    if val_size + test_size >= 1:
        raise ValueError("val_size + test_size must be < 1")

    # First peel off the test split…
    train_val, test = train_test_split(
        df,
        test_size=test_size,
        stratify=df["label_id"],
        random_state=seed,
    )
    # …then carve val out of the remainder. Adjust ratio so it's val_size of
    # the *original* dataframe, not of train_val.
    val_ratio = val_size / (1.0 - test_size)
    train, val = train_test_split(
        train_val,
        test_size=val_ratio,
        stratify=train_val["label_id"],
        random_state=seed,
    )
    log.info("Split sizes — train=%d  val=%d  test=%d", len(train), len(val), len(test))
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def to_hf_dataset(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
) -> DatasetDict:
    """Wrap the split dataframes in a `DatasetDict` ready for `Trainer`."""
    keep = ["text", "label_id", "source"]
    return DatasetDict(
        train=Dataset.from_pandas(train[keep], preserve_index=False),
        validation=Dataset.from_pandas(val[keep], preserve_index=False),
        test=Dataset.from_pandas(test[keep], preserve_index=False),
    )
