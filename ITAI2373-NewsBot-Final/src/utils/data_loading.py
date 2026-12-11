"""Load the BBC dataset and reproduce the midterm's train/test split.

The split (stratified, 20% test, seed 42, after exact-duplicate removal) is
identical to the midterm so results remain comparable. Because that holdout
already informed midterm error analysis, final-project scores on it are
comparisons, not untouched estimates (see docs/technical_documentation.md).
"""
from __future__ import annotations

import os
import warnings

import pandas as pd
from sklearn.model_selection import train_test_split

from config.settings import DEFAULT_CONFIG, NewsBotConfig
from src.data_processing.data_validator import DataValidator


def load_dataset(config: NewsBotConfig | None = None, allow_demo: bool | None = None):
    """Return ``(df, report, is_demo)``.

    If the CSV is missing and ``allow_demo`` (or env ``NEWSBOT_DEMO=1``) is set,
    a synthetic corpus is returned with a warning; otherwise FileNotFoundError.
    """
    cfg = config or DEFAULT_CONFIG
    allow_demo = os.environ.get("NEWSBOT_DEMO") == "1" if allow_demo is None else allow_demo
    path = cfg.find_dataset()
    if path is None:
        if not allow_demo:
            raise FileNotFoundError(
                f"'{cfg.dataset_filename}' not found. Download it from "
                "https://www.kaggle.com/competitions/learn-ai-bbc/data and place it in data/raw/ "
                "(or /content/ on Colab), or set NEWSBOT_DATASET to its path.")
        from src.utils.demo_data import make_corpus
        warnings.warn("BBC CSV not found: using the SYNTHETIC demo corpus. Do not report these numbers.")
        df = make_corpus(40).drop_duplicates(subset="content").reset_index(drop=True)
        df["word_count"] = df["content"].str.split().str.len()
        return df, None, True
    df, report = DataValidator().load_and_clean(path)
    return df, report, False


def train_test(df: pd.DataFrame, config: NewsBotConfig | None = None):
    cfg = config or DEFAULT_CONFIG
    train_df, test_df = train_test_split(df, test_size=cfg.test_size, random_state=cfg.random_state,
                                         stratify=df["category"])
    assert set(train_df["content"]).isdisjoint(test_df["content"]), "Leakage between train and test."
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
