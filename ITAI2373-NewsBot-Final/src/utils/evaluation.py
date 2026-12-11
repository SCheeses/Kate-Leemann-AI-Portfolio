"""Evaluation utilities: classification metrics, calibration, topic quality,
summarization, intent accuracy, and timing."""
from __future__ import annotations

import time
from contextlib import contextmanager

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_recall_fscore_support)


def classification_metrics(y_true, y_pred, labels=None) -> dict:
    labels = labels if labels is not None else sorted(set(y_true) | set(y_pred))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "weighted_f1": round(f1_score(y_true, y_pred, average="weighted", zero_division=0), 4),
        "per_class": pd.DataFrame({"precision": p, "recall": r, "f1": f, "support": s}, index=labels).round(4),
        "confusion_matrix": pd.DataFrame(confusion_matrix(y_true, y_pred, labels=labels), index=labels, columns=labels),
        "report": classification_report(y_true, y_pred, labels=labels, zero_division=0),
    }


def expected_calibration_error(y_true, proba, classes, n_bins: int = 10) -> dict:
    """ECE: average gap between confidence and accuracy across confidence bins."""
    proba = np.asarray(proba)
    conf = proba.max(axis=1)
    pred = np.asarray(classes)[proba.argmax(axis=1)]
    correct = (pred == np.asarray(y_true)).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    rows, ece = [], 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            gap = abs(correct[m].mean() - conf[m].mean())
            ece += m.mean() * gap
            rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()), "mean_confidence": conf[m].mean(),
                         "accuracy": correct[m].mean()})
    return {"ece": round(float(ece), 4), "bins": pd.DataFrame(rows).round(4)}


def review_queue_tradeoff(y_true, proba, classes, thresholds=(0.4, 0.5, 0.6, 0.7, 0.8, 0.9)) -> pd.DataFrame:
    """Accuracy on auto-routed articles vs. share sent to human review, per threshold."""
    proba = np.asarray(proba)
    conf = proba.max(axis=1)
    pred = np.asarray(classes)[proba.argmax(axis=1)]
    y = np.asarray(y_true)
    rows = []
    for t in thresholds:
        auto = conf >= t
        rows.append({"threshold": t, "auto_routed_share": round(float(auto.mean()), 4),
                     "auto_accuracy": round(float((pred[auto] == y[auto]).mean()), 4) if auto.any() else np.nan,
                     "review_share": round(float((~auto).mean()), 4)})
    return pd.DataFrame(rows)


def intent_accuracy(intent_classifier, labelled_queries) -> dict:
    """``labelled_queries``: list of (query, expected_intent)."""
    preds = [intent_classifier.classify_intent(q)[0] for q, _ in labelled_queries]
    gold = [g for _, g in labelled_queries]
    wrong = [(q, g, p) for (q, g), p in zip(labelled_queries, preds) if g != p]
    return {"accuracy": round(float(np.mean([p == g for p, g in zip(preds, gold)])), 4), "errors": wrong}


@contextmanager
def timer(store: dict, key: str):
    start = time.perf_counter()
    yield
    store[key] = round(time.perf_counter() - start, 4)
