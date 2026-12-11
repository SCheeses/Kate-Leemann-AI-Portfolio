"""Sentiment analysis with emotion cues, aspect sentiment, trends, and anomalies.

Backends: NLTK VADER (as in the midterm) or, when VADER data is missing, a small
built-in lexicon with the same output format. An optional transformer model
can be added through ``transformer_model`` for comparison.
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd

from src.data_processing.text_preprocessor import split_sentences
from src.utils.deps import load_hf_pipeline, load_vader

# Exploratory emotion vocabulary from the midterm (not a validated dictionary).
EMOTION_LEXICON = {
    "joy": {"joy", "happy", "delight", "celebrate", "pleased", "thrilled", "win", "success"},
    "sadness": {"sad", "sadness", "grief", "mourn", "sorrow", "unhappy", "loss"},
    "anger": {"anger", "angry", "furious", "outrage", "rage", "resentment", "condemn"},
    "fear": {"fear", "afraid", "terror", "panic", "anxiety", "frightened", "threat", "risk"},
    "surprise": {"surprise", "surprised", "unexpected", "astonish", "amaze", "shock"},
    "trust": {"trust", "confidence", "reliable", "credible", "faith", "secure"},
}

_MINI_LEXICON = {
    **{w: 2.0 for w in "good great excellent success win won record strong growth gain boost improve "
       "positive happy celebrate praise optimistic best benefit rise rises rising profit".split()},
    **{w: -2.0 for w in "bad poor terrible crisis loss lose lost fail failure weak decline drop fall "
       "negative sad angry fear risk threat warn warning concern worst cut cuts crash scandal".split()},
}
_NEGATORS = {"not", "no", "never", "n't", "without", "nor"}


def _mini_polarity(text: str) -> dict:
    tokens = re.findall(r"[a-z']+", text.lower())
    score, pos, neg = 0.0, 0.0, 0.0
    for i, tok in enumerate(tokens):
        val = _MINI_LEXICON.get(tok, 0.0)
        if val and any(t in _NEGATORS for t in tokens[max(0, i - 3):i]):
            val = -val * 0.75
        score += val
        pos += max(val, 0)
        neg += max(-val, 0)
    compound = score / np.sqrt(score * score + 15) if score else 0.0
    total = len(tokens) or 1
    p, n = min(pos / total, 1), min(neg / total, 1)
    return {"compound": float(compound), "pos": p, "neg": n, "neu": max(0.0, 1 - p - n)}


class SentimentEvolutionTracker:
    def __init__(self, positive_threshold=0.05, negative_threshold=-0.05, transformer_model: str | None = None):
        self.vader = load_vader()
        self.backend = "vader" if self.vader is not None else "mini-lexicon"
        self.pos_t, self.neg_t = positive_threshold, negative_threshold
        self.transformer = load_hf_pipeline("sentiment-analysis", transformer_model) if transformer_model else None

    def _scores(self, text: str) -> dict:
        return self.vader.polarity_scores(text) if self.vader is not None else _mini_polarity(text)

    def _label(self, compound: float) -> str:
        if compound >= self.pos_t:
            return "positive"
        if compound <= self.neg_t:
            return "negative"
        return "neutral"

    def analyze_sentiment(self, article_text: str, aspects=None) -> dict:
        """Overall, sentence-level, emotional, and (optional) aspect-based sentiment."""
        if not isinstance(article_text, str) or not article_text.strip():
            return {"compound": float("nan"), "label": "unavailable", "backend": self.backend}
        overall = self._scores(article_text)
        sentences = split_sentences(article_text) or [article_text]
        sent_scores = [(s, self._scores(s)["compound"]) for s in sentences]
        compounds = np.array([c for _, c in sent_scores])
        result = {
            "compound": round(float(overall["compound"]), 4),
            "label": self._label(overall["compound"]),
            "pos": round(float(overall["pos"]), 4), "neu": round(float(overall["neu"]), 4),
            "neg": round(float(overall["neg"]), 4),
            # Confidence: agreement of sentence polarities with the overall label.
            "confidence": round(float(np.mean(np.sign(compounds) == np.sign(overall["compound"])))
                                if overall["compound"] else float(np.mean(np.abs(compounds) < 0.05)), 3),
            "subjectivity": round(float(1 - overall["neu"]), 4),
            "most_positive_sentence": max(sent_scores, key=lambda x: x[1])[0],
            "most_negative_sentence": min(sent_scores, key=lambda x: x[1])[0],
            "emotions": self.emotion_cues(article_text),
            "backend": self.backend,
        }
        if aspects:
            result["aspects"] = self.aspect_sentiment(sentences, aspects)
        if self.transformer is not None:
            out = self.transformer(article_text[:2000], truncation=True)[0]
            result["transformer"] = {"label": out["label"].lower(), "score": round(float(out["score"]), 4)}
        return result

    def aspect_sentiment(self, sentences, aspects) -> dict:
        """Mean compound score of sentences that mention each aspect (e.g. entity names)."""
        out = {}
        for aspect in aspects:
            hits = [self._scores(s)["compound"] for s in sentences if aspect.lower() in s.lower()]
            if hits:
                out[aspect] = {"mentions": len(hits), "compound": round(float(np.mean(hits)), 4),
                               "label": self._label(float(np.mean(hits)))}
        return out

    @staticmethod
    def emotion_cues(text: str) -> dict:
        """Emotion-keyword matches per 1,000 tokens (exploratory; ignores negation)."""
        tokens = re.findall(r"[a-z]+", text.lower())
        counts = Counter(tokens)
        n = max(len(tokens), 1)
        return {emo: round(1000 * sum(counts[w] for w in words) / n, 2) for emo, words in EMOTION_LEXICON.items()}

    # ------------------------------------------------------------------ trends
    def score_frame(self, texts) -> pd.DataFrame:
        """Compound score and label for each text."""
        rows = []
        for t in texts:
            s = self._scores(t) if isinstance(t, str) and t.strip() else {"compound": np.nan}
            rows.append({"compound": s["compound"], "label": self._label(s["compound"])
                         if s["compound"] == s["compound"] else "unavailable"})
        return pd.DataFrame(rows)

    def track_sentiment_over_time(self, texts, dates, freq: str = "W", groups=None) -> pd.DataFrame:
        """Mean sentiment per period (optionally per group such as category)."""
        frame = self.score_frame(texts)
        frame["period"] = pd.to_datetime(pd.Series(list(dates)), errors="coerce").dt.to_period(freq).values
        if frame["period"].isna().all():
            raise ValueError("Sentiment trends need parseable dates.")
        keys = ["period"]
        if groups is not None:
            frame["group"] = list(groups)
            keys.append("group")
        agg = frame.dropna(subset=["period"]).groupby(keys)["compound"].agg(["mean", "count", "std"])
        return agg.reset_index()

    def detect_sentiment_anomalies(self, timeline: pd.DataFrame, value_col: str = "mean",
                                   z_threshold: float = 2.0, window: int = 4) -> pd.DataFrame:
        """Flag periods whose sentiment deviates from the rolling baseline by > z standard deviations."""
        tl = timeline.copy()
        base = tl[value_col].rolling(window, min_periods=2).mean().shift(1)
        spread = tl[value_col].rolling(window, min_periods=2).std().shift(1)
        tl["z_score"] = (tl[value_col] - base) / spread.replace(0, np.nan)
        tl["anomaly"] = tl["z_score"].abs() > z_threshold
        return tl
