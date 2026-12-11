"""Lazy loaders for optional heavy dependencies.

NewsBot 2.0 is designed to *degrade gracefully*: every component has a
classical fallback so the system still runs (and the tests still pass) when
spaCy models, NLTK data, or transformer weights are unavailable. Each loader
caches its result and logs which backend is active, so results always say how
they were produced.
"""
from __future__ import annotations

import logging
from functools import lru_cache

logger = logging.getLogger("newsbot")


@lru_cache(maxsize=None)
def load_spacy(model_name: str = "en_core_web_sm"):
    """Return a loaded spaCy pipeline, or ``None`` if spaCy/model is missing."""
    try:
        import spacy
        return spacy.load(model_name)
    except Exception as exc:  # ImportError or OSError (model not downloaded)
        logger.warning("spaCy model %s unavailable (%s); using regex fallbacks.", model_name, exc)
        return None


@lru_cache(maxsize=None)
def load_vader():
    """Return NLTK's VADER analyzer, or ``None`` if NLTK/lexicon is missing."""
    try:
        from nltk.sentiment import SentimentIntensityAnalyzer
        return SentimentIntensityAnalyzer()
    except Exception as exc:
        logger.warning("VADER unavailable (%s); using built-in mini lexicon.", exc)
        return None


@lru_cache(maxsize=None)
def nltk_stopwords() -> frozenset:
    """English stop words from NLTK, falling back to scikit-learn's list."""
    try:
        from nltk.corpus import stopwords
        words = set(stopwords.words("english"))
    except Exception:
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        words = set(ENGLISH_STOP_WORDS)
    # Keep negation: "not good" and "good" should not look identical.
    return frozenset(words - {"no", "not", "nor"})


def transformers_available() -> bool:
    try:
        import transformers  # noqa: F401
        import torch  # noqa: F401
        return True
    except Exception:
        return False


@lru_cache(maxsize=None)
def load_hf_pipeline(task: str, model_name: str):
    """Load a Hugging Face pipeline once; ``None`` when unavailable."""
    if not transformers_available():
        return None
    try:
        from transformers import pipeline
        return pipeline(task, model=model_name)
    except Exception as exc:
        logger.warning("Could not load %s model %s (%s).", task, model_name, exc)
        return None


@lru_cache(maxsize=None)
def load_sentence_transformer(model_name: str):
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(model_name)
    except Exception as exc:
        logger.warning("sentence-transformers unavailable (%s); using TF-IDF + LSA embeddings.", exc)
        return None
