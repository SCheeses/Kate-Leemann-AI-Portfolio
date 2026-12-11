"""Feature extraction: TF-IDF, dense LSA embeddings, and handcrafted features."""
from __future__ import annotations

import re

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer


def build_tfidf(max_features=5000, ngram_range=(1, 2), min_df=2, max_df=0.8, sublinear_tf=True):
    """TF-IDF configuration used by the midterm's best search results."""
    return TfidfVectorizer(max_features=max_features, ngram_range=ngram_range, min_df=min_df,
                           max_df=max_df, sublinear_tf=sublinear_tf)


class FeatureExtractor:
    """Fit TF-IDF once and expose sparse, dense (LSA), and handcrafted views."""

    def __init__(self, max_features=5000, ngram_range=(1, 2), min_df=2, max_df=0.8, n_components=100,
                 random_state=42):
        self.vectorizer = build_tfidf(max_features, ngram_range, min_df, max_df)
        self.n_components = n_components
        self.random_state = random_state
        self.svd = None

    def fit(self, processed_texts):
        X = self.vectorizer.fit_transform(processed_texts)
        k = max(2, min(self.n_components, X.shape[1] - 1, X.shape[0] - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=self.random_state).fit(X)
        return self

    def tfidf(self, processed_texts):
        return self.vectorizer.transform(processed_texts)

    def dense(self, processed_texts):
        """L2-normalized LSA vectors, suitable for cosine similarity."""
        Z = self.svd.transform(self.tfidf(processed_texts))
        norms = np.linalg.norm(Z, axis=1, keepdims=True)
        return Z / np.where(norms == 0, 1, norms)

    def top_terms(self, processed_text, n=10):
        row = self.tfidf([processed_text])
        names = self.vectorizer.get_feature_names_out()
        idx = row.toarray()[0].argsort()[::-1][:n]
        return [(names[i], float(row[0, i])) for i in idx if row[0, i] > 0]

    @property
    def feature_names(self):
        return self.vectorizer.get_feature_names_out()


def handcrafted_features(text: str) -> dict:
    """Readability and style features useful for exploration and explanations."""
    text = text or ""
    words = re.findall(r"[A-Za-z']+", text)
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    n_words = max(len(words), 1)
    syllables = sum(max(1, len(re.findall(r"[aeiouy]+", w.lower()))) for w in words)
    return {
        "char_count": len(text),
        "word_count": len(words),
        "sentence_count": len(sentences),
        "avg_word_length": sum(map(len, words)) / n_words,
        "avg_sentence_length": len(words) / max(len(sentences), 1),
        "digit_ratio": sum(c.isdigit() for c in text) / max(len(text), 1),
        "quote_count": text.count('"') // 2,
        # Flesch reading ease: higher = easier.
        "flesch_reading_ease": 206.835 - 1.015 * (len(words) / max(len(sentences), 1))
        - 84.6 * (syllables / n_words),
    }
