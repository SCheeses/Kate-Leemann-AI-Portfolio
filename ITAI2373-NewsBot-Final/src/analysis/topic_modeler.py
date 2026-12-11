"""Topic discovery with LDA and NMF (Module A, rubric item: Topic Modeling).

* ``fit_transform`` learns topics and returns document-topic distributions.
* ``select_n_topics`` compares candidate topic counts with a UMass-style
  coherence score and topic diversity (no gensim required).
* ``topic_trends`` tracks topic prevalence across time periods and flags
  emerging/declining topics; it needs a date column.
* ``cluster_documents`` groups articles by dominant topic.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF, LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


class TopicModeler:
    def __init__(self, n_topics: int = 10, method: str = "lda", max_features: int = 5000,
                 min_df: int = 2, max_df: float = 0.85, random_state: int = 42,
                 extra_stop_words=("not", "no", "nor", "mr", "mrs", "ms", "say", "said")):
        if method not in {"lda", "nmf"}:
            raise ValueError("method must be 'lda' or 'nmf'")
        self.n_topics, self.method = n_topics, method
        self.max_features, self.min_df, self.max_df = max_features, min_df, max_df
        self.random_state = random_state
        # Negation is kept for classification but is noise for theme discovery.
        self.extra_stop_words = list(extra_stop_words) if extra_stop_words else None
        self.vectorizer = None
        self.model = None
        self.doc_topic_ = None
        self.labels_: dict[int, str] = {}

    # LDA models word counts; NMF works best on TF-IDF weights.
    def _make_vectorizer(self, n_docs):
        min_df = self.min_df if n_docs >= 10 else 1
        max_df = self.max_df if n_docs >= 10 else 1.0
        cls = CountVectorizer if self.method == "lda" else TfidfVectorizer
        return cls(max_features=self.max_features, min_df=min_df, max_df=max_df, stop_words=self.extra_stop_words)

    def _make_model(self, k):
        if self.method == "lda":
            return LatentDirichletAllocation(n_components=k, learning_method="batch", max_iter=25,
                                             random_state=self.random_state)
        return NMF(n_components=k, init="nndsvda", max_iter=400, random_state=self.random_state)

    def fit_transform(self, processed_docs):
        """Train on preprocessed documents; return normalized doc-topic matrix."""
        docs = list(processed_docs)
        self.vectorizer = self._make_vectorizer(len(docs))
        X = self.vectorizer.fit_transform(docs)
        self._X = X
        self.model = self._make_model(self.n_topics)
        W = self.model.fit_transform(X)
        self.doc_topic_ = self._normalize(W)
        self.labels_ = {k: " / ".join(self.get_topic_words(k, 3)) for k in range(self.n_topics)}
        return self.doc_topic_

    fit_topics = fit_transform

    @staticmethod
    def _normalize(W):
        sums = W.sum(axis=1, keepdims=True)
        return W / np.where(sums == 0, 1, sums)

    def transform(self, processed_docs):
        """Topic distributions for new preprocessed documents."""
        return self._normalize(self.model.transform(self.vectorizer.transform(list(processed_docs))))

    def get_topic_words(self, topic_id: int, n_words: int = 10):
        """Top words for one topic."""
        names = self.vectorizer.get_feature_names_out()
        return [str(names[i]) for i in self.model.components_[topic_id].argsort()[::-1][:n_words]]

    def topics_table(self, n_words: int = 10) -> pd.DataFrame:
        """One row per topic: label, prevalence, top words."""
        prevalence = self.doc_topic_.mean(axis=0)
        return pd.DataFrame([{"topic": k, "label": self.labels_[k], "prevalence": round(float(prevalence[k]), 4),
                              "top_words": ", ".join(self.get_topic_words(k, n_words))}
                             for k in range(self.n_topics)])

    def get_article_topics(self, processed_text: str, top_n: int = 3):
        """Strongest topics for one preprocessed article."""
        dist = self.transform([processed_text])[0]
        return [{"topic": int(k), "label": self.labels_[k], "weight": round(float(dist[k]), 4)}
                for k in dist.argsort()[::-1][:top_n]]

    # ------------------------------------------------------------- evaluation
    def coherence(self, n_words: int = 10) -> float:
        """Mean UMass coherence over topics (closer to 0 is better).

        C(t) = sum_{i<j} log((D(w_i, w_j) + 1) / D(w_j)) over the topic's top
        words, where D counts documents containing the word(s).
        """
        B = (self._X > 0).astype(np.int32).tocsc()
        vocab = {w: i for i, w in enumerate(self.vectorizer.get_feature_names_out())}
        scores = []
        for k in range(self.n_topics):
            ids = [vocab[w] for w in self.get_topic_words(k, n_words)]
            total, pairs = 0.0, 0
            for a in range(1, len(ids)):
                for b in range(a):
                    co = B[:, ids[a]].multiply(B[:, ids[b]]).sum()
                    df_b = B[:, ids[b]].sum()
                    if df_b:
                        total += np.log((co + 1) / df_b)
                        pairs += 1
            scores.append(total / max(pairs, 1))
        return float(np.mean(scores))

    def diversity(self, n_words: int = 10) -> float:
        """Share of unique words across all topics' top words (1.0 = no overlap)."""
        words = [w for k in range(self.n_topics) for w in self.get_topic_words(k, n_words)]
        return len(set(words)) / max(len(words), 1)

    def select_n_topics(self, processed_docs, candidates=(5, 8, 10, 12, 15)) -> pd.DataFrame:
        """Fit each candidate k and report coherence, diversity, and (LDA) perplexity."""
        rows, original = [], self.n_topics
        for k in candidates:
            self.n_topics = k
            self.fit_transform(processed_docs)
            row = {"n_topics": k, "coherence_umass": round(self.coherence(), 4),
                   "diversity": round(self.diversity(), 4)}
            if self.method == "lda":
                row["perplexity"] = round(float(self.model.perplexity(self._X)), 1)
            rows.append(row)
        self.n_topics = original
        self.fit_transform(processed_docs)
        return pd.DataFrame(rows)

    def topic_category_crosstab(self, categories) -> pd.DataFrame:
        """How dominant topics line up with known labels (interpretability check)."""
        dominant = self.doc_topic_.argmax(axis=1)
        tab = pd.crosstab(pd.Series([self.labels_[k] for k in dominant], name="topic"),
                          pd.Series(list(categories), name="category"), normalize="index")
        return tab.round(3)

    # ------------------------------------------------------------ clustering
    def cluster_documents(self) -> np.ndarray:
        """Dominant-topic cluster id per training document."""
        return self.doc_topic_.argmax(axis=1)

    # ---------------------------------------------------------------- trends
    def topic_trends(self, dates, freq: str = "M", doc_topic=None, min_docs: int = 1) -> pd.DataFrame:
        """Average topic share per period; requires one date per document."""
        W = self.doc_topic_ if doc_topic is None else doc_topic
        dates = pd.to_datetime(pd.Series(list(dates)), errors="coerce")
        if dates.isna().all():
            raise ValueError("topic_trends needs parseable dates; this dataset has none.")
        frame = pd.DataFrame(W, columns=[self.labels_[k] for k in range(W.shape[1])])
        frame["period"] = dates.dt.to_period(freq).values
        grouped = frame.dropna(subset=["period"]).groupby("period")
        counts = grouped.size()
        return grouped.mean()[counts >= min_docs]

    track_topic_trends = topic_trends

    @staticmethod
    def emerging_topics(trends: pd.DataFrame, top_n: int = 3) -> dict:
        """Compare last vs. first half of the timeline: biggest risers and fallers."""
        if len(trends) < 2:
            return {"emerging": [], "declining": []}
        half = len(trends) // 2
        change = trends.iloc[half:].mean() - trends.iloc[:half].mean()
        return {"emerging": [(t, round(float(v), 4)) for t, v in change.nlargest(top_n).items()],
                "declining": [(t, round(float(v), 4)) for t, v in change.nsmallest(top_n).items()]}
