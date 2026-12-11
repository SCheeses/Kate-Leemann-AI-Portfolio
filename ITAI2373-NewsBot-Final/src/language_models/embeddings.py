"""Semantic embeddings and search (Module B).

Backends, in order of preference:
1. sentence-transformers (``all-MiniLM-L6-v2``) — contextual sentence embeddings.
2. TF-IDF + truncated SVD (LSA) — classical latent semantic embeddings that
   capture co-occurrence-based similarity beyond exact keyword overlap.
The active backend is reported in ``self.backend``.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data_processing.text_preprocessor import TextPreprocessor
from src.utils.deps import load_sentence_transformer


def _l2(X):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.where(n == 0, 1, n)


class SemanticSearchEngine:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 use_transformers: bool = True, n_components: int = 150, random_state: int = 42,
                 preprocessor: TextPreprocessor | None = None):
        self.model = load_sentence_transformer(model_name) if use_transformers else None
        self.backend = "sentence-transformers" if self.model is not None else "tfidf-lsa"
        self.pre = preprocessor or TextPreprocessor()
        self.n_components, self.random_state = n_components, random_state
        self.vectorizer = self.svd = None
        self.doc_embeddings = None
        self.documents: list[str] = []
        self.metadata: list[dict] = []

    # ---------------------------------------------------------------- encode
    def _fit_lsa(self, docs):
        processed = self.pre.preprocess_many(docs)
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_df=0.9, sublinear_tf=True)
        X = self.vectorizer.fit_transform(processed)
        k = max(2, min(self.n_components, X.shape[0] - 1, X.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=self.random_state).fit(X)
        return _l2(self.svd.transform(X))

    def encode(self, texts) -> np.ndarray:
        """L2-normalized embeddings for new texts."""
        texts = list(texts)
        if self.model is not None:
            return np.asarray(self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False))
        if self.vectorizer is None:
            raise RuntimeError("Call encode_documents() first to fit the LSA space.")
        return _l2(self.svd.transform(self.vectorizer.transform(self.pre.preprocess_many(texts))))

    def encode_documents(self, documents, metadata=None) -> np.ndarray:
        """Index a collection. ``metadata`` is an optional list of dicts (id, category, date...)."""
        self.documents = list(documents)
        self.metadata = list(metadata) if metadata is not None else [{"id": i} for i in range(len(self.documents))]
        self.doc_embeddings = (self.encode(self.documents) if self.model is not None
                               else self._fit_lsa(self.documents))
        return self.doc_embeddings

    def _snippet(self, i: int, n: int = 200) -> str:
        return " ".join(self.documents[i].split())[:n]

    # ---------------------------------------------------------------- search
    def semantic_search(self, query_text: str, top_k: int = 5, filters: dict | None = None,
                        min_score: float = 0.0) -> list[dict]:
        """Rank indexed articles by meaning; ``filters`` match metadata, e.g. {"category": "Sports"}."""
        if self.doc_embeddings is None:
            raise RuntimeError("No documents indexed. Call encode_documents() first.")
        scores = self.doc_embeddings @ self.encode([query_text])[0]
        order = np.argsort(scores)[::-1]
        hits = []
        for i in order:
            meta = self.metadata[i]
            if filters and any(meta.get(k) not in (v if isinstance(v, (list, set, tuple)) else [v])
                               for k, v in filters.items()):
                continue
            if scores[i] < min_score:
                break
            hits.append({"index": int(i), "score": round(float(scores[i]), 4), **meta,
                         "snippet": self._snippet(i)})
            if len(hits) >= top_k:
                break
        return hits

    def find_similar_articles(self, query_article: str | int, top_k: int = 5) -> list[dict]:
        """Nearest neighbours of an indexed article (by index) or new text."""
        if isinstance(query_article, int):
            vec = self.doc_embeddings[query_article]
            exclude = query_article
        else:
            vec, exclude = self.encode([query_article])[0], None
        scores = self.doc_embeddings @ vec
        order = [i for i in np.argsort(scores)[::-1] if i != exclude][:top_k]
        return [{"index": int(i), "score": round(float(scores[i]), 4), **self.metadata[i],
                 "snippet": self._snippet(i)} for i in order]

    def find_near_duplicates(self, threshold: float = 0.95) -> list[tuple]:
        """Index pairs whose embedding similarity is at least ``threshold``."""
        S = self.doc_embeddings @ self.doc_embeddings.T
        i, j = np.where(np.triu(S, k=1) >= threshold)
        return [(int(a), int(b), round(float(S[a, b]), 4)) for a, b in zip(i, j)]

    def cluster_similar_content(self, n_clusters: int = 5) -> np.ndarray:
        """K-means story clusters over the indexed embeddings."""
        km = KMeans(n_clusters=n_clusters, n_init=10, random_state=self.random_state)
        return km.fit_predict(self.doc_embeddings)

    # ---------------------------------------------------------- query expansion
    def expand_query(self, query: str, n_terms: int = 5) -> list[str]:
        """Related vocabulary for a query, from the LSA term space (TF-IDF backend)."""
        if self.vectorizer is None:
            return []
        q_terms = self.pre.tokens(query)
        vocab = self.vectorizer.vocabulary_
        ids = [vocab[t] for t in q_terms if t in vocab]
        if not ids:
            return []
        term_vecs = _l2(self.svd.components_.T)
        centroid = term_vecs[ids].mean(axis=0)
        names = self.vectorizer.get_feature_names_out()
        ranked = np.argsort(term_vecs @ centroid)[::-1]
        return [str(names[i]) for i in ranked if names[i] not in q_terms and " " not in names[i]][:n_terms]
