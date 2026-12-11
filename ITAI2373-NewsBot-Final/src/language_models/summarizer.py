"""Intelligent summarization (Module B).

* Extractive (always available): TextRank over TF-IDF sentence similarity,
  with a position prior because news puts key facts first.
* Abstractive (optional): DistilBART-CNN via Hugging Face when installed.
* Multi-document summaries cluster redundant sentences so each fact appears once.
* ``assess_summary_quality`` computes ROUGE-1/2/L (self-implemented),
  compression ratio, and entity/number preservation as a factual-consistency proxy.
"""
from __future__ import annotations

import re
from collections import Counter

import networkx as nx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.data_processing.text_preprocessor import split_sentences
from src.utils.deps import load_hf_pipeline

LENGTHS = {"brief": 1, "balanced": 3, "detailed": 5}


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _ngrams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def _lcs(a, b) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_scores(reference: str, candidate: str) -> dict:
    """ROUGE-1, ROUGE-2 and ROUGE-L F1 (recall-oriented n-gram overlap)."""
    ref, cand = _tokens(reference), _tokens(candidate)
    out = {}
    for n in (1, 2):
        r, c = _ngrams(ref, n), _ngrams(cand, n)
        overlap = sum((r & c).values())
        p = overlap / max(sum(c.values()), 1)
        rec = overlap / max(sum(r.values()), 1)
        out[f"rouge{n}"] = round(2 * p * rec / (p + rec), 4) if p + rec else 0.0
    lcs = _lcs(ref[:400], cand[:400])  # cap length: LCS is O(n*m)
    p, rec = lcs / max(len(cand[:400]), 1), lcs / max(len(ref[:400]), 1)
    out["rougeL"] = round(2 * p * rec / (p + rec), 4) if p + rec else 0.0
    return out


class IntelligentSummarizer:
    def __init__(self, model_name: str = "sshleifer/distilbart-cnn-12-6", use_transformers: bool = True,
                 position_weight: float = 0.3):
        self.abstractive = load_hf_pipeline("summarization", model_name) if use_transformers else None
        self.position_weight = position_weight

    @property
    def backend(self) -> str:
        return "abstractive+extractive" if self.abstractive is not None else "extractive"

    # -------------------------------------------------------------- extractive
    def _rank_sentences(self, sentences: list[str]) -> np.ndarray:
        if len(sentences) == 1:
            return np.array([1.0])
        tfidf = TfidfVectorizer(stop_words="english").fit_transform(sentences)
        sim = cosine_similarity(tfidf)
        np.fill_diagonal(sim, 0)
        try:
            pr = nx.pagerank(nx.from_numpy_array(sim), max_iter=200)
            scores = np.array([pr[i] for i in range(len(sentences))])
        except nx.PowerIterationFailedConvergence:
            scores = sim.sum(axis=1)
        scores = scores / (scores.max() or 1)
        position = 1 / (1 + np.arange(len(sentences)))  # lead bias
        return (1 - self.position_weight) * scores + self.position_weight * position

    def extractive_summary(self, text: str, n_sentences: int = 3) -> str:
        """TextRank + lead-position sentence selection, in original order."""
        sentences = [s for s in split_sentences(text) if len(s.split()) >= 4]
        # Drop a headline line that the next sentence simply repeats and extends.
        sentences = [s for i, s in enumerate(sentences)
                     if not (i + 1 < len(sentences) and sentences[i + 1].startswith(s.rstrip(".")))]
        if not sentences:
            return text.strip()[:300]
        if len(sentences) <= n_sentences:
            return " ".join(sentences)
        scores = self._rank_sentences(sentences)
        keep = sorted(np.argsort(scores)[::-1][:n_sentences])
        return " ".join(sentences[i] for i in keep)

    def summarize_article(self, article_text: str, summary_type: str = "balanced",
                          method: str = "auto") -> dict:
        """Return ``{'summary', 'method', 'quality'}``. ``method``: auto | extractive | abstractive."""
        if not isinstance(article_text, str) or len(article_text.split()) < 5:
            raise ValueError("Article is too short to summarize.")
        n = LENGTHS.get(summary_type, 3)
        use_abs = method == "abstractive" or (method == "auto" and self.abstractive is not None)
        if use_abs and self.abstractive is not None:
            max_len = {1: 40, 3: 90, 5: 150}[n]
            out = self.abstractive(article_text[:3500], max_length=max_len, min_length=max_len // 3,
                                   do_sample=False, truncation=True)
            summary, used = out[0]["summary_text"].strip(), "abstractive"
        else:
            summary, used = self.extractive_summary(article_text, n), "extractive"
        return {"summary": summary, "method": used, "quality": self.assess_summary_quality(article_text, summary)}

    # ------------------------------------------------------------ multi-doc
    def summarize_multiple_articles(self, articles, n_sentences: int = 5, focus_topic: str | None = None,
                                    redundancy_threshold: float = 0.5) -> str:
        """Pick high-ranking sentences across articles, skipping near-duplicates (MMR-style)."""
        pool = []
        for doc_id, text in enumerate(articles):
            for pos, s in enumerate(split_sentences(text)):
                if len(s.split()) >= 5:
                    pool.append((doc_id, pos, s))
        if not pool:
            return ""
        sentences = [s for _, _, s in pool]
        vec = TfidfVectorizer(stop_words="english").fit(sentences + ([focus_topic] if focus_topic else []))
        S = vec.transform(sentences)
        centrality = cosine_similarity(S).mean(axis=1)
        lead = np.array([1 / (1 + p) for _, p, _ in pool])
        score = 0.6 * centrality / (centrality.max() or 1) + 0.4 * lead
        if focus_topic:
            rel = cosine_similarity(S, vec.transform([focus_topic])).ravel()
            score = 0.5 * score + 0.5 * rel / (rel.max() or 1)
        chosen = []
        for i in np.argsort(score)[::-1]:
            if all(cosine_similarity(S[i], S[j])[0, 0] < redundancy_threshold for j in chosen):
                chosen.append(i)
            if len(chosen) >= n_sentences:
                break
        chosen.sort(key=lambda i: (pool[i][0], pool[i][1]))
        return " ".join(sentences[i] for i in chosen)

    # ------------------------------------------------------------- headlines
    def generate_headlines(self, article_text: str) -> dict:
        """Template headlines from the lead sentence and key terms (no generation model needed)."""
        sentences = split_sentences(article_text)
        lead = sentences[0] if sentences else article_text
        lead = re.sub(r"\s+", " ", lead).strip().rstrip(".")
        words = lead.split()
        informative = " ".join(words[:12]) + ("..." if len(words) > 12 else "")
        terms = [t for t, _ in Counter(w for w in _tokens(article_text) if len(w) > 4).most_common(3)]
        return {"informative": informative,
                "keyword": ": ".join([" ".join(t.title() for t in terms[:2]), " ".join(words[:8])]) if terms else informative,
                "social": f"{' '.join(words[:10])} - here is what we know" if words else ""}

    # --------------------------------------------------------------- quality
    @staticmethod
    def assess_summary_quality(original_text: str, summary: str) -> dict:
        """Compression, ROUGE vs. the lead-3 baseline, and factual-preservation proxies."""
        sentences = split_sentences(original_text)
        lead3 = " ".join(sentences[:3])
        numbers_sum = set(re.findall(r"\d[\d,.]*", summary))
        numbers_src = set(re.findall(r"\d[\d,.]*", original_text))
        caps = lambda t: set(re.findall(r"\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)*", t))
        names_sum = caps(summary)
        return {
            "compression_ratio": round(len(summary.split()) / max(len(original_text.split()), 1), 3),
            "rouge_vs_lead3": rouge_scores(lead3, summary),
            # Every number / name in the summary should appear in the source.
            "unsupported_numbers": sorted(numbers_sum - numbers_src),
            "name_support_rate": round(len(names_sum & caps(original_text)) / max(len(names_sum), 1), 3),
        }
