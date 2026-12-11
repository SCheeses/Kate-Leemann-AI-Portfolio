"""Content enhancement and insight generation (Module B).

Grounded generation only: every enhancement is derived from the indexed
article collection (related coverage, entity background from other articles,
statistical context), never from an LLM's unchecked memory. This keeps
outputs traceable, which matters for news.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import pandas as pd


class ContentEnhancer:
    def __init__(self, search_engine=None, entity_mapper=None, summarizer=None):
        self.search = search_engine
        self.entities = entity_mapper
        self.summarizer = summarizer

    def enhance_article(self, article_text: str, corpus_stats: dict | None = None, top_k: int = 3) -> dict:
        """Add related coverage, entity background, and length/sentiment context."""
        out = {"related_articles": [], "entity_background": {}, "context": {}}
        if self.search is not None and self.search.doc_embeddings is not None:
            out["related_articles"] = [h for h in self.search.find_similar_articles(article_text, top_k + 1)
                                       if h["score"] < 0.999][:top_k]
        if self.entities is not None and self.entities.graph.number_of_nodes():
            G = self.entities.graph
            for ent in self.entities.extract_entities(article_text):
                name = ent["text"]
                if name in G and name not in out["entity_background"]:
                    neighbours = sorted(G[name].items(), key=lambda kv: -kv[1]["weight"])[:5]
                    out["entity_background"][name] = {
                        "type": G.nodes[name]["label"],
                        "articles_mentioning": len(G.nodes[name]["articles"]),
                        "frequently_mentioned_with": [n for n, _ in neighbours]}
        if corpus_stats:
            words = len(article_text.split())
            out["context"]["length_percentile"] = round(
                float((np.asarray(corpus_stats.get("word_counts", [words])) < words).mean() * 100), 1)
        return out

    def generate_insights(self, df: pd.DataFrame, text_col="content", category_col="category",
                          sentiment_col="sentiment", entity_col="entities", topic_col="topic_label") -> list[str]:
        """Plain-language findings from an analyzed article table (one row per article)."""
        insights = []
        n = len(df)
        if n == 0:
            return ["No articles to analyze."]
        if category_col in df:
            counts = df[category_col].value_counts()
            insights.append(f"{counts.index[0]} is the most covered category ({counts.iloc[0]} of {n} articles, "
                            f"{counts.iloc[0] / n:.0%}).")
        if sentiment_col in df and category_col in df:
            by_cat = df.groupby(category_col)[sentiment_col].mean().sort_values()
            insights.append(f"Coverage tone is most positive in {by_cat.index[-1]} (mean {by_cat.iloc[-1]:+.2f}) "
                            f"and most negative in {by_cat.index[0]} (mean {by_cat.iloc[0]:+.2f}).")
        if entity_col in df:
            ents = Counter(e for row in df[entity_col] for e in set(row or []))
            if ents:
                top = ", ".join(f"{e} ({c})" for e, c in ents.most_common(5))
                insights.append(f"Most frequently mentioned entities (articles): {top}.")
        if topic_col in df:
            t = df[topic_col].value_counts()
            insights.append(f"Dominant discovered theme: '{t.index[0]}' in {t.iloc[0] / n:.0%} of articles.")
        if sentiment_col in df and entity_col in df:
            ent_sent = defaultdict(list)
            for ents, s in zip(df[entity_col], df[sentiment_col]):
                for e in set(ents or []):
                    ent_sent[e].append(s)
            frequent = {e: np.mean(v) for e, v in ent_sent.items() if len(v) >= 3}
            if frequent:
                lo = min(frequent, key=frequent.get)
                hi = max(frequent, key=frequent.get)
                insights.append(f"Among frequent entities, {hi} appears in the most positive coverage "
                                f"({frequent[hi]:+.2f}) and {lo} in the most negative ({frequent[lo]:+.2f}). "
                                "Co-occurrence with tone is not evidence of cause.")
        return insights

    @staticmethod
    def detect_information_gaps(df: pd.DataFrame, topic_keyword: str, text_col="content",
                                category_col="category") -> dict:
        """Which categories rarely mention a topic, and which entity types are absent."""
        mask = df[text_col].str.contains(topic_keyword, case=False, na=False)
        share = df.assign(hit=mask).groupby(category_col)["hit"].mean().sort_values()
        return {"articles_mentioning": int(mask.sum()),
                "share_by_category": share.round(3).to_dict(),
                "underreported_in": [c for c, s in share.items() if s < share.mean() / 2]}
