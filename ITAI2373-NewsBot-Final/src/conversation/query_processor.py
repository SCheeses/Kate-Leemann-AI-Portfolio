"""Query execution and conversation state (Module D).

``QueryProcessor.process(query)`` = parse intent and slots -> merge with
conversation context for follow-ups -> run the matching NewsBot component ->
generate a templated response. State is kept per ``ConversationContext`` so
multiple users/sessions do not share history.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

import pandas as pd

from src.conversation.intent_classifier import IntentClassifier, ParsedQuery
from src.conversation.response_generator import ResponseGenerator

# Intents whose filters carry over to a short follow-up question.
CARRY_OVER = {"search", "summarize", "sentiment", "topics", "entities", "trends"}


@dataclass
class ConversationContext:
    history: list = field(default_factory=list)  # (query, intent, slots)
    last_intent: str | None = None
    last_slots: dict = field(default_factory=dict)
    last_result_ids: list = field(default_factory=list)
    max_turns: int = 10

    def update(self, parsed: ParsedQuery, result_ids=None):
        self.history.append((parsed.text, parsed.intent, dict(parsed.slots)))
        self.history = self.history[-self.max_turns:]
        self.last_intent, self.last_slots = parsed.intent, dict(parsed.slots)
        if result_ids is not None:
            self.last_result_ids = list(result_ids)


class QueryProcessor:
    def __init__(self, newsbot, intent_classifier: IntentClassifier | None = None,
                 response_generator: ResponseGenerator | None = None, max_results: int = 5):
        self.bot = newsbot
        self.intents = intent_classifier or IntentClassifier()
        self.responder = response_generator or ResponseGenerator()
        self.max_results = max_results
        self.context = ConversationContext()

    # ------------------------------------------------------------- context
    def _resolve(self, parsed: ParsedQuery, ctx: ConversationContext) -> ParsedQuery:
        """Merge a follow-up's slots onto the previous turn's slots."""
        if not parsed.is_follow_up or ctx.last_intent not in CARRY_OVER:
            return parsed
        # A vague follow-up ("what about sports?") keeps the previous task.
        # Short slot-only follow-ups ("only negative ones") also keep it, unless
        # a high-precision rule fired (e.g. "summarize those").
        short = len(parsed.text.split()) <= 4 and parsed.confidence < 0.99
        if parsed.intent in {"search", "help"} or parsed.confidence < 0.5 or short:
            parsed.intent = ctx.last_intent
        # New slots replace old ones of the same kind ("what about sports?"
        # swaps the category); everything else carries over.
        merged = dict(ctx.last_slots)
        merged.update(parsed.slots)
        parsed.slots = merged
        return parsed

    def process(self, user_query: str, context: ConversationContext | None = None) -> dict:
        """Parse, resolve follow-ups, execute, and respond. Returns intent, slots, results, response."""
        ctx = context or self.context
        if not isinstance(user_query, str) or not user_query.strip():
            return {"intent": "help", "response": self.responder.generate_response("help", {}, {})}
        parsed = self._resolve(self.intents.parse(user_query), ctx)
        try:
            results = getattr(self, f"_do_{parsed.intent}", self._do_help)(parsed)
        except Exception as exc:  # keep the conversation alive; report the problem
            results = {"error": str(exc)}
        ctx.update(parsed, results.get("ids"))
        return {"intent": parsed.intent, "confidence": parsed.confidence, "slots": parsed.slots,
                "follow_up": parsed.is_follow_up, "results": results,
                "response": self.responder.generate_response(parsed.intent, results, parsed.slots)}

    process_query = process

    # ------------------------------------------------------------- helpers
    @property
    def corpus(self) -> pd.DataFrame:
        if self.bot.corpus is None:
            raise RuntimeError("No article collection is loaded. Call newsbot.index_corpus(df) first.")
        return self.bot.corpus

    def _filter(self, slots: dict, df: pd.DataFrame | None = None) -> pd.DataFrame:
        df = self.corpus if df is None else df
        if slots.get("categories"):
            df = df[df["category"].isin(slots["categories"])]
        if slots.get("sentiment") and "sentiment" in df:
            thr = 0.05
            df = df[df["sentiment"] >= thr] if slots["sentiment"] == "positive" else df[df["sentiment"] <= -thr]
        if slots.get("timeframe_days") and "date" in df and df["date"].notna().any():
            dates = pd.to_datetime(df["date"], errors="coerce")
            df = df[dates >= dates.max() - pd.Timedelta(days=slots["timeframe_days"])]
        if slots.get("entities") and "entities" in df:
            wanted = [e.lower() for e in slots["entities"]]
            mask = df["content"].str.lower().apply(lambda t: all(w in t for w in wanted))
            df = df[mask]
        return df

    def _ranked(self, parsed: ParsedQuery, df: pd.DataFrame, k: int) -> tuple[pd.DataFrame, list]:
        topic = parsed.slots.get("topic")
        if topic and self.bot.search is not None and len(df):
            hits = self.bot.search.semantic_search(topic, top_k=len(self.corpus))
            order = [h["index"] for h in hits if h["index"] in set(df.index)]
            expanded = self.bot.search.expand_query(topic, 4)
            return df.loc[order[:k]], expanded
        return df.head(k), []

    @staticmethod
    def _headline(text: str) -> str:
        return re.split(r"\n|(?<=[.!?])\s", text.strip(), maxsplit=1)[0]

    # ------------------------------------------------------------- intents
    def _do_help(self, parsed):
        return {}

    def _do_search(self, parsed):
        df = self._filter(parsed.slots)
        k = parsed.slots.get("limit", self.max_results)
        top, expanded = self._ranked(parsed, df, k)
        arts = [{"id": int(i), "category": r["category"], "sentiment": r.get("sentiment"),
                 "headline": self._headline(r["content"])} for i, r in top.iterrows()]
        return {"articles": arts, "total_matches": len(df), "ids": list(top.index), "expanded_terms": expanded}

    def _do_summarize(self, parsed):
        df = self._filter(parsed.slots)
        top, _ = self._ranked(parsed, df, 5)
        if not len(top):
            return {"summary": "", "n_articles": 0}
        summary = self.bot.summarizer.summarize_multiple_articles(top["content"].tolist(), 4,
                                                                  focus_topic=parsed.slots.get("topic"))
        return {"summary": summary, "n_articles": len(top), "ids": list(top.index)}

    def _do_sentiment(self, parsed):
        df = self._filter({k: v for k, v in parsed.slots.items() if k != "sentiment"})
        if parsed.slots.get("topic") and not parsed.slots.get("categories"):
            df, _ = self._ranked(parsed, df, 25)
        if not parsed.slots.get("categories") and not parsed.slots.get("topic") and not parsed.slots.get("entities"):
            by = df.groupby("category")["sentiment"].mean().sort_values(ascending=False).round(3)
            return {"by_category": by.to_dict(), "n_articles": len(df)}
        s = df["sentiment"].dropna()
        mean = float(s.mean()) if len(s) else 0.0
        return {"mean": mean, "label": "positive" if mean >= 0.05 else "negative" if mean <= -0.05 else "neutral",
                "share_positive": float((s >= 0.05).mean()) if len(s) else 0,
                "share_negative": float((s <= -0.05).mean()) if len(s) else 0, "n_articles": len(s)}

    def _do_classify(self, parsed):
        text = re.sub(r"^.*?(classify|categori[sz]e|category)[^:]*:?", "", parsed.text, flags=re.IGNORECASE).strip()
        if len(text.split()) < 5:
            raise ValueError("Paste the article after your question, e.g. 'Classify: <article text>'.")
        return {"prediction": self.bot.classifier.predict_with_confidence(text).to_dict()}

    def _do_compare(self, parsed):
        subjects = parsed.slots.get("entities") or parsed.slots.get("categories") or []
        if len(subjects) < 2:
            m = re.search(r"compare\s+(.+?)\s+(?:and|vs\.?|versus|with)\s+(.+?)(?:\s+coverage|\?|$)",
                          parsed.text, flags=re.IGNORECASE)
            subjects = [m.group(1), m.group(2)] if m else subjects
        rows = []
        for subj in subjects[:4]:
            if subj in set(self.corpus["category"]):
                df = self.corpus[self.corpus["category"] == subj]
            else:
                df = self.corpus[self.corpus["content"].str.contains(re.escape(subj), case=False, na=False)]
            rows.append({"subject": subj, "articles": len(df),
                         "mean_sentiment": round(float(df["sentiment"].mean()), 3) if len(df) else None,
                         "top_categories": Counter(df["category"]).most_common(2)})
        return {"comparison": rows}

    def _do_relationship(self, parsed):
        names = parsed.slots.get("entities", [])
        if len(names) == 1 and " and " in names[0]:
            names = names[0].split(" and ")
        if len(names) < 2:
            raise ValueError("Name two people, organizations, or places, e.g. 'How are Blair and Brown connected?'")
        return {"pair": names[:2], "connection": self.bot.entities.find_entity_connections(names[0], names[1])}

    def _do_topics(self, parsed):
        tm = self.bot.topics
        df = self._filter(parsed.slots)
        if tm is None or tm.model is None or "topic" not in df:
            raise ValueError("Topic model not trained.")
        shares = df["topic"].value_counts(normalize=True).head(5)
        return {"topics": [{"label": tm.labels_[int(t)], "share": float(s),
                            "words": ", ".join(tm.get_topic_words(int(t), 6))} for t, s in shares.items()]}

    def _do_trends(self, parsed):
        df = self._filter(parsed.slots)
        if "date" not in df or df["date"].isna().all():
            return {"note": "This collection has no publication dates, so I can't show trends over time. "
                            "Load a dated source (see docs/user_guide.md) to enable this."}
        tl = self.bot.sentiment.track_sentiment_over_time(df["content"], df["date"], freq="W")
        an = self.bot.sentiment.detect_sentiment_anomalies(tl)
        return {"timeline": [(str(p), float(m)) for p, m in zip(tl["period"], tl["mean"])],
                "anomalies": [str(p) for p, a in zip(an["period"], an["anomaly"]) if a]}

    def _do_translate(self, parsed):
        text = re.sub(r"^.*?translat\w*(\s+(this|to|into)\s+\w+)?\s*:?", "", parsed.text, flags=re.IGNORECASE).strip()
        target = "en"
        m = re.search(r"\b(?:to|into)\s+(english|spanish|french|german|italian|portuguese)\b", parsed.text, re.I)
        if m:
            target = {"english": "en", "spanish": "es", "french": "fr", "german": "de",
                      "italian": "it", "portuguese": "pt"}[m.group(1).lower()]
        if not text:
            raise ValueError("Add the text after a colon, e.g. 'Translate: <text>'.")
        return {"translation": self.bot.translator.translate_text(text, target)}

    def _do_entities(self, parsed):
        df = self._filter(parsed.slots)
        if "entity_list" not in df:
            raise ValueError("Entities have not been extracted for this collection.")
        counts = Counter(e for ents in df["entity_list"] for e in set(map(tuple, ents)))
        wanted = None
        q = parsed.text.lower()
        if re.search(r"\b(who|people|person)\b", q):
            wanted = {"PERSON"}
        elif re.search(r"\b(compan|organi[sz]ation)", q):
            wanted = {"ORG"}
        elif re.search(r"\b(countr|place|cit(y|ies)|where)\b", q):
            wanted = {"GPE", "LOC"}
        rows = [(name, label, n) for (name, label), n in counts.most_common(200)
                if wanted is None or label in wanted][:8]
        return {"entities": rows}
