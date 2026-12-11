"""Natural-language responses for each intent (Module D).

Template-based by design: responses only state what the analysis returned,
which keeps the bot from inventing facts. Every response ends with a
suggested next question to support interactive exploration.
"""
from __future__ import annotations

HELP_TEXT = (
    "I can help you explore the news collection. Try:\n"
    "- \"Show me positive tech news\"\n"
    "- \"Summarize articles about the budget\"\n"
    "- \"Compare Apple and Microsoft coverage\"\n"
    "- \"How are Blair and Brown connected?\"\n"
    "- \"What topics appear in business news?\"\n"
    "- \"Translate: El gobierno anunció nuevas medidas\"\n"
    "Follow-ups like \"what about sports?\" or \"only negative ones\" keep the previous context."
)


def _fmt_filters(slots: dict) -> str:
    parts = []
    if slots.get("sentiment"):
        parts.append(slots["sentiment"])
    if slots.get("categories"):
        parts.append("/".join(slots["categories"]))
    desc = " ".join(parts) + " articles" if parts else "articles"
    if slots.get("topic"):
        desc += f" about '{slots['topic']}'"
    if slots.get("timeframe"):
        desc += f" from {slots['timeframe']}"
    return desc


class ResponseGenerator:
    def generate_response(self, intent: str, results: dict, slots: dict) -> str:
        """Render the results of an intent as a user-facing message."""
        handler = getattr(self, f"_r_{intent}", None)
        if results.get("error"):
            return f"Sorry, I couldn't complete that: {results['error']}"
        return handler(results, slots) if handler else HELP_TEXT

    # One small method per intent keeps the wording easy to review and edit.
    def _r_help(self, results, slots):
        return HELP_TEXT

    def _r_search(self, r, slots):
        hits = r.get("articles", [])
        if not hits:
            return f"I found no {_fmt_filters(slots)}. Try removing a filter or using broader terms."
        lines = [f"I found {r.get('total_matches', len(hits))} {_fmt_filters(slots)}. Top results:"]
        for i, h in enumerate(hits, 1):
            tone = f", tone {h['sentiment']:+.2f}" if isinstance(h.get("sentiment"), (int, float)) else ""
            lines.append(f"{i}. [{h.get('category', '?')}{tone}] {h.get('headline', h.get('snippet', ''))[:110]}")
        if r.get("expanded_terms"):
            lines.append(f"(Search also used related terms: {', '.join(r['expanded_terms'])})")
        lines.append("Ask me to summarize these, or narrow them down (e.g. \"only negative ones\").")
        return "\n".join(lines)

    def _r_summarize(self, r, slots):
        if not r.get("summary"):
            return f"There were no {_fmt_filters(slots)} to summarize."
        return (f"Summary of {r.get('n_articles', 0)} {_fmt_filters(slots)}:\n{r['summary']}\n"
                "Want the sentiment of this coverage or the entities involved?")

    def _r_sentiment(self, r, slots):
        if "by_category" in r:
            rows = "; ".join(f"{c}: {v:+.2f}" for c, v in r["by_category"].items())
            return (f"Average tone (VADER compound, -1 to +1) by category: {rows}. "
                    f"Based on {r.get('n_articles', 0)} articles. Tone measures wording, not the events themselves.")
        return (f"Coverage of {_fmt_filters(slots)} is {r.get('label', 'neutral')} overall "
                f"(mean {r.get('mean', 0):+.2f} across {r.get('n_articles', 0)} articles; "
                f"{r.get('share_positive', 0):.0%} positive, {r.get('share_negative', 0):.0%} negative).")

    def _r_classify(self, r, slots):
        p = r["prediction"]
        alt = ", ".join(f"{c} {v:.0%}" for c, v in p["alternatives"])
        msg = f"This reads as {p['category']} ({p['confidence']:.0%} confidence; alternatives: {alt})."
        if p.get("explanation"):
            msg += f" Key terms: {', '.join(t for t, _ in p['explanation'][:5])}."
        if p.get("needs_review"):
            msg += " Confidence is low, so a person should review this one."
        return msg

    def _r_compare(self, r, slots):
        rows = r.get("comparison", [])
        if len(rows) < 2:
            return "I need two things to compare, e.g. \"compare Apple and Microsoft coverage\"."
        lines = ["Comparison:"]
        for row in rows:
            tone = f"{row['mean_sentiment']:+.2f}" if row["mean_sentiment"] is not None else "n/a"
            cats = ", ".join(f"{c} ({n})" for c, n in row["top_categories"]) or "n/a"
            lines.append(f"- {row['subject']}: {row['articles']} articles, mean tone {tone}, mostly {cats}")
        return "\n".join(lines)

    def _r_relationship(self, r, slots):
        c = r.get("connection", {})
        if not c.get("connected"):
            return f"I found no connection in this collection ({c.get('reason', 'no shared path')})."
        a, b = r["pair"]
        parts = [f"{a} and {b} are connected."]
        if c.get("direct"):
            parts.append(f"They are mentioned together in {c.get('co_mentions', 0)} articles.")
            if c.get("relations"):
                parts.append("Extracted relations: " + ", ".join(c["relations"]) + ".")
        if c.get("shared_neighbours"):
            parts.append("Both are linked to " + ", ".join(c["shared_neighbours"][:5]) + ".")
        if c.get("paths") and not c.get("direct"):
            parts.append("Shortest link: " + " -> ".join(c["paths"][0]) + ".")
        parts.append("Co-mention shows association in coverage, not a confirmed real-world relationship.")
        return " ".join(parts)

    def _r_topics(self, r, slots):
        lines = [f"Main themes in {_fmt_filters(slots)}:"]
        for t in r.get("topics", []):
            lines.append(f"- {t['label']} ({t['share']:.0%} of articles): {t['words']}")
        return "\n".join(lines)

    def _r_trends(self, r, slots):
        if r.get("note"):
            return r["note"]
        lines = [f"Sentiment by period for {_fmt_filters(slots)}:"]
        lines += [f"- {p}: {m:+.2f}" for p, m in r.get("timeline", [])]
        if r.get("anomalies"):
            lines.append("Unusual periods: " + ", ".join(r["anomalies"]))
        return "\n".join(lines)

    def _r_translate(self, r, slots):
        t = r["translation"]
        msg = (f"Detected {t['source_language']} (confidence {t['detection_confidence']:.0%}). "
               f"Translation ({t['method']}):\n{t['translation']}")
        if t.get("quality", {}).get("warning"):
            msg += f"\nNote: {t['quality']['warning']}"
        return msg

    def _r_entities(self, r, slots):
        rows = r.get("entities", [])
        if not rows:
            return f"No entities found for {_fmt_filters(slots)}."
        return (f"Most mentioned in {_fmt_filters(slots)}: "
                + ", ".join(f"{e} ({l}, {n} articles)" for e, l, n in rows) + ".")
