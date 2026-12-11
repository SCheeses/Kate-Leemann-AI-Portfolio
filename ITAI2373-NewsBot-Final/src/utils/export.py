"""Export analysis results as JSON, CSV, or a Markdown report."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    if isinstance(o, pd.DataFrame):
        return o.to_dict(orient="records")
    if hasattr(o, "to_dict"):
        return o.to_dict()
    return str(o)


def to_json(obj, path=None, indent=2) -> str:
    text = json.dumps(obj, default=_default, indent=indent, ensure_ascii=False)
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text, encoding="utf-8")
    return text


def analysis_to_markdown(analysis: dict, title: str = "NewsBot 2.0 Article Report") -> str:
    """Readable single-article report from ``NewsBot2System.analyze_article`` output."""
    c, s = analysis.get("classification", {}), analysis.get("sentiment", {})
    lines = [f"# {title}", f"_Generated {datetime.now():%Y-%m-%d %H:%M}_", ""]
    lang = analysis.get("language", {})
    if lang:
        lines.append(f"**Language:** {lang.get('name')} (confidence {lang.get('confidence', 0):.0%})")
    if c:
        lines.append(f"**Category:** {c.get('category')} ({c.get('confidence', 0):.0%})"
                     + (f"; secondary: {c['secondary_category']}" if c.get("secondary_category") else "")
                     + ("  \n⚠️ Low confidence: route to human review." if c.get("needs_review") else ""))
        if c.get("explanation"):
            lines.append("**Key terms:** " + ", ".join(t for t, _ in c["explanation"]))
    if s:
        lines.append(f"**Tone:** {s.get('label')} (compound {s.get('compound', 0):+.2f})")
    summ = analysis.get("summary", {})
    if summ:
        lines += ["", "## Summary", summ.get("summary", ""), f"_Method: {summ.get('method')}_"]
    ents = analysis.get("entities", [])
    if ents:
        lines += ["", "## Entities", ", ".join(sorted({f"{e['text']} ({e['label']})" for e in ents}))]
    rels = analysis.get("relationships", [])
    if rels:
        lines += ["", "## Candidate relationships"] + [f"- {r['source']} — {r['relation']} — {r['target']}"
                                                       for r in rels[:10]]
    topics = analysis.get("topics", [])
    if topics:
        lines += ["", "## Topics"] + [f"- {t['label']} ({t['weight']:.0%})" for t in topics]
    enh = analysis.get("enhancements", {})
    if enh.get("related_articles"):
        lines += ["", "## Related coverage"] + [f"- {h.get('snippet', '')[:100]}…" for h in enh["related_articles"]]
    if analysis.get("errors"):
        lines += ["", "## Components that failed", *[f"- {k}: {v}" for k, v in analysis["errors"].items()]]
    return "\n".join(lines)


def save_report(analysis: dict, path, fmt: str = "md") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "json":
        to_json(analysis, path)
    else:
        path.write_text(analysis_to_markdown(analysis), encoding="utf-8")
    return path


def frame_to_csv(df: pd.DataFrame, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path
