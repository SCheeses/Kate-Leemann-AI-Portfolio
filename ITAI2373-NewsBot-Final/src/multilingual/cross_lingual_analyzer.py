"""Cross-lingual comparison and cultural context (Module C).

Pipeline: detect language -> translate to English -> run the English analyzers
(classification, sentiment, entities) -> compare across languages.
Entity names are mostly preserved across translation, so entity overlap gives
a translation-robust view of *who* each language's coverage focuses on.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

import pandas as pd

from src.multilingual.language_detector import LanguageDetector
from src.multilingual.translator import Translator

# Lightweight cultural-context cues: region-specific institutions, currencies,
# and conventions that signal a regional perspective. Illustrative, not exhaustive.
CULTURAL_MARKERS = {
    "es": {"currency": ["euro", "peso", "€"], "institutions": ["Congreso", "Moncloa", "La Liga", "BOE"],
           "conventions": ["dd/mm dates", "comma decimal separator"]},
    "fr": {"currency": ["euro", "€"], "institutions": ["Élysée", "Assemblée nationale", "Ligue 1", "Matignon"],
           "conventions": ["dd/mm dates", "space thousands separator"]},
    "de": {"currency": ["euro", "€"], "institutions": ["Bundestag", "Bundesliga", "Kanzleramt", "DAX"],
           "conventions": ["dd.mm dates", "comma decimal separator"]},
    "en": {"currency": ["pound", "£", "dollar", "$"], "institutions": ["Parliament", "Downing Street",
                                                                      "Premier League", "FTSE", "Congress"],
           "conventions": ["mixed date formats"]},
}


class CrossLingualAnalyzer:
    def __init__(self, translator: Translator | None = None, detector: LanguageDetector | None = None,
                 classifier=None, sentiment=None, entity_mapper=None):
        self.detector = detector or LanguageDetector()
        self.translator = translator or Translator(detector=self.detector)
        self.classifier, self.sentiment, self.entities = classifier, sentiment, entity_mapper

    def analyze_article(self, text: str) -> dict:
        """Detect, translate, and analyze one article in any supported language."""
        det = self.detector.detect_language(text)
        tr = self.translator.translate_text(text, "en", det["language"] if det["reliable"] else None)
        english = tr["translation"]
        out = {"language": det, "translation_method": tr["method"], "english_text": english,
               "cultural_context": self.extract_cultural_context(text, det["language"])}
        # Analyses are only meaningful on real English text, not on a glossary gist.
        if tr["method"] in {"marian-mt", "none (already target language)"}:
            if self.classifier is not None:
                try:
                    out["category"] = self.classifier.predict_with_confidence(english).category
                except ValueError as exc:
                    out["category"] = f"unavailable ({exc})"
            if self.sentiment is not None:
                out["sentiment"] = self.sentiment.analyze_sentiment(english)["compound"]
        if self.entities is not None:
            # Entities are extracted from the original text: names survive language boundaries.
            out["entities"] = sorted({e["text"] for e in self.entities.extract_entities(text)
                                      if e["label"] in {"PERSON", "ORG", "GPE", "LOC"}})
        return out

    def analyze_cross_lingual(self, articles_by_language: dict) -> dict:
        """Compare coverage given ``{'en': [texts], 'es': [texts], ...}``."""
        per_lang, rows = {}, []
        for lang, texts in articles_by_language.items():
            analyses = [self.analyze_article(t) for t in texts]
            ents = Counter(e for a in analyses for e in a.get("entities", []))
            sents = [a["sentiment"] for a in analyses if isinstance(a.get("sentiment"), float)]
            per_lang[lang] = {"articles": len(texts), "top_entities": ents.most_common(10),
                              "mean_sentiment": round(sum(sents) / len(sents), 4) if sents else None,
                              "categories": Counter(a.get("category") for a in analyses if a.get("category"))}
            for a in analyses:
                rows.append({"language": lang, "detected": a["language"]["language"],
                             "confidence": a["language"]["confidence"], "method": a["translation_method"],
                             "category": a.get("category"), "sentiment": a.get("sentiment"),
                             "n_entities": len(a.get("entities", []))})
        langs = list(per_lang)
        overlap = {}
        for i, a in enumerate(langs):
            for b in langs[i + 1:]:
                ea = {e for e, _ in per_lang[a]["top_entities"]}
                eb = {e for e, _ in per_lang[b]["top_entities"]}
                overlap[f"{a}-{b}"] = {"shared": sorted(ea & eb), "only_" + a: sorted(ea - eb),
                                       "only_" + b: sorted(eb - ea),
                                       "jaccard": round(len(ea & eb) / max(len(ea | eb), 1), 3)}
        return {"per_language": per_lang, "entity_overlap": overlap, "table": pd.DataFrame(rows)}

    @staticmethod
    def extract_cultural_context(text: str, language: str) -> dict:
        """Regional institutions, currencies, and date conventions found in the text."""
        markers = CULTURAL_MARKERS.get(language, {})
        found = defaultdict(list)
        for kind in ("currency", "institutions"):
            for m in markers.get(kind, []):
                if re.search(re.escape(m), text, flags=re.IGNORECASE):
                    found[kind].append(m)
        dates = re.findall(r"\b\d{1,2}[./]\d{1,2}[./]\d{2,4}\b", text)
        return {"markers_found": dict(found), "date_strings": dates,
                "conventions": markers.get("conventions", []),
                "note": "Heuristic cues for analyst review; not a model of cultural meaning."}
