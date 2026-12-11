"""Translation with quality assessment (Module C).

Backend order:
1. Helsinki-NLP MarianMT models via Hugging Face (offline after first download).
2. A small news glossary that produces a *keyword gist* only. Its output is
   explicitly marked ``method='glossary-gist'`` and must not be presented as a
   real translation.

Quality: when a reverse model is available, round-trip (back-translation)
similarity is reported; length ratio and untranslated-token share are always
reported. These are proxies, not human quality ratings.
"""
from __future__ import annotations

import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.data_processing.text_preprocessor import split_sentences
from src.multilingual.language_detector import LanguageDetector
from src.utils.deps import load_hf_pipeline

GLOSSARY = {
    "es": {"gobierno": "government", "presidente": "president", "elecciones": "elections", "economía": "economy",
           "empresa": "company", "mercado": "market", "acciones": "shares", "crecimiento": "growth",
           "ministro": "minister", "partido": "party", "equipo": "team", "partido de fútbol": "football match",
           "ganó": "won", "victoria": "victory", "tecnología": "technology", "inteligencia artificial":
           "artificial intelligence", "película": "film", "música": "music", "ventas": "sales",
           "beneficios": "profits", "crisis": "crisis", "ley": "law", "país": "country", "millones": "million",
           "nuevo": "new", "nueva": "new", "año": "year", "anunció": "announced", "dijo": "said", "precio": "price",
           "precios": "prices", "banco": "bank", "trabajadores": "workers", "huelga": "strike", "teléfono": "phone"},
    "fr": {"gouvernement": "government", "président": "president", "élections": "elections", "économie": "economy",
           "entreprise": "company", "marché": "market", "actions": "shares", "croissance": "growth",
           "ministre": "minister", "parti": "party", "équipe": "team", "match": "match", "victoire": "victory",
           "gagné": "won", "technologie": "technology", "intelligence artificielle": "artificial intelligence",
           "film": "film", "musique": "music", "ventes": "sales", "bénéfices": "profits", "crise": "crisis",
           "loi": "law", "pays": "country", "millions": "million", "nouveau": "new", "nouvelle": "new",
           "année": "year", "annoncé": "announced", "déclaré": "said", "prix": "price", "banque": "bank",
           "travailleurs": "workers", "grève": "strike", "téléphone": "phone"},
    "de": {"regierung": "government", "präsident": "president", "wahlen": "elections", "wirtschaft": "economy",
           "unternehmen": "company", "markt": "market", "aktien": "shares", "wachstum": "growth",
           "minister": "minister", "partei": "party", "mannschaft": "team", "spiel": "match", "sieg": "victory",
           "gewann": "won", "technologie": "technology", "künstliche intelligenz": "artificial intelligence",
           "film": "film", "musik": "music", "umsatz": "sales", "gewinn": "profit", "krise": "crisis",
           "gesetz": "law", "land": "country", "millionen": "million", "neue": "new", "neuen": "new",
           "jahr": "year", "kündigte": "announced", "sagte": "said", "preis": "price", "preise": "prices",
           "bank": "bank", "arbeiter": "workers", "streik": "strike", "telefon": "phone"},
}


class Translator:
    def __init__(self, model_template: str = "Helsinki-NLP/opus-mt-{src}-{tgt}", use_transformers: bool = True,
                 detector: LanguageDetector | None = None):
        self.template = model_template
        self.use_transformers = use_transformers
        self.detector = detector or LanguageDetector()

    def _model(self, src: str, tgt: str):
        if not self.use_transformers:
            return None
        return load_hf_pipeline("translation", self.template.format(src=src, tgt=tgt))

    @property
    def backend(self) -> str:
        return "marian-mt" if self._model("es", "en") is not None else "glossary-gist"

    def _machine_translate(self, model, text: str) -> str:
        # Translate sentence by sentence to stay within the model's length limit.
        chunks = split_sentences(text) or [text]
        out = model(chunks, max_length=400, truncation=True)
        return " ".join(o["translation_text"] for o in out)

    @staticmethod
    def _glossary_gist(text: str, src: str) -> tuple[str, float]:
        gloss = GLOSSARY.get(src, {})
        lowered = text.lower()
        # Replace multi-word entries first.
        for phrase in sorted(gloss, key=len, reverse=True):
            lowered = re.sub(rf"\b{re.escape(phrase)}\b", gloss[phrase].upper(), lowered)
        tokens = re.findall(r"[^\W\d_]+", lowered)
        translated = sum(1 for t in tokens if t.isupper())
        return lowered, translated / max(len(tokens), 1)

    def translate_text(self, text: str, target_language: str = "en", source_language: str | None = None) -> dict:
        """Translate text and report the method used plus quality indicators."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Nothing to translate.")
        det = self.detector.detect_language(text)
        src = source_language or det["language"]
        result = {"source_language": src, "target_language": target_language,
                  "detection_confidence": det["confidence"], "original": text}
        if src == target_language:
            return {**result, "translation": text, "method": "none (already target language)",
                    "quality": {"note": "no translation needed"}}
        model = self._model(src, target_language)
        if model is not None:
            translation = self._machine_translate(model, text)
            quality = {"length_ratio": round(len(translation.split()) / max(len(text.split()), 1), 3)}
            back = self._model(target_language, src)
            if back is not None:
                round_trip = self._machine_translate(back, translation)
                tf = TfidfVectorizer().fit([text, round_trip])
                quality["back_translation_similarity"] = round(
                    float(cosine_similarity(tf.transform([text]), tf.transform([round_trip]))[0, 0]), 3)
            return {**result, "translation": translation, "method": "marian-mt", "quality": quality}
        gist, coverage = self._glossary_gist(text, src)
        return {**result, "translation": gist, "method": "glossary-gist",
                "quality": {"glossary_coverage": round(coverage, 3),
                            "warning": "Keyword gist only (UPPERCASE = glossary terms). Install transformers "
                                       "and sentencepiece for real translation."}}
