"""Language identification with confidence scores (Module C).

Backends: ``langdetect`` when installed; otherwise a built-in detector that
combines function-word (stop word) profiles with accented-character cues for
English, Spanish, French, German, Italian, and Portuguese. Per-sentence
detection exposes code-switching (mixed-language text).
"""
from __future__ import annotations

import math
import re
from collections import Counter

from src.data_processing.text_preprocessor import split_sentences

PROFILES = {
    "en": "the of and to in is that for it was on with as he be at by this had not are but from have they "
          "you which his her she were been has their said will would there an its who also after".split(),
    "es": "de la que el en y los del se las por un para con no una su al lo como más pero sus le ha me si "
          "sin sobre este ya entre cuando todo esta ser son dos también fue había muy hasta desde nuevo "
          "nueva próxima semana gobierno según".split(),
    "fr": "de la le et les des en un du une que est pour qui dans par sur au pas plus ne se ce avec il sont "
          "elle mais ont été cette ses aux leur nous fait comme son tout bien même entre après a sera nouveau "
          "nouvelle prochaine semaine gouvernement selon depuis très".split(),
    "de": "der die und in den von zu das mit sich des auf für ist im dem nicht ein eine als auch es an "
          "werden aus er hat dass sie nach wird bei einer um am sind noch wie einem über einen so".split(),
    "it": "di il la che e in un per del è non una della le dei con si da sono al gli lo ha alla più come "
          "anche ma nel questo delle degli sul tra suo dopo stato essere molto nella sarà nuovo prossima settimana governo".split(),
    "pt": "de a o que e do da em um para é com não uma os no se na por mais as dos como mas foi ao ele das "
          "tem à seu sua ou ser quando muito há nos já está também pelo pela até".split(),
}
CHAR_CUES = {"es": "ñ¿¡áéíóú", "fr": "çàâèêëîïôûùœ", "de": "äöüß", "it": "àèéìòù", "pt": "ãõçáâêôà"}
NAMES = {"en": "English", "es": "Spanish", "fr": "French", "de": "German", "it": "Italian", "pt": "Portuguese"}


class LanguageDetector:
    def __init__(self, languages=tuple(PROFILES), min_confidence: float = 0.5):
        self.languages = [l for l in languages if l in PROFILES]
        self.min_confidence = min_confidence
        self._sets = {l: set(PROFILES[l]) for l in self.languages}
        # Words shared by several languages ("la", "que", "de") are weaker evidence:
        # weight each word by 1 / (number of profiles containing it).
        df = Counter(w for l in self.languages for w in self._sets[l])
        self._weights = {l: {w: 1.0 / df[w] for w in self._sets[l]} for l in self.languages}
        try:
            from langdetect import DetectorFactory, detect_langs
            DetectorFactory.seed = 0
            self._langdetect = detect_langs
            self.backend = "langdetect"
        except Exception:
            self._langdetect = None
            self.backend = "stopword-profile"

    def _profile_scores(self, text: str) -> dict:
        words = re.findall(r"[^\W\d_]+", text.lower())
        counts = Counter(words)
        n = max(len(words), 1)
        raw = {}
        for lang in self.languages:
            hits = sum(c * self._weights[lang].get(w, 0.0) for w, c in counts.items())
            accents = sum(text.lower().count(ch) for ch in CHAR_CUES.get(lang, ""))
            raw[lang] = hits / n + 0.5 * accents / max(len(text), 1) * 10
        # Softmax with temperature turns coverage into a probability-like confidence.
        exp = {l: math.exp(12 * v) for l, v in raw.items()}
        total = sum(exp.values())
        return {l: v / total for l, v in exp.items()}

    def detect_language(self, text: str) -> dict:
        """Return ``{'language', 'name', 'confidence', 'reliable', 'candidates', 'backend'}``."""
        if not isinstance(text, str) or len(re.findall(r"[^\W\d_]+", text)) < 2:
            return {"language": "und", "name": "Undetermined", "confidence": 0.0, "reliable": False,
                    "candidates": [], "backend": self.backend}
        if self._langdetect is not None:
            try:
                cands = [(c.lang, float(c.prob)) for c in self._langdetect(text)]
            except Exception:
                cands = []
        else:
            cands = sorted(self._profile_scores(text).items(), key=lambda x: -x[1])
        if not cands:
            return {"language": "und", "name": "Undetermined", "confidence": 0.0, "reliable": False,
                    "candidates": [], "backend": self.backend}
        lang, conf = cands[0]
        short = len(text.split()) < 5
        return {"language": lang, "name": NAMES.get(lang, lang), "confidence": round(conf, 4),
                "reliable": conf >= self.min_confidence and not short,
                "candidates": [(l, round(p, 4)) for l, p in cands[:3]], "backend": self.backend}

    def detect_mixed(self, text: str) -> dict:
        """Per-sentence detection; reports language shares and whether code-switching occurs."""
        sentences = split_sentences(text) or [text]
        per = [{"sentence": s, **{k: v for k, v in self.detect_language(s).items() if k in ("language", "confidence")}}
               for s in sentences]
        langs = Counter(p["language"] for p in per if p["language"] != "und")
        total = sum(langs.values()) or 1
        return {"sentences": per, "shares": {l: round(c / total, 3) for l, c in langs.items()},
                "code_switching": len(langs) > 1}
