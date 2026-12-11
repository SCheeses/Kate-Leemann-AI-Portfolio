"""Text preprocessing, carried forward from the corrected midterm notebook.

Midterm fixes retained:
* HTML parsing keeps word boundaries between adjacent elements.
* Contractions and curly apostrophes are normalized before punctuation removal.
* Contextual spaCy lemmas (not noun-only WordNet lemmas).
* Negation words are kept for classification.
* Original text, not the cleaned text, is passed to NER, sentiment, and syntax.

New for 2.0:
* Packaged as a class with a fallback lemmatizer when spaCy is unavailable.
* Sentence splitting for summarization.
* ``normalize_for_language`` keeps accented letters for non-English text.
"""
from __future__ import annotations

import html
import re
import unicodedata
from html.parser import HTMLParser

from src.utils.deps import load_spacy, nltk_stopwords

try:  # optional dependency used in the midterm
    import contractions as _contractions
except Exception:  # pragma: no cover - exercised only when missing
    _contractions = None

_FALLBACK_CONTRACTIONS = {
    "n't": " not", "'re": " are", "'s": " is", "'d": " would", "'ll": " will",
    "'ve": " have", "'m": " am", "won't": "will not", "can't": "cannot",
}


class _VisibleText(HTMLParser):
    """Collect visible text, inserting spaces at tag boundaries."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.hidden += 1
        self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in {"script", "style"}:
            self.hidden = max(0, self.hidden - 1)
        self.parts.append(" ")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def _is_missing(text) -> bool:
    if text is None:
        return True
    if isinstance(text, float) and text != text:  # NaN
        return True
    return False


def strip_markup(text) -> str:
    """Unescape entities, drop tags/URLs/emails, keep original case and punctuation."""
    if _is_missing(text):
        return ""
    text = unicodedata.normalize("NFKC", html.unescape(str(text)))
    parser = _VisibleText()
    parser.feed(text)
    text = "".join(parser.parts).replace("’", "'").replace("‘", "'")
    text = re.sub(r"https?://\S+|www\.\S+|\S+@\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _fix_contractions(text: str) -> str:
    if _contractions is not None:
        return _contractions.fix(text)
    for short in ("won't", "can't"):
        text = text.replace(short, _FALLBACK_CONTRACTIONS[short])
    for suffix, full in _FALLBACK_CONTRACTIONS.items():
        if suffix.startswith("'") or suffix == "n't":
            text = text.replace(suffix, full)
    return text


def clean_text(text) -> str:
    """Lowercase English classification input with word boundaries preserved.

    >>> clean_text('state-of-the-art technology')
    'state of the art technology'
    """
    text = strip_markup(text)
    if not text:
        return ""
    text = _fix_contractions(text.lower())
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_for_language(text) -> str:
    """Language-neutral cleaning: keeps letters of any script, drops digits/punctuation."""
    text = strip_markup(text).lower()
    text = re.sub(r"[^\w\s]|\d|_", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# Split after . ! ? followed by whitespace. The BBC text is all lowercase, so
# the next sentence may start with a lowercase letter; common abbreviations
# and initials ("mr.", "u.s.", "j. smith") are protected from splitting.
_SENT_SPLIT = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=\S)")
_NO_SPLIT_BEFORE = re.compile(r"(?:\b(?:mr|mrs|ms|dr|st|prof|gen|sen|rep|gov|jr|sr|vs|no|inc|ltd|co|corp|"
                              r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)|\b[a-z]|\b(?:[a-z]\.){2,})\.$",
                              re.IGNORECASE)


def _split_block(block: str) -> list[str]:
    pieces, out = _SENT_SPLIT.split(block), []
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        if out and _NO_SPLIT_BEFORE.search(out[-1]):
            out[-1] = f"{out[-1]} {piece}"
        else:
            out.append(piece)
    return out


def split_sentences(text) -> list[str]:
    """Split text into sentences (spaCy if available, regex otherwise).

    BBC articles put the headline on its own line without punctuation, so
    line breaks are also treated as sentence boundaries.
    """
    text = strip_markup(text) if "<" in str(text) else ("" if _is_missing(text) else str(text))
    if not text.strip():
        return []
    sentences = []
    for block in re.split(r"\n\s*\n|\n", text):
        block = block.strip()
        if block:
            sentences.extend(_split_block(block))
    return sentences


def _suffix_lemma(token: str) -> str:
    """Tiny rule-based lemmatizer used only when spaCy is unavailable."""
    irregular = {"was": "be", "were": "be", "is": "be", "are": "be", "been": "be",
                 "won": "win", "ran": "run", "went": "go", "said": "say", "has": "have",
                 "had": "have", "did": "do", "does": "do", "made": "make", "children": "child"}
    if token in irregular:
        return irregular[token]
    if token.endswith("ss") or len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ied") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("es") and re.search(r"(s|x|z|ch|sh)es$", token):
        return token[:-2]
    for suffix in ("ing", "ed"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            stem = token[: -len(suffix)]
            if len(stem) > 2 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
                return stem[:-1]                      # running -> run
            if re.search(r"([aeiou][vczg]|[aeiou]{2}s)$", stem):
                return stem + "e"                     # praised -> praise, released -> release
            return stem
    if token.endswith("s"):
        return token[:-1]
    return token


class TextPreprocessor:
    """Reusable preprocessing pipeline for NewsBot 2.0."""

    def __init__(self, spacy_model: str = "en_core_web_sm", remove_stopwords: bool = True,
                 lemmatize: bool = True):
        self.nlp = load_spacy(spacy_model)
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        self.stop_words = nltk_stopwords()
        self.backend = "spacy" if self.nlp is not None else "rule-based"

    def tokens(self, text) -> list[str]:
        """Cleaned, lemmatized, stop-word-filtered tokens."""
        cleaned = clean_text(text)
        if not cleaned:
            return []
        if self.lemmatize and self.nlp is not None:
            with self.nlp.select_pipes(disable=[p for p in ("parser", "ner") if p in self.nlp.pipe_names]):
                toks = [t.lemma_.lower() for t in self.nlp(cleaned) if t.is_alpha]
        elif self.lemmatize:
            # Filter stop words before the crude lemmatizer ("this" must not become "thi").
            toks = [_suffix_lemma(t) for t in cleaned.split()
                    if not self.remove_stopwords or t not in self.stop_words]
        else:
            toks = cleaned.split()
        return [t for t in toks if len(t) > 1 and (not self.remove_stopwords or t not in self.stop_words)]

    def preprocess(self, text) -> str:
        """Return the space-joined processed tokens used for TF-IDF."""
        return " ".join(self.tokens(text))

    def preprocess_many(self, texts) -> list[str]:
        """Preprocess an iterable of texts."""
        return [self.preprocess(t) for t in texts]

    __call__ = preprocess


def preprocess_text(text, remove_stopwords: bool = True, lemmatize: bool = True) -> str:
    """Functional wrapper matching the midterm notebook's signature."""
    return TextPreprocessor(remove_stopwords=remove_stopwords, lemmatize=lemmatize).preprocess(text)
