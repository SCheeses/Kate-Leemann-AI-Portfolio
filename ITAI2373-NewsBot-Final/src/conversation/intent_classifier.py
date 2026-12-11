"""Intent classification and slot extraction for user queries (Module D).

A TF-IDF + logistic regression model is trained on a small set of seed
utterances (below) at start-up, so it needs no external data. Character
n-grams make it tolerant of typos. A few high-precision keyword rules
override the model when they fire (e.g. "translate" always means translate).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

SEED_UTTERANCES = {
    "search": ["show me news about climate change", "find articles on the stock market",
               "any stories about Apple", "search for football transfers", "what is the news on elections",
               "show me positive tech news", "get me business articles from this week",
               "list articles mentioning Microsoft", "I want to read about mobile phones",
               "news about the music industry", "articles discussing interest rates"],
    "summarize": ["summarize articles about the budget", "give me a summary of tech news",
                  "what are the key points about the election", "brief me on sports news",
                  "tldr of business coverage", "summarise this article", "short overview of the oil price story",
                  "can you condense the news on films"],
    "sentiment": ["what is the sentiment of politics coverage", "is coverage of Google positive or negative",
                  "how do people feel about the economy", "analyze the tone of sports articles",
                  "which category is most negative", "mood of entertainment news", "is the news on Blair favorable"],
    "classify": ["what category is this article", "classify this text", "which section does this belong to",
                 "is this business or politics", "categorize the following article"],
    "compare": ["compare Apple and Microsoft coverage", "difference between sports and business news",
                "how does tech coverage compare with politics", "Labour versus Conservatives coverage",
                "contrast coverage of Sony and Nintendo"],
    "relationship": ["how are Blair and Brown connected", "what is the relationship between Google and Yahoo",
                     "who is linked to Microsoft", "connection between Chelsea and Mourinho",
                     "which people are associated with the BBC"],
    "topics": ["what topics are trending", "what themes appear in the news", "main topics in technology",
               "what are people writing about", "discover topics in business news", "top themes this month"],
    "trends": ["how has sentiment changed over time", "trend in coverage of the election",
               "is coverage of oil increasing", "show the timeline of tech news", "any unusual spikes in negativity"],
    "translate": ["translate this to English", "what does this Spanish article say", "translate to French",
                  "convert this German text to English"],
    "entities": ["who is mentioned in politics news", "which companies appear most often",
                 "list the people in this article", "top organizations in business coverage", "which countries are mentioned"],
    "help": ["help", "what can you do", "how do I use this", "hello", "hi there", "what questions can I ask"],
}

RULES = [
    (re.compile(r"\btranslat"), "translate"),
    (re.compile(r"\b(summar|tl;?dr|key points|brief me)"), "summarize"),
    (re.compile(r"\b(compare|versus|vs\.?|contrast|difference between)\b"), "compare"),
    (re.compile(r"\b(connect|relationship|related to|linked|associated with)"), "relationship"),
    (re.compile(r"\b(classif|categori[sz]e|what category|which category does)"), "classify"),
    (re.compile(r"^(help|hi|hello|hey)\b|what can you do"), "help"),
]

CATEGORIES = {"business": "Business", "economy": "Business", "finance": "Business", "politic": "Politics",
              "government": "Politics", "sport": "Sports", "football": "Sports", "tech": "Technology",
              "technology": "Technology", "entertainment": "Entertainment", "film": "Entertainment",
              "music": "Entertainment", "movie": "Entertainment"}
TIMEFRAMES = {"today": 1, "yesterday": 2, "this week": 7, "past week": 7, "last week": 14, "this month": 31,
              "last month": 62, "this year": 366, "last year": 731}
LANGUAGES = {"english": "en", "spanish": "es", "french": "fr", "german": "de", "italian": "it", "portuguese": "pt"}
FOLLOW_UP = re.compile(r"^(what|how) about\b|^and\b|^(only|just)\b|^(more|another)\b|\b(those|them|these|that one|it)\b")
_STOP_CAPS = {"Show", "What", "How", "Is", "Are", "Find", "Give", "Compare", "Summarize", "Summarise", "List",
              "Which", "Who", "Any", "Can", "Translate", "Tell", "I", "The", "News", "Articles", "And", "Between",
              "Only", "Just", "Top", "Get", "Classify", "Hi", "Hello"}


@dataclass
class ParsedQuery:
    text: str
    intent: str
    confidence: float
    slots: dict = field(default_factory=dict)
    is_follow_up: bool = False


class IntentClassifier:
    def __init__(self, seed_utterances: dict | None = None, random_state: int = 42):
        data = seed_utterances or SEED_UTTERANCES
        X = [u for us in data.values() for u in us]
        y = [intent for intent, us in data.items() for _ in us]
        features = FeatureUnion([
            ("words", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ])
        self.model = Pipeline([("features", features),
                               ("clf", LogisticRegression(max_iter=2000, C=10, random_state=random_state))])
        self.model.fit(X, y)

    def classify_intent(self, query: str) -> tuple[str, float]:
        """Return ``(intent, confidence)``; keyword rules take precedence over the model."""
        q = query.lower().strip()
        for pattern, intent in RULES:
            if pattern.search(q):
                return intent, 0.99
        probs = self.model.predict_proba([q])[0]
        k = int(np.argmax(probs))
        return str(self.model.classes_[k]), round(float(probs[k]), 3)

    @staticmethod
    def extract_query_entities(query: str) -> dict:
        """Slots: sentiment, category, timeframe_days, language, limit, named entities, topic keywords."""
        q = query.lower()
        slots: dict = {}
        if re.search(r"\b(positive|good|upbeat|favou?rable)\b", q):
            slots["sentiment"] = "positive"
        elif re.search(r"\b(negative|bad|critical|gloomy|unfavou?rable)\b", q):
            slots["sentiment"] = "negative"
        cats = []
        for key, cat in CATEGORIES.items():
            if re.search(rf"\b{key}", q) and cat not in cats:
                cats.append(cat)
        if cats:
            slots["categories"] = cats
        for phrase, days in TIMEFRAMES.items():
            if phrase in q:
                slots["timeframe_days"] = days
                slots["timeframe"] = phrase
                break
        m = re.search(r"\b(?:last|past)\s+(\d+)\s+(day|week|month)s?", q)
        if m:
            slots["timeframe_days"] = int(m.group(1)) * {"day": 1, "week": 7, "month": 31}[m.group(2)]
            slots["timeframe"] = m.group(0)
        for name, code in LANGUAGES.items():
            if name in q:
                slots["language"] = code
        m = re.search(r"\b(?:top|first|show me)\s+(\d+)\b", q)
        if m:
            slots["limit"] = int(m.group(1))
        # Named entities: capitalized words in the original query (not sentence-initial verbs).
        names = re.findall(r"\b[A-Z][a-zA-Z0-9&.-]*(?:\s+[A-Z][a-zA-Z0-9&.-]*)*", query)
        names = [" ".join(w for w in n.split() if w not in _STOP_CAPS) for n in names]
        from src.utils.deps import nltk_stopwords
        ignore = set(nltk_stopwords()) | {"only", "just", "show", "find", "news", "articles", "stories", "coverage"}
        names = [n for n in names if n and n.lower() not in ignore and not any(n.lower().startswith(c) for c in CATEGORIES)
                 and n.lower() not in LANGUAGES]
        if names:
            slots["entities"] = names
        # Topic keywords after "about/on/regarding".
        m = re.search(r"\b(?:about|on|regarding|concerning|mentioning|discussing)\s+(.+?)(?:\s+from\b|\s+in the\b|\?|$)", query,
                      flags=re.IGNORECASE)
        if m:
            topic = m.group(1).strip(" .?!")
            if topic.lower().rstrip("s") not in {k.rstrip("s") for k in CATEGORIES} | {"news", "article"}:
                slots["topic"] = topic
        return slots

    def parse(self, query: str) -> ParsedQuery:
        """Intent, confidence, slots, and whether the query looks like a follow-up."""
        intent, conf = self.classify_intent(query)
        follow = bool(FOLLOW_UP.search(query.lower().strip())) and len(query.split()) <= 8
        return ParsedQuery(text=query, intent=intent, confidence=conf,
                           slots=self.extract_query_entities(query), is_follow_up=follow)
