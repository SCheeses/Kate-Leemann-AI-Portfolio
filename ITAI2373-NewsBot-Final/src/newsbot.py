"""NewsBot 2.0 integrated system: one object that owns every component.

Typical use::

    from config.settings import NewsBotConfig
    from src.newsbot import NewsBot2System

    bot = NewsBot2System(NewsBotConfig())
    bot.train(train_df)              # classifier + topic model
    bot.index_corpus(corpus_df)      # search index, entity graph, cached analyses
    report = bot.analyze_article(text)
    reply = bot.ask("Show me positive tech news")

Design notes:
* Components are independent; ``analyze_article`` records a failing component
  under ``errors`` instead of failing the whole analysis.
* Expensive spaCy parsing is done once per article and shared between NER
  and relationship extraction.
* Every result reports the backend used (e.g. ``vader`` vs ``mini-lexicon``).
"""
from __future__ import annotations

import logging
import pandas as pd

from config.settings import DEFAULT_CONFIG, NewsBotConfig
from src.analysis.classifier import AdvancedNewsClassifier
from src.analysis.ner_extractor import EntityRelationshipMapper
from src.analysis.sentiment_analyzer import SentimentEvolutionTracker
from src.analysis.topic_modeler import TopicModeler
from src.conversation.query_processor import ConversationContext, QueryProcessor
from src.data_processing.data_validator import validate_article_text
from src.data_processing.feature_extractor import handcrafted_features
from src.data_processing.text_preprocessor import TextPreprocessor
from src.language_models.embeddings import SemanticSearchEngine
from src.language_models.generator import ContentEnhancer
from src.language_models.summarizer import IntelligentSummarizer
from src.multilingual.cross_lingual_analyzer import CrossLingualAnalyzer
from src.multilingual.language_detector import LanguageDetector
from src.multilingual.translator import Translator

logger = logging.getLogger("newsbot")


class NewsBot2System:
    """Owns every NewsBot component and orchestrates training, indexing, analysis, and chat."""

    def __init__(self, config: NewsBotConfig | None = None, classifier_type: str = "ensemble"):
        self.config = cfg = config or DEFAULT_CONFIG
        use_tf = cfg.use_transformers
        self.preprocessor = TextPreprocessor(cfg.spacy_model)
        self.classifier = AdvancedNewsClassifier(classifier_type, self.preprocessor, cfg.low_confidence_threshold,
                                                 cfg.secondary_label_threshold,
                                                 tfidf_params={"max_features": cfg.tfidf_max_features,
                                                               "ngram_range": cfg.tfidf_ngram_range,
                                                               "min_df": cfg.tfidf_min_df, "max_df": cfg.tfidf_max_df},
                                                 random_state=cfg.random_state)
        self.topics = TopicModeler(cfg.n_topics, cfg.topic_method, random_state=cfg.random_state)
        self.sentiment = SentimentEvolutionTracker(cfg.sentiment_positive, cfg.sentiment_negative)
        self.entities = EntityRelationshipMapper(cfg.spacy_model)
        self.summarizer = IntelligentSummarizer(cfg.summarizer_model, use_transformers=use_tf)
        self.search = SemanticSearchEngine(cfg.embedding_model, use_transformers=use_tf,
                                           preprocessor=self.preprocessor, random_state=cfg.random_state)
        self.enhancer = ContentEnhancer(self.search, self.entities, self.summarizer)
        self.detector = LanguageDetector(cfg.supported_languages, cfg.language_confidence_threshold)
        self.translator = Translator(cfg.translation_model_template, use_transformers=use_tf, detector=self.detector)
        self.multilingual = CrossLingualAnalyzer(self.translator, self.detector, self.classifier,
                                                 self.sentiment, self.entities)
        self.conversation = QueryProcessor(self, max_results=cfg.max_results)
        self.corpus: pd.DataFrame | None = None
        self.is_trained = False

    # ---------------------------------------------------------------- status
    def backends(self) -> dict:
        """Which implementation each component is using in this environment."""
        return {"preprocessing": self.preprocessor.backend, "sentiment": self.sentiment.backend,
                "ner": self.entities.backend, "summarizer": self.summarizer.backend,
                "embeddings": self.search.backend, "language_detection": self.detector.backend,
                "translation": self.translator.backend}

    # ---------------------------------------------------------------- train
    def train(self, df: pd.DataFrame, text_col="content", label_col="category", tune: bool = False):
        """Fit the classifier and topic model on a training DataFrame."""
        processed = self.preprocessor.preprocess_many(df[text_col])
        self.classifier.train(processed, df[label_col], processed=True, tune=tune)
        self.topics.fit_transform(processed)
        self.is_trained = True
        return self

    def index_corpus(self, df: pd.DataFrame, text_col="content", workers: int = 1) -> pd.DataFrame:
        """Analyze a collection once so the conversational interface can query it.

        Adds columns: sentiment, topic, topic_label, entity_list, entities.
        """
        if not self.is_trained:
            raise RuntimeError("Train the system before indexing a corpus.")
        corpus = df.reset_index(drop=True).copy()
        if text_col != "content":
            corpus["content"] = corpus[text_col]
        texts = corpus["content"].tolist()
        corpus["sentiment"] = self.sentiment.score_frame(texts)["compound"].values
        processed = self.preprocessor.preprocess_many(texts)
        W = self.topics.transform(processed)
        corpus["topic"] = W.argmax(axis=1)
        corpus["topic_label"] = [self.topics.labels_[k] for k in corpus["topic"]]

        # Parse each article once (spaCy, batched) and share the parse between
        # entity extraction and the knowledge graph.
        nlp = self.entities.nlp
        docs = list(nlp.pipe(texts, batch_size=32, n_process=workers)) if nlp is not None else [None] * len(texts)
        corpus["entity_list"] = [[(e["text"], e["label"]) for e in self.entities.extract_entities(t, d)]
                                 for t, d in zip(texts, docs)]
        corpus["entities"] = [[n for n, l in e if l in {"PERSON", "ORG", "GPE", "LOC"}] for e in corpus["entity_list"]]
        meta = corpus[[c for c in ("article_id", "category", "date") if c in corpus]].to_dict("records")
        self.search.encode_documents(texts, meta)
        ids = corpus["article_id"].tolist() if "article_id" in corpus else list(range(len(corpus)))
        self.entities.build_knowledge_graph(texts, ids, docs if nlp is not None else None)
        self.corpus = corpus
        return corpus

    # -------------------------------------------------------------- analyze
    def analyze_article(self, article_text: str, summary_type: str = "balanced", enhance: bool = True) -> dict:
        """Comprehensive single-article analysis across all modules."""
        text = validate_article_text(article_text)
        out: dict = {"errors": {}}

        def run(name, fn):
            try:
                out[name] = fn()
            except Exception as exc:
                logger.warning("%s failed: %s", name, exc)
                out["errors"][name] = str(exc)

        run("language", lambda: self.detector.detect_language(text))
        english, english_ok = text, True
        if out.get("language", {}).get("language") not in (None, "en", "und") and out["language"]["reliable"]:
            run("translation", lambda: self.translator.translate_text(text, "en", out["language"]["language"]))
            if out.get("translation", {}).get("method") == "marian-mt":
                english = out["translation"]["translation"]
            else:
                # English-trained models would produce confident nonsense on untranslated text.
                english_ok = False
                for name in ("classification", "topics"):
                    out["errors"][name] = ("skipped: article is not English and no translation model is installed "
                                           "(pip install -r requirements-llm.txt)")
        run("statistics", lambda: handcrafted_features(text))
        if self.is_trained and english_ok:
            run("classification", lambda: self.classifier.predict_with_confidence(english).to_dict())
            run("topics", lambda: self.topics.get_article_topics(self.preprocessor.preprocess(english)))
        run("sentiment", lambda: self.sentiment.analyze_sentiment(english))
        doc = self.entities.nlp(english) if self.entities.nlp is not None else None
        run("entities", lambda: self.entities.extract_entities(english, doc))
        run("relationships", lambda: self.entities.extract_relationships(english, doc))
        if "entities" in out and "sentiment" in out:
            names = sorted({e["text"] for e in out["entities"] if e["label"] in {"PERSON", "ORG", "GPE"}})[:8]
            from src.data_processing.text_preprocessor import split_sentences
            out["sentiment"]["entity_sentiment"] = self.sentiment.aspect_sentiment(split_sentences(english), names)
        if len(english.split()) >= 25:
            run("summary", lambda: self.summarizer.summarize_article(english, summary_type))
            run("headlines", lambda: self.summarizer.generate_headlines(english))
        if enhance and self.corpus is not None:
            stats = {"word_counts": self.corpus["content"].str.split().str.len().values}
            run("enhancements", lambda: self.enhancer.enhance_article(english, stats))
        out["backends"] = self.backends()
        return out

    comprehensive_analysis = analyze_article

    def batch_analysis(self, articles, summary_type="brief", progress: bool = False) -> list[dict]:
        """Analyze many articles; failures are recorded per article, not raised."""
        results = []
        for i, text in enumerate(articles):
            try:
                results.append(self.analyze_article(text, summary_type, enhance=False))
            except Exception as exc:
                results.append({"errors": {"article": str(exc)}})
            if progress and (i + 1) % 25 == 0:
                print(f"Analyzed {i + 1}/{len(articles)} articles")
        return results

    # -------------------------------------------------------- conversation
    def ask(self, query: str, context: ConversationContext | None = None) -> dict:
        """Answer a natural-language question about the indexed collection (see QueryProcessor.process)."""
        return self.conversation.process(query, context)

    query_interface = process_query = ask

    def new_conversation(self) -> ConversationContext:
        """Start an independent conversation history (one per user or session)."""
        return ConversationContext(max_turns=self.config.max_history_turns)

    # ------------------------------------------------------------ insights
    def generate_insights_report(self, report_type: str = "summary") -> dict:
        """Collection-level findings. ``report_type``: summary | comprehensive | trends."""
        if self.corpus is None:
            raise RuntimeError("Index a corpus first.")
        c = self.corpus
        report = {"n_articles": len(c), "insights": self.enhancer.generate_insights(c)}
        if report_type in {"comprehensive", "summary"}:
            report["topics"] = self.topics.topics_table(8).to_dict("records")
            report["key_players"] = self.entities.key_players(10)
        if report_type == "comprehensive":
            report["category_sentiment"] = c.groupby("category")["sentiment"].agg(["mean", "count"]).round(3).to_dict()
            report["topic_by_category"] = pd.crosstab(c["topic_label"], c["category"]).to_dict()
        if report_type == "trends" and "date" in c and c["date"].notna().any():
            report["sentiment_timeline"] = self.sentiment.track_sentiment_over_time(c["content"], c["date"]).to_dict("records")
        return report
