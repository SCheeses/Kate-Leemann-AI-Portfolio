"""End-to-end tests: integrated analysis, language modules, and conversation."""
import json

import pytest

from src.analysis.ner_extractor import EntityRelationshipMapper
from src.analysis.sentiment_analyzer import SentimentEvolutionTracker
from src.conversation.intent_classifier import IntentClassifier
from src.language_models.summarizer import IntelligentSummarizer, rouge_scores
from src.multilingual.language_detector import LanguageDetector
from src.multilingual.translator import Translator
from src.utils.export import analysis_to_markdown, to_json

ARTICLE = ("Microsoft launches new phone software\n"
           "Microsoft has launched new mobile phone software, chief executive Steve Ballmer said in London on "
           "Monday. The company expects strong sales growth in Europe. Analysts at Barclays Bank said the launch "
           "was a success, although rivals such as Sony Corp warned of a crowded market. The software will reach "
           "shops in March 2005 and costs $99.")


# --------------------------------------------------------------- integration
def test_analyze_article_has_all_components(trained_bot):
    out = trained_bot.analyze_article(ARTICLE)
    for key in ["language", "classification", "topics", "sentiment", "entities", "summary", "headlines",
                "enhancements", "statistics", "backends"]:
        assert key in out, key
    assert out["errors"] == {}
    assert out["language"]["language"] == "en"
    assert out["classification"]["category"] == "Technology"
    assert json.loads(to_json(out))  # serializable
    assert "# NewsBot 2.0" in analysis_to_markdown(out)


def test_component_failure_is_isolated(trained_bot, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("simulated outage")
    monkeypatch.setattr(trained_bot.summarizer, "summarize_article", boom)
    out = trained_bot.analyze_article(ARTICLE)
    assert "summary" in out["errors"] and "classification" in out


def test_batch_analysis_records_bad_input(trained_bot):
    results = trained_bot.batch_analysis([ARTICLE, "", "tiny"])
    assert "classification" in results[0]
    assert "article" in results[1]["errors"] and "article" in results[2]["errors"]


def test_insights_report(trained_bot):
    rep = trained_bot.generate_insights_report("comprehensive")
    assert rep["n_articles"] == len(trained_bot.corpus) and rep["insights"]


# ----------------------------------------------------------- language models
def test_extractive_summary_respects_length():
    s = IntelligentSummarizer(use_transformers=False)
    res = s.summarize_article(ARTICLE, "brief")
    assert res["method"] == "extractive" and res["summary"].count(".") <= 2
    assert res["quality"]["unsupported_numbers"] == []


def test_rouge_identity():
    assert rouge_scores("the cat sat on the mat", "the cat sat on the mat")["rougeL"] == 1.0


def test_multi_document_summary_removes_duplicates():
    s = IntelligentSummarizer(use_transformers=False)
    a = "Oil prices rose sharply on Monday after supply fears. Traders expect more volatility this week."
    out = s.summarize_multiple_articles([a, a], n_sentences=4)
    assert out.count("Oil prices rose sharply") == 1


def test_semantic_search_and_filters(trained_bot):
    hits = trained_bot.search.semantic_search("football match goals", top_k=3)
    assert hits[0]["category"] == "Sports"
    filtered = trained_bot.search.semantic_search("football", top_k=3, filters={"category": "Business"})
    assert all(h["category"] == "Business" for h in filtered)


# --------------------------------------------------------------- entities
def test_entities_and_graph(trained_bot):
    ents = trained_bot.entities.extract_entities(ARTICLE)
    labels = {e["label"] for e in ents}
    assert "MONEY" in labels and any(e["text"].startswith("Microsoft") for e in ents)
    conn = trained_bot.entities.find_entity_connections("Tony Blair", "Gordon Brown")
    assert "connected" in conn


def test_entity_connection_unknown():
    m = EntityRelationshipMapper()
    m.build_knowledge_graph(["Tony Blair met Gordon Brown in London."])
    assert m.find_entity_connections("Nobody", "Tony Blair")["connected"] is False


# --------------------------------------------------------------- sentiment
def test_sentiment_labels_and_anomalies(corpus):
    st = SentimentEvolutionTracker()
    assert st.analyze_sentiment("A great success and a record win.")["label"] == "positive"
    assert st.analyze_sentiment("A terrible crisis and a huge loss.")["label"] == "negative"
    assert st.analyze_sentiment("")["label"] == "unavailable"
    tl = st.track_sentiment_over_time(corpus["content"], corpus["date"], freq="W")
    an = st.detect_sentiment_anomalies(tl)
    assert {"z_score", "anomaly"} <= set(an.columns)


# ------------------------------------------------------------ multilingual
@pytest.mark.parametrize("text, lang", [
    ("The government announced that the new budget will be published next week.", "en"),
    ("El gobierno anunció que el nuevo presupuesto se publicará la próxima semana.", "es"),
    ("Le gouvernement a annoncé que le nouveau budget sera publié la semaine prochaine.", "fr"),
    ("Die Regierung kündigte an, dass der neue Haushalt nächste Woche veröffentlicht wird.", "de"),
])
def test_language_detection(text, lang):
    res = LanguageDetector().detect_language(text)
    assert res["language"] == lang and res["reliable"]


def test_code_switching_detected():
    res = LanguageDetector().detect_mixed("The market fell sharply today. El gobierno anunció nuevas medidas para la economía.")
    assert res["code_switching"]


def test_translator_fallback_is_labeled():
    res = Translator(use_transformers=False).translate_text("El gobierno anunció un nuevo crecimiento de la economía.")
    assert res["method"] == "glossary-gist" and "warning" in res["quality"]
    assert "GOVERNMENT" in res["translation"]


# ------------------------------------------------------------ conversation
@pytest.mark.parametrize("query, intent", [
    ("Show me positive tech news", "search"),
    ("Summarize articles about the election", "summarize"),
    ("Compare Microsoft and Google coverage", "compare"),
    ("How are Blair and Brown connected?", "relationship"),
    ("What topics appear in business news?", "topics"),
    ("Translate: El gobierno anunció nuevas medidas", "translate"),
    ("Is coverage of politics positive or negative?", "sentiment"),
    ("help", "help"),
])
def test_intents(query, intent):
    assert IntentClassifier().classify_intent(query)[0] == intent


def test_slot_extraction():
    slots = IntentClassifier.extract_query_entities("Show me positive tech news from this week about Microsoft")
    assert slots["sentiment"] == "positive" and slots["categories"] == ["Technology"]
    assert slots["timeframe_days"] == 7 and "Microsoft" in slots["entities"]


def test_conversation_follow_up_keeps_context(trained_bot):
    ctx = trained_bot.new_conversation()
    first = trained_bot.ask("Show me technology news", ctx)
    assert first["intent"] == "search" and first["results"]["articles"]
    follow = trained_bot.ask("What about sports?", ctx)
    assert follow["follow_up"] and follow["intent"] == "search"
    assert all(a["category"] == "Sports" for a in follow["results"]["articles"])


@pytest.mark.parametrize("query", ["Summarize articles about football", "Compare Microsoft and Google coverage",
                                   "Which category is most negative?", "What topics are in the news?",
                                   "Who is mentioned in politics news?", "How has sentiment changed over time?",
                                   "Classify: Chelsea won the match after the striker scored twice in the final.",
                                   "How are Tony Blair and Gordon Brown connected?", ""])
def test_every_intent_returns_text(trained_bot, query):
    reply = trained_bot.ask(query, trained_bot.new_conversation())
    assert isinstance(reply["response"], str) and reply["response"]
    assert "error" not in reply.get("results", {}), reply.get("results")


def test_untranslated_foreign_text_is_not_classified(trained_bot):
    out = trained_bot.analyze_article("El gobierno anunció nuevas medidas para impulsar el crecimiento de la economía del país.")
    if out.get("translation", {}).get("method") != "marian-mt":
        assert "classification" not in out and "skipped" in out["errors"]["classification"]


def test_lowercase_fallback_entities():
    m = EntityRelationshipMapper()
    if m.nlp is None:
        ents = m.extract_entities("mr blair met mr brown in london before the labour conference.")
        assert {"blair", "brown", "london", "labour"} <= {e["text"] for e in ents}
