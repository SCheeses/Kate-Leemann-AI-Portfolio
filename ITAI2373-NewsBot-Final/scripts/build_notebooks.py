"""Generate notebooks/01-07 from the cell definitions below.

Keeping notebook source here makes changes reviewable in Git diffs.
Run:  python scripts/build_notebooks.py
Then open each notebook in Colab / Jupyter and *Run all* to produce outputs.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"

SETUP = r'''# --- Setup: works in Google Colab and in local Jupyter/VS Code ---
import os, sys, subprocess, warnings
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
REPO_URL = "https://github.com/SCheeses/Kate-Leemann-AI-Portfolio.git"
if IN_COLAB:
    clone = Path("/content/Kate-Leemann-AI-Portfolio")
    if not clone.exists():
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(clone)], check=True)
    PROJECT = clone / "ITAI2373-NewsBot-Final"
else:
    PROJECT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().resolve().parent
os.chdir(PROJECT)
sys.path.insert(0, str(PROJECT))

# Install dependencies on Colab (locally, use the same environment as requirements.txt).
RUN_INSTALL = IN_COLAB
INSTALL_LLM = IN_COLAB   # optional transformer backends; set False for a faster classical-only run
if RUN_INSTALL:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
    if INSTALL_LLM:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-llm.txt"], check=True)
    subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"], check=True)
    import nltk
    for res in ["punkt", "punkt_tab", "stopwords", "wordnet", "vader_lexicon"]:
        nltk.download(res, quiet=True)

import logging
logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from config.settings import NewsBotConfig
cfg = NewsBotConfig()
cfg.ensure_dirs()
RESULTS = cfg.results_dir
print("Project folder:", PROJECT)'''

DATA = r'''# --- Load the BBC dataset (same cleaning and split as the midterm) ---
# Colab: upload "BBC News Train.csv" with the file panel to /content/, or into data/raw/.
from src.utils.data_loading import load_dataset, train_test
df, report, IS_DEMO = load_dataset(cfg)
train_df, test_df = train_test(df, cfg)
print(report.summary() if report else "SYNTHETIC DEMO DATA - results are not meaningful")
print(f"Train: {len(train_df)}  Test: {len(test_df)}")'''


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")}


def header(num, title, goal, modules):
    return md(f"""# {num}. {title}
**NewsBot 2.0 | ITAI 2373 Final Project | Team LeemannTaylor (Kate Leemann, Roderick Taylor)**

{goal}

**Course modules:** {modules}

> Run cells top to bottom. The first cell clones the repository and installs dependencies on Colab.
> Results are written to `data/results/`.""")


NOTEBOOKS = {}

NOTEBOOKS["01_Data_Exploration"] = [
    header("01", "Data Exploration", "Validate the BBC dataset, reproduce the midterm split, and profile the "
           "articles before modeling.", "1-3 (text processing, features, statistics)"),
    code(SETUP), code(DATA),
    md("## Category balance and article length\nMacro F1 is our headline metric because categories are not "
       "perfectly balanced."),
    code(r'''fig, axes = plt.subplots(1, 2, figsize=(12, 4))
df["category"].value_counts().plot.bar(ax=axes[0], color="#2a6f97", title="Articles per category")
df.boxplot(column="word_count", by="category", ax=axes[1], rot=30)
axes[1].set_title("Words per article"); plt.suptitle("")
plt.tight_layout(); plt.savefig(RESULTS / "01_dataset_overview.png", dpi=150); plt.show()
df.groupby("category")["word_count"].describe().round(1)'''),
    md("## Style and readability features by category\nNew in 2.0: handcrafted features (sentence length, "
       "digits, quotes, Flesch reading ease) used for exploration and explanations."),
    code(r'''from src.data_processing.feature_extractor import handcrafted_features
feats = pd.DataFrame([handcrafted_features(t) for t in df["content"]])
feats["category"] = df["category"].values
style = feats.groupby("category").mean().round(2)
style.to_csv(RESULTS / "01_style_features_by_category.csv")
style'''),
    md("## Preprocessing check\nThe midterm's corrected cleaning (HTML boundaries, contractions, contextual "
       "lemmas, kept negation) is now `src/data_processing/text_preprocessor.py`."),
    code(r'''from src.data_processing.text_preprocessor import TextPreprocessor
pre = TextPreprocessor(cfg.spacy_model)
print("Lemmatizer backend:", pre.backend)
df["processed"] = pre.preprocess_many(df["content"])
assert df["processed"].str.len().gt(0).all(), "Some articles became empty after preprocessing"
df["processed_words"] = df["processed"].str.split().str.len()
print("Mean words before/after:", round(df["word_count"].mean(), 1), "/", round(df["processed_words"].mean(), 1))
for i in range(2):
    print("\nORIGINAL:", df["content"][i][:200], "\nPROCESSED:", df["processed"][i][:200])
if not IS_DEMO:
    df.to_csv(cfg.processed_dir / "newsbot_processed.csv", index=False)  # git-ignored'''),
    md("## Near-duplicate check\nThe midterm removed *exact* duplicates but noted near-duplicates might remain. "
       "We now measure them with TF-IDF cosine similarity."),
    code(r'''from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
X = TfidfVectorizer(min_df=1).fit_transform(df["processed"])
S = cosine_similarity(X); np.fill_diagonal(S, 0)
pairs = np.argwhere(np.triu(S) > 0.9)
in_train = df["content"].isin(set(train_df["content"])).values
cross = [(a, b) for a, b in pairs if in_train[a] != in_train[b]]
print(f"Near-duplicate pairs (cosine > 0.9): {len(pairs)}; spanning train/test: {len(cross)}")
pd.DataFrame(pairs, columns=["a", "b"]).to_csv(RESULTS / "01_near_duplicates.csv", index=False)'''),
    md("## Findings\n*Fill in after running:* class balance, typical length, which categories differ most in "
       "style, and how many near-duplicates cross the train/test boundary (these can inflate test scores)."),
]

NOTEBOOKS["02_Advanced_Classification"] = [
    header("02", "Advanced Classification", "Calibrated ensemble classifier with confidence scores, secondary "
           "labels, human-review routing, and term-level explanations.", "7-8 (classification, evaluation)"),
    code(SETUP), code(DATA),
    md("## Compare models with cross-validation (training data only)\nThe midterm compared Naive Bayes, "
       "Logistic Regression, and SVM. 2.0 adds probability calibration and a soft-voting ensemble."),
    code(r'''from src.analysis.classifier import AdvancedNewsClassifier
from src.data_processing.text_preprocessor import TextPreprocessor
from src.utils.evaluation import classification_metrics, timer
pre = TextPreprocessor(cfg.spacy_model)
Xtr, Xte = pre.preprocess_many(train_df["content"]), pre.preprocess_many(test_df["content"])
grid = {"tfidf__ngram_range": [(1, 1), (1, 2)], "tfidf__sublinear_tf": [True], "tfidf__max_features": [5000]}
models, rows, times = {}, [], {}
for name in ["naive_bayes", "logistic_regression", "svm", "ensemble"]:
    m = AdvancedNewsClassifier(name, pre, cfg.low_confidence_threshold, cfg.secondary_label_threshold)
    with timer(times, name):
        m.train(Xtr, train_df["category"], processed=True, tune=True, param_grid=grid)
    best = m.cv_results_["rank_test_score"].argmin()
    rows.append({"model": name, "cv_macro_f1": m.cv_results_["mean_test_score"][best],
                 "cv_std": m.cv_results_["std_test_score"][best], "train_seconds": times[name],
                 "params": str(m.best_params_)})
    models[name] = m
cv_table = pd.DataFrame(rows).sort_values("cv_macro_f1", ascending=False)
cv_table.to_csv(RESULTS / "02_model_comparison_cv.csv", index=False)
cv_table.round(4)'''),
    md("## Held-out evaluation\nThe model is chosen by CV score *before* looking at the test set."),
    code(r'''best_name = cv_table.iloc[0]["model"]
clf = models[best_name]
pred = clf.predict(Xte, processed=True)
metrics = classification_metrics(test_df["category"], pred)
print(f"Selected: {best_name} | accuracy {metrics['accuracy']:.4f} | macro F1 {metrics['macro_f1']:.4f}")
print("Midterm reference (same holdout): SVM 0.9757 accuracy, 0.9740 macro F1")
metrics["per_class"].to_csv(RESULTS / "02_per_class_metrics.csv")
print(metrics["report"])
from src.utils.visualization import plot_confusion_matrix
plot_confusion_matrix(metrics["confusion_matrix"], f"Confusion matrix - {best_name}", RESULTS / "02_confusion_matrix.png"); plt.show()'''),
    md("## Are the confidence scores trustworthy? (calibration)\nExpected calibration error (ECE) measures the gap "
       "between stated confidence and actual accuracy. The review-queue table shows the trade-off between "
       "automation and human review at different thresholds."),
    code(r'''from src.utils.evaluation import expected_calibration_error, review_queue_tradeoff
proba = clf.predict_proba(Xte, processed=True)
cal = expected_calibration_error(test_df["category"], proba, clf.classes_)
print("ECE:", cal["ece"]); display(cal["bins"])
tradeoff = review_queue_tradeoff(test_df["category"], proba, clf.classes_)
tradeoff.to_csv(RESULTS / "02_review_queue_tradeoff.csv", index=False)
tradeoff'''),
    md("## Explanations and error analysis"),
    code(r'''example = test_df["content"][0]
p = clf.predict_with_confidence(example)
print(f"True: {test_df['category'][0]} | Predicted: {p.category} ({p.confidence:.1%}) | secondary: {p.secondary_category}")
print("Why:", p.explanation)
print("\nMost indicative terms per class:")
for c, terms in clf.top_features_per_class(8).items():
    print(f"  {c}: {', '.join(terms)}")
wrong = test_df.assign(pred=pred)[lambda d: d["category"] != d["pred"]]
rows = []
for _, r in wrong.iterrows():
    pr = clf.predict_with_confidence(r["content"])
    rows.append({"true": r["category"], "pred": pr.category, "confidence": round(pr.confidence, 3),
                 "secondary": pr.secondary_category, "flagged_for_review": pr.needs_review,
                 "headline": r["content"].split("\n")[0][:80]})
errors = pd.DataFrame(rows)
errors.to_csv(RESULTS / "02_misclassified.csv", index=False)
print(f"\n{len(errors)} errors; {errors['flagged_for_review'].sum() if len(errors) else 0} would have gone to human review")
errors'''),
    code(r'''if not IS_DEMO:
    clf.save(cfg.models_dir / "classifier.pkl")   # git-ignored; recreate by running this notebook
    print("Saved model to data/models/classifier.pkl")'''),
    md("## Findings\n*Fill in:* best model and why, holdout scores vs. midterm, calibration quality, the "
       "threshold you recommend for human review, and the main error pattern (e.g. business vs. technology)."),
]

NOTEBOOKS["03_Topic_Modeling"] = [
    header("03", "Topic Modeling", "Discover themes with LDA and NMF, choose the number of topics with "
           "coherence and diversity, compare topics with known categories, and track topic trends.",
           "9 (topic modeling, unsupervised learning)"),
    code(SETUP), code(DATA),
    code(r'''from src.data_processing.text_preprocessor import TextPreprocessor
from src.analysis.topic_modeler import TopicModeler
pre = TextPreprocessor(cfg.spacy_model)
docs = pre.preprocess_many(df["content"])'''),
    md("## How many topics?\nUMass coherence (closer to 0 is better) rewards topics whose top words co-occur; "
       "diversity penalizes topics that repeat each other's words."),
    code(r'''candidates = (5, 8, 10, 12, 15) if not IS_DEMO else (3, 5)
selection = []
for method in ["lda", "nmf"]:
    t = TopicModeler(method=method, random_state=cfg.random_state).select_n_topics(docs, candidates)
    t["method"] = method; selection.append(t)
selection = pd.concat(selection)
selection.to_csv(RESULTS / "03_topic_selection.csv", index=False)
selection'''),
    code(r'''# Pick the method and k with the best coherence, breaking ties by diversity.
best = selection.sort_values(["coherence_umass", "diversity"], ascending=False).iloc[0]
tm = TopicModeler(int(best["n_topics"]), best["method"], random_state=cfg.random_state)
W = tm.fit_transform(docs)
print(f"Chosen: {best['method'].upper()} with {int(best['n_topics'])} topics")
table = tm.topics_table(10); table.to_csv(RESULTS / "03_topics.csv", index=False)
table'''),
    code(r'''from src.utils.visualization import plot_topic_words, plot_heatmap
plot_topic_words(tm, 8, RESULTS / "03_topic_words.png"); plt.show()
cross = tm.topic_category_crosstab(df["category"])
plot_heatmap(cross, "Share of each topic's articles by category", path=RESULTS / "03_topic_vs_category.png"); plt.show()
cross'''),
    md("## Interactive topic map and clustering\nArticles projected to 2-D by their topic mixtures. "
       "Mixed-topic articles sit between clusters; these are the articles a single label describes poorly."),
    code(r'''from src.utils.visualization import interactive_topic_map
fig = interactive_topic_map(W, tm.labels_, df["category"])
if fig is not None:
    fig.write_html(str(RESULTS / "03_topic_map.html")); fig.show()
df["topic_cluster"] = tm.cluster_documents()
mixed = (np.sort(W, axis=1)[:, -1] < 0.5).mean()
print(f"Articles whose dominant topic has < 50% weight (mixed coverage): {mixed:.1%}")'''),
    md("## Topic evolution over time\n**Important:** the BBC dataset has no publication dates, so real trend "
       "analysis is not possible with it. `topic_trends()` is implemented and unit-tested; below it is shown on "
       "a **simulated** timeline only to demonstrate the output format. Do not interpret these trends. Connect "
       "a dated source (e.g. an RSS feed) to use it for real."),
    code(r'''rng = np.random.default_rng(cfg.random_state)
sim_dates = pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 180, len(df)), unit="D")
trends = tm.topic_trends(sim_dates, freq="M")
print("SIMULATED DATES - format demonstration only")
display(trends.round(3))
print(tm.emerging_topics(trends))'''),
    md("## Findings\n*Fill in:* chosen method/k and why, which topics map cleanly to categories, which cut "
       "across categories (cross-cutting themes are what topic modeling adds beyond classification)."),
]

NOTEBOOKS["04_Language_Models"] = [
    header("04", "Language Models", "Summarization with quality checks, semantic search with embeddings, "
           "query expansion, and grounded content enhancement.", "10-11 (neural language models, generation)"),
    code(SETUP), code(DATA),
    code(r'''from src.language_models.summarizer import IntelligentSummarizer
from src.language_models.embeddings import SemanticSearchEngine
summ = IntelligentSummarizer(cfg.summarizer_model, use_transformers=cfg.use_transformers)
print("Summarizer backend:", summ.backend)'''),
    md("## Summarization\nWe compare extractive (TextRank + lead bias) and, if available, abstractive "
       "(DistilBART) summaries. ROUGE is measured against the lead-3 baseline because BBC has no reference "
       "summaries; `unsupported_numbers` lists numbers in a summary that never appear in the article (a "
       "hallucination check for the abstractive model)."),
    code(r'''rows = []
sample = test_df.sample(min(30, len(test_df)), random_state=cfg.random_state)
methods = ["extractive"] + (["abstractive"] if summ.abstractive is not None else [])
for text in sample["content"]:
    for method in methods:
        r = summ.summarize_article(text, "balanced", method=method)
        q = r["quality"]
        rows.append({"method": method, "compression": q["compression_ratio"], **q["rouge_vs_lead3"],
                     "unsupported_numbers": len(q["unsupported_numbers"]), "name_support": q["name_support_rate"]})
sq = pd.DataFrame(rows).groupby("method").mean().round(3)
sq.to_csv(RESULTS / "04_summary_quality.csv"); sq'''),
    code(r'''text = sample["content"].iloc[0]
print("ARTICLE:", text[:600], "...\n")
for kind in ["brief", "balanced", "detailed"]:
    print(f"{kind.upper()}:", summ.summarize_article(text, kind)["summary"], "\n")
print("HEADLINES:", summ.generate_headlines(text))'''),
    md("## Semantic search\nEmbeddings retrieve articles by meaning, not only shared keywords."),
    code(r'''search = SemanticSearchEngine(cfg.embedding_model, use_transformers=cfg.use_transformers)
search.encode_documents(df["content"].tolist(), df[["article_id", "category"]].to_dict("records"))
print("Embedding backend:", search.backend)
queries = {"mobile phone market": "Technology", "interest rate rise": "Business", "election campaign": "Politics",
           "film awards ceremony": "Entertainment", "injury before the final": "Sports"}
rows = []
for q, expected in queries.items():
    hits = search.semantic_search(q, top_k=5)
    precision = np.mean([h["category"] == expected for h in hits])
    rows.append({"query": q, "expected": expected, "precision@5": precision,
                 "expansion": ", ".join(search.expand_query(q, 4)), "top_hit": hits[0]["snippet"][:70]})
search_eval = pd.DataFrame(rows); search_eval.to_csv(RESULTS / "04_search_eval.csv", index=False)
print("Mean precision@5 (category match):", search_eval["precision@5"].mean().round(3))
search_eval'''),
    code(r'''similar = search.find_similar_articles(0, top_k=3)
print("Query article:", df["content"][0][:120]); display(pd.DataFrame(similar)[["score", "category", "snippet"]])
dups = search.find_near_duplicates(0.95)
print("Near-duplicate pairs by embedding (>= 0.95):", len(dups))'''),
    md("## Content enhancement\nEnhancements come only from the indexed collection (related coverage and entity "
       "background), so every added fact is traceable to a source article."),
    code(r'''from src.newsbot import NewsBot2System
bot = NewsBot2System(cfg)
bot.train(train_df)
bot.index_corpus(train_df)
enh = bot.enhancer.enhance_article(test_df["content"][0])
print("Related coverage:"); [print(" -", h["score"], h["snippet"][:90]) for h in enh["related_articles"]]
print("Entity background:", list(enh["entity_background"].items())[:3])
print("\nCollection insights:"); [print(" -", i) for i in bot.enhancer.generate_insights(bot.corpus)]'''),
    md("## Findings\n*Fill in:* extractive vs abstractive trade-offs (fluency vs. faithfulness), search "
       "precision, and examples where semantic search found relevant articles that keyword search would miss."),
]

NOTEBOOKS["05_Multilingual_Analysis"] = [
    header("05", "Multilingual Analysis", "Language detection, translation with quality checks, cross-lingual "
           "comparison, and cultural-context cues.", "11 (machine translation, multilingual NLP)"),
    code(SETUP),
    md("The BBC data is English-only, so this notebook uses `data/raw/multilingual_samples.csv`: 16 short "
       "team-written news-style paragraphs (4 events x English/Spanish/French/German). They are illustrative "
       "texts, not real reporting."),
    code(r'''from src.multilingual.language_detector import LanguageDetector
from src.multilingual.translator import Translator
samples = pd.read_csv(cfg.raw_dir / "multilingual_samples.csv")
det = LanguageDetector(cfg.supported_languages, cfg.language_confidence_threshold)
print("Detector backend:", det.backend)
res = [det.detect_language(t) for t in samples["text"]]
samples["detected"] = [r["language"] for r in res]
samples["confidence"] = [r["confidence"] for r in res]
print("Detection accuracy:", (samples["detected"] == samples["language"]).mean())
samples[["event", "language", "detected", "confidence"]]'''),
    md("## Short texts and mixed-language text\nDetection gets less reliable as text gets shorter; the "
       "`reliable` flag reflects that."),
    code(r'''rows = []
for n_words in [2, 4, 8, 16]:
    sub = [" ".join(t.split()[:n_words]) for t in samples["text"]]
    acc = np.mean([det.detect_language(s)["language"] == l for s, l in zip(sub, samples["language"])])
    rows.append({"words": n_words, "accuracy": acc})
display(pd.DataFrame(rows))
print(det.detect_mixed("Markets fell sharply on Monday. El gobierno anunció nuevas medidas para la economía."))'''),
    md("## Translation\nWith `requirements-llm.txt` installed, Helsinki-NLP MarianMT models translate offline and "
       "a back-translation similarity score estimates quality. Without them, the system returns a clearly "
       "labeled keyword *gist*, never presented as a translation."),
    code(r'''tr = Translator(cfg.translation_model_template, use_transformers=cfg.use_transformers, detector=det)
print("Translation backend:", tr.backend)
rows = []
for _, r in samples[samples["language"] != "en"].iterrows():
    out = tr.translate_text(r["text"], "en", r["language"])
    rows.append({"event": r["event"], "lang": r["language"], "method": out["method"],
                 "translation": out["translation"][:140], **{k: v for k, v in out["quality"].items() if k != "warning"}})
translations = pd.DataFrame(rows); translations.to_csv(RESULTS / "05_translations.csv", index=False)
translations'''),
    md("## Cross-lingual comparison\nDo the same events get the same category and tone in each language? "
       "Entities are compared on the original text because names survive translation."),
    code(r'''from src.utils.data_loading import load_dataset, train_test
from src.newsbot import NewsBot2System
df, _, IS_DEMO = load_dataset(cfg)
train_df, _ = train_test(df, cfg)
bot = NewsBot2System(cfg)
bot.train(train_df)
by_lang = {lang: g["text"].tolist() for lang, g in samples.groupby("language")}
comparison = bot.multilingual.analyze_cross_lingual(by_lang)
comparison["table"].to_csv(RESULTS / "05_cross_lingual.csv", index=False)
display(comparison["table"])
for pair, ov in comparison["entity_overlap"].items():
    print(pair, "Jaccard:", ov["jaccard"], "shared:", ov["shared"][:6])'''),
    code(r'''for _, r in samples[samples["event"] == "rate_rise"].iterrows():
    print(r["language"], bot.multilingual.extract_cultural_context(r["text"], r["language"])["markers_found"])'''),
    md("## Findings\n*Fill in:* detection accuracy and its short-text limit, translation quality, whether "
       "category/tone agree across languages, and limits (four languages, small sample, heuristic cultural cues)."),
]

NOTEBOOKS["06_Conversational_Interface"] = [
    header("06", "Conversational Interface", "Intent classification, slot extraction, context-aware "
           "follow-ups, and grounded responses over the analyzed collection.",
           "12 (conversational AI, NLU), 7-8 (intent classification, entity extraction)"),
    code(SETUP), code(DATA),
    code(r'''from src.newsbot import NewsBot2System
bot = NewsBot2System(cfg)
bot.train(train_df)
bot.index_corpus(df)
print("Indexed", len(bot.corpus), "articles")'''),
    md("## Intent accuracy on held-out queries\n`data/raw/intent_eval_queries.csv` was written separately from "
       "the seed utterances the intent model trains on, so this is an out-of-sample check."),
    code(r'''from src.utils.evaluation import intent_accuracy
evalq = pd.read_csv(cfg.raw_dir / "intent_eval_queries.csv")
ia = intent_accuracy(bot.conversation.intents, list(zip(evalq["query"], evalq["intent"])))
print("Intent accuracy:", ia["accuracy"])
pd.DataFrame(ia["errors"], columns=["query", "expected", "predicted"])'''),
    md("## Slot extraction"),
    code(r'''for q in ["Show me positive tech news from this week", "Compare Apple and Google coverage",
          "Top 3 negative politics stories about Blair"]:
    print(q, "->", bot.conversation.intents.extract_query_entities(q))'''),
    md("## A conversation with follow-ups\nEach turn shows the detected intent; follow-ups inherit filters "
       "from the previous turn."),
    code(r'''ctx = bot.new_conversation()
for q in ["Hi, what can you do?",
          "Show me technology news",
          "Only negative ones",
          "What about business?",
          "Summarize articles about oil prices",
          "Which category is most negative?",
          "Who is mentioned in politics news?",
          "How are Blair and Brown connected?",
          "What topics are in the news?",
          "Compare Microsoft and Google coverage",
          "How has sentiment changed over time?"]:
    reply = bot.ask(q, ctx)
    print(f"USER: {q}\n[intent={reply['intent']} conf={reply['confidence']} follow_up={reply['follow_up']}]")
    print("BOT:", reply["response"], "\n")'''),
    md("## Try it yourself\nUncomment to chat interactively (type `quit` to stop)."),
    code(r'''# ctx = bot.new_conversation()
# while (q := input("You: ")).strip().lower() not in {"quit", "exit"}:
#     print("NewsBot:", bot.ask(q, ctx)["response"])'''),
    md("## Findings\n*Fill in:* intent accuracy and confusions, which follow-ups work, and limitations "
       "(template responses, rule-based slots, English queries only)."),
]

NOTEBOOKS["07_System_Integration"] = [
    header("07", "System Integration", "Run the complete NewsBot 2.0 pipeline end to end, measure speed, "
           "produce reports, and run the automated tests.", "All modules"),
    code(SETUP), code(DATA),
    code(r'''from src.newsbot import NewsBot2System
from src.utils.evaluation import timer
times = {}
bot = NewsBot2System(cfg)
with timer(times, "train"):
    bot.train(train_df)
with timer(times, "index_corpus"):
    bot.index_corpus(df)
print("Backends in this environment:", bot.backends())
print("Timings (s):", times)'''),
    md("## Comprehensive analysis of one article"),
    code(r'''from src.utils.export import analysis_to_markdown, save_report
article = test_df["content"][3]
with timer(times, "analyze_one"):
    analysis = bot.analyze_article(article)
print(analysis_to_markdown(analysis))
save_report(analysis, RESULTS / "07_example_report.md")
save_report(analysis, RESULTS / "07_example_report.json", fmt="json")
print("\nComponent errors:", analysis["errors"] or "none")'''),
    md("## Batch performance"),
    code(r'''batch = test_df["content"].head(50).tolist()
with timer(times, "batch_50"):
    results = bot.batch_analysis(batch)
ok = sum(1 for r in results if not r["errors"])
print(f"{ok}/{len(batch)} articles fully analyzed; {times['batch_50'] / len(batch):.2f} s per article")
pd.Series(times).to_csv(RESULTS / "07_timings.csv")'''),
    md("## Robustness: edge cases"),
    code(r'''cases = {"empty": "", "very short": "Hi.", "unknown words": "zzzxxyqq qqqzzzxxx blorptang flimwatt",
         "spanish": "El gobierno anunció nuevas medidas para impulsar el crecimiento de la economía.",
         "html": "<p>Shares in <b>Vodafone</b> rose 5% after strong results.</p><p>Analysts were pleased.</p>",
         "very long": " ".join(test_df["content"].head(10))}
for name, text in cases.items():
    try:
        out = bot.analyze_article(text)
        print(f"{name:14s} OK  category={out.get('classification', {}).get('category')}  errors={list(out['errors'])}")
    except ValueError as exc:
        print(f"{name:14s} REJECTED (expected for invalid input): {exc}")'''),
    md("## Collection insights report"),
    code(r'''report = bot.generate_insights_report("comprehensive")
for line in report["insights"]:
    print("-", line)
print("\nKey players:", report["key_players"][:8])
from src.utils.export import to_json
to_json(report, RESULTS / "07_insights_report.json")'''),
    code(r'''from src.utils.visualization import plot_entity_network
plot_entity_network(bot.entities.graph, 30, path=RESULTS / "07_entity_network.png"); plt.show()'''),
    md("## Automated tests"),
    code(r'''r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], capture_output=True, text=True)
print(r.stdout[-2000:] or r.stderr[-2000:])'''),
    md("## Findings\n*Fill in:* end-to-end timings, which backends ran, robustness results, and what you "
       "would change for production (persistence, a dated news feed, monitoring)."),
]


def build():
    NB_DIR.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        for c in cells:  # nbformat stores source as a list of lines
            c["source"] = [line + "\n" for line in c["source"].split("\n")]
            c["source"][-1] = c["source"][-1].rstrip("\n")
        nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                          "name": "python3"},
                                           "language_info": {"name": "python"},
                                           "colab": {"provenance": []}},
              "nbformat": 4, "nbformat_minor": 5}
        for i, c in enumerate(cells):
            c["id"] = f"{name[:2]}-{i:02d}"
        (NB_DIR / f"{name}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
        print("wrote", name)


if __name__ == "__main__":
    build()
