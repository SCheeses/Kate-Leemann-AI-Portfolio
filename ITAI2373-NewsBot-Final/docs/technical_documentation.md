# NewsBot 2.0 — Technical Documentation

**ITAI 2373 Final Project | Team LeemannTaylor | Kate Leemann and Roderick Taylor**

This is the source document for [`reports/FP_TechnicalDoc_KateLeemann_LeemannTaylor_ITAI2373.pdf`](../reports/FP_TechnicalDoc_KateLeemann_LeemannTaylor_ITAI2373.pdf). Results come from two runs on the BBC data: the full run (spaCy + VADER, `data/results/`) and a classical-backend reference run (`data/results/reference_classical_backends/`). Neither used the optional transformer backends.

---

## 1. Purpose and scope

NewsBot 2.0 extends the midterm NewsBot from a single-article classifier into a news intelligence system with four modules:

| Module | Capability | Main code |
|---|---|---|
| A. Content analysis | Calibrated multi-model classification with confidence, review routing, and explanations; LDA/NMF topic discovery; sentiment with emotion and entity-level tone; entity relationships and knowledge graph | `src/analysis/` |
| B. Language understanding and generation | Extractive and abstractive summaries with quality checks; semantic search; query expansion; grounded enhancement and insights | `src/language_models/` |
| C. Multilingual intelligence | Language detection with confidence and code-switching; translation with quality indicators; cross-lingual comparison; cultural-context cues | `src/multilingual/` |
| D. Conversational interface | Intent classification, slot extraction, follow-up context, templated grounded responses | `src/conversation/` |

**Intended users:** editors and media-monitoring analysts who review results, not fully automated publishing. **Out of scope:** fact verification, real-time ingestion, and production deployment at scale.

## 2. Architecture

```
            ┌───────────────────────── NewsBot2System (src/newsbot.py) ─────────────────────────┐
 article ─► │ validate ─► detect language ─► (translate) ─► preprocess (spaCy lemmas, once)      │
            │     │                                                                             │
            │     ├─► AdvancedNewsClassifier ─► category, confidence, secondary, review flag    │
            │     ├─► TopicModeler ───────────► topic mixture                                    │
            │     ├─► SentimentEvolutionTracker ► tone, emotions, entity-level tone              │
            │     ├─► EntityRelationshipMapper ─► entities, candidate relations (one spaCy parse)│
            │     ├─► IntelligentSummarizer ────► summary + quality, headlines                   │
            │     └─► ContentEnhancer ──────────► related coverage, entity background            │
            │                                                                                    │
 corpus ──► │ index_corpus(): sentiment, topics, entities ─► SemanticSearchEngine + knowledge graph│
            │                                                                                    │
 question ► │ QueryProcessor: IntentClassifier ─► context merge ─► execute ─► ResponseGenerator  │
            └────────────────────────────────────────────────────────────────────────────────────┘
```

**Design principles**

1. **Graceful degradation.** Each heavy dependency has a classical fallback (table in §6). `NewsBot2System.backends()` reports which one ran, and every result records it, so a reader always knows how a number was produced.
2. **Failure isolation.** `analyze_article` runs each component in a guarded block. A failing component appears under `errors` and the rest of the analysis still completes (tested in `test_component_failure_is_isolated`).
3. **Parse once.** A single spaCy parse per article serves NER, relation extraction, and the knowledge graph. Indexing uses `nlp.pipe` batching.
4. **Grounded generation.** Summaries are extractive by default. Abstractive summaries are checked for numbers that do not appear in the source. Enhancements and chat answers come only from the indexed collection.
5. **Midterm continuity.** Same cleaning, duplicate removal, and stratified 80/20 split (seed 42), so results compare directly with the midterm.

## 3. Data

| Item | Value |
|---|---|
| Source | BBC News Classification (Kaggle `learn-ai-bbc`), `BBC News Train.csv` (not redistributed) |
| Cleaning | Missing, empty, conflicting-label, and exact-duplicate rows removed (`DataValidator`) |
| Size | 1,490 rows → 1,440 articles; 1,152 train / 288 test (midterm manifest) |
| Categories | Business, Entertainment, Politics, Sports, Technology |
| Multilingual samples | `data/raw/multilingual_samples.csv`: 16 team-written paragraphs (4 events × EN/ES/FR/DE) |
| Intent evaluation | `data/raw/intent_eval_queries.csv`: 27 queries written separately from the training seeds |

**Known data limits:** BBC articles are historical, single-publisher, English-only, and **undated**. Temporal features (topic and sentiment trends, anomalies) are implemented and unit-tested, but they cannot be evaluated on BBC data. Notebook 03 demonstrates the output format on a clearly labeled simulated timeline only.

## 4. Components

### 4.1 Preprocessing (`text_preprocessor.py`)
The midterm corrections are kept: HTML parsing that preserves word boundaries, contraction expansion, contextual spaCy lemmas, kept negation ("not", "no", "nor"), and original text for NER, sentiment, and syntax. The headline line counts as its own sentence for summarization. `normalize_for_language` keeps accented letters for non-English text.

### 4.2 Classification (`classifier.py`)
- **Models:** Multinomial NB (α=0.1), Logistic Regression (C=10), and LinearSVC wrapped in `CalibratedClassifierCV`, plus a **soft-voting ensemble** of the three. TF-IDF (1–2-grams, sublinear TF, up to 5,000 features) is fit inside each CV fold.
- **Selection:** grid search on the training set only, scored by macro F1. The test set is evaluated once, after selection.
- **Outputs:** primary category, calibrated confidence, two ranked alternatives, a *secondary category* when its probability ≥ 0.25 (articles that span two sections), and `needs_review` when confidence < 0.55 (configurable).
- **Explanations:** for each term in the article, contribution = TF-IDF weight × (class coefficient − mean of the other classes' coefficients), from a logistic regression on the same features. The highest positive contributions are reported.
- **Safety:** text with no known vocabulary is rejected instead of being assigned an intercept-driven class (midterm fix).

| Metric (BBC holdout, n=288) | Midterm SVM | 2.0 classical reference run* | 2.0 full run (spaCy + VADER) |
|---|---:|---:|---:|
| Accuracy | 0.9757 | 0.9583 | 0.9653 |
| Macro F1 | 0.9740 | 0.9554 | 0.9629 |
| Technology recall | 0.9149 | 0.9149 | 0.9362 |
| Expected calibration error | n/a | 0.042 | 0.044 |
| Threshold 0.6: auto-routed share / accuracy on that share | n/a | 95.1% / 98.5% | 95.8% / 98.6% |
| Errors caught by the review flag (confidence < 0.55) | n/a | 8 of 12 | 5 of 10 |
| Correct section in first or second choice | n/a | n/a | 284 / 288 (98.6%) |

Full-run CV macro F1 on the training data: ensemble 0.9775, logistic regression 0.9764, naive Bayes 0.9753, calibrated SVM 0.9747. The ensemble was selected on CV before the test set was scored. It made 10 test errors versus the midterm SVM's 7, a gap of three articles that is within normal variation for n=288. In the full run, all 5 flagged errors had the correct section as the secondary label.

\*Rule-based lemmatizer instead of spaCy; see `data/results/reference_classical_backends/`. CV macro F1 in that run: ensemble 0.9746, logistic regression 0.9743, naive Bayes 0.9737, calibrated SVM 0.9721. Most remaining errors are articles that genuinely span sections (games companies, BBC governance, EU fraud). The review flag caught 8 of the 12 errors, and in 7 of those 8 the correct section was the secondary label, which is the behaviour the review design is meant to produce.

Sources: `02_model_comparison_cv.csv`, `02_per_class_metrics.csv`, `02_review_queue_tradeoff.csv`.

### 4.3 Topic modeling (`topic_modeler.py`)
LDA (on word counts) and NMF (on TF-IDF) are both supported. The number of topics is chosen from {5, 8, 10, 12, 15} by **UMass coherence** (computed in-house, no gensim) with **topic diversity** as a tie-breaker. LDA perplexity is also reported. Topic modeling adds stop words ("not", "mr", "said") that classification keeps. Outputs: topic table, topic-versus-category crosstab, per-article topic mixture, dominant-topic clusters, an interactive 2-D map, and `topic_trends` / `emerging_topics` for dated data.

*Classical reference run:* NMF with k=5 had the best coherence (−1.13) and diversity (0.98). Its topics are labour/election/blair, game/win/england, bn/growth/economy, film/award/best, and mobile/phone/people, closely matching the five sections. Only 5% of articles have a dominant topic below 50% weight. *Full run (spaCy lemmas):* LDA with k=5 had the best coherence (−1.03, diversity 0.90). Its themes are film/award, government/election/labour, people/phone/technology, win/game/play, and year/bn/company. 7.2% of articles are mixed-topic. Note that `NewsBot2System` uses the configured default (`n_topics=10`) unless you pass the selected k in `config/settings.py`.

### 4.4 Sentiment (`sentiment_analyzer.py`)
VADER compound score with the midterm thresholds (±0.05). New: sentence-agreement confidence, subjectivity (1 − neutral share), most positive and most negative sentence, emotion-keyword rates (exploratory lexicon), **entity-level (aspect) tone**, weekly or monthly trend aggregation, and rolling z-score anomaly detection. An optional transformer sentiment model can be added for comparison.

### 4.5 Entities and relationships (`ner_extractor.py`)
spaCy NER (PERSON, ORG, GPE, LOC, DATE, MONEY, EVENT, PRODUCT, NORP). Candidate relations are subject–verb–object and subject–verb–preposition–object triples whose ends overlap entities, plus appositive roles ("X, chief executive of Y"), with negation flagged. A **networkx knowledge graph** links entities that are co-mentioned (edges weighted by article count, with relation labels attached). `key_players` ranks entities by weighted degree. `find_entity_connections` returns direct links, shared neighbours, and shortest paths, and partial names ("Blair") resolve to the most-mentioned matching node. Co-mention is association in coverage, not proof of a real relationship.

### 4.6 Summarization (`summarizer.py`)
- **Extractive:** TextRank (PageRank over TF-IDF sentence similarity) blended 70/30 with a lead-position prior. Lengths are 1, 3, or 5 sentences (brief, balanced, detailed).
- **Abstractive (optional):** `sshleifer/distilbart-cnn-12-6`.
- **Multi-document:** centrality + lead + optional topic focus, with redundancy filtering (cosine < 0.5 to already chosen sentences).
- **Quality:** compression ratio, ROUGE-1/2/L against lead-3 (BBC has no reference summaries), **unsupported numbers** (numbers in the summary that are absent from the source), and name support rate. The name check relies on capitals, so it is uninformative on the lowercase BBC text.
- **Lowercase text:** the Kaggle BBC text is all lowercase, so sentence splitting cannot rely on capital letters. It splits on terminal punctuation and protects abbreviations and initials (regression test `test_split_sentences_lowercase_bbc_text`). The reference run found this bug: before the fix, every article was treated as one sentence.
- *Classical reference run (30 test articles):* compression 0.21, ROUGE-1/2/L vs lead-3 0.68 / 0.61 / 0.65, zero unsupported numbers. The abstractive comparison needs `requirements-llm.txt`. It was not part of the recorded runs.

### 4.7 Semantic search (`embeddings.py`)
`all-MiniLM-L6-v2` sentence embeddings when available, otherwise TF-IDF + truncated SVD (LSA, 150 dimensions). Cosine search with metadata filters, similar-article lookup, near-duplicate detection, k-means story clustering, and **query expansion** from the LSA term space. Classical reference run: mean precision@5 = 0.96 on five category-probing queries. Query expansion returned sensible neighbours (e.g. "injury before the final" → ankle; "film awards ceremony" → nomination). 130 article pairs had embedding similarity ≥ 0.95, mostly follow-up stories (e.g. the WorldCom trial series). The full run gave the same result (0.96), because both runs used the TF-IDF + LSA backend.

### 4.8 Multilingual (`src/multilingual/`)
- **Detection:** `langdetect` when installed, otherwise a function-word profile in which each word is weighted by 1 / (number of languages that share it), plus accent cues. The result is reported as `reliable` only when confidence ≥ 0.5 and the text has at least 5 words. Per-sentence detection reveals code-switching.
- **Translation:** Helsinki-NLP MarianMT (`opus-mt-{src}-{tgt}`), sentence by sentence, with length ratio and **back-translation similarity**. Without transformers, the translator returns a *glossary gist* explicitly labeled as not a translation, and downstream English analyzers skip it.
- **Cross-lingual analysis:** per-language category, tone, and entity profiles, with entity-overlap Jaccard scores between languages (entities are taken from the original text because names survive translation). Cultural-context cues (institutions, currencies, date formats) are heuristic aids for analysts.
- Built-in detector: 15/16 samples correct. The miss was one French paragraph detected as Italian, and French confidence was lowest overall (0.35–0.54), because French function words overlap with Italian and Spanish. The `reliable` flag correctly marked those low-confidence cases. The full run used the same built-in detector (15/16). MarianMT translation requires `requirements-llm.txt`; without it, translations are labeled glossary gists and are not analyzed as English.

### 4.9 Conversational interface (`src/conversation/`)
- **Intents (11):** search, summarize, sentiment, classify, compare, relationship, topics, trends, translate, entities, help. A word + character n-gram TF-IDF logistic regression is trained on built-in seed utterances, and high-precision keyword rules override it.
- **Slots:** sentiment, categories, timeframe, language, result limit, named entities, topic phrase.
- **Context:** short or vague follow-ups ("only negative ones", "what about business?") inherit the previous intent and filters. Each user or session gets its own `ConversationContext`.
- **Responses:** templates that state only what the analysis returned, add caveats where needed (tone is not truth, co-mention is not causation), and suggest a next question.
- **Held-out intent accuracy:** 0.815 (22/27) with the classical backend. Errors: "sum up…" → search, "overall tone…" → summarize, "subjects keep coming up" → entities, "themes dominate" → sentiment, "coverage of the World Cup" → trends. The seed set was deliberately **not** tuned on these queries, to keep the estimate honest.

## 5. Testing and quality

| Check | What it covers | Command |
|---|---|---|
| Unit and integration tests (75) | Midterm preprocessing regressions, validator, classifier confidence and explanations, OOV rejection, persistence, topic metrics and trends, summarization and ROUGE, search filters, entity graph, sentiment anomalies, language detection, translation labeling, intents, slots, follow-ups, failure isolation | `python -m pytest -q` |
| Notebook smoke test | Every notebook code cell runs end to end on synthetic data | `python scripts/smoke_test_notebooks.py` |
| API reference | Generated from docstrings, so it stays in sync with the code | `python scripts/generate_api_reference.py` |

The tests use a synthetic corpus (`src/utils/demo_data.py`) and check *behavior*. Their scores are never reported as accuracy.

## 6. Backends and configuration

| Component | Preferred backend | Fallback |
|---|---|---|
| Lemmatization | spaCy `en_core_web_sm` | rule-based suffix lemmatizer |
| Sentiment | NLTK VADER | built-in mini-lexicon with negation |
| NER | spaCy | regex/capitalization heuristics |
| Summaries | DistilBART + extractive | extractive TextRank |
| Embeddings | sentence-transformers MiniLM | TF-IDF + LSA |
| Language ID | langdetect | weighted function-word profiles |
| Translation | MarianMT | labeled glossary gist |

All settings live in `config/settings.py` (`NewsBotConfig`). Common overrides: `NEWSBOT_N_TOPICS`, `NEWSBOT_TOPIC_METHOD`, `NEWSBOT_LOW_CONFIDENCE`, `NEWSBOT_USE_TRANSFORMERS=0` (fast classical-only run), `NEWSBOT_DATASET` (CSV path), `NEWSBOT_DEMO=1` (synthetic data when the CSV is missing). See `docs/deployment_guide.md` for installation and `docs/api_reference.md` for every class and function.

## 7. Performance

Classical reference run (CPU): training 7.7 s (1,152 articles), corpus indexing 19 s (1,440 articles), 0.3 s for a full single-article analysis, and 0.02 s per article in batch mode. spaCy parsing will dominate the full run's indexing time (roughly linear in article count). Full run on a Mac mini (spaCy + VADER): training 15.5 s, indexing 1,440 articles 57 s (spaCy NER parsing dominates), 0.2 s for a full single-article analysis, and 0.05 s per article in batch mode. Transformer backends add model download time on first use and are much faster on a GPU runtime.

## 8. Limitations and ethics

- **Evaluation:** the BBC holdout already informed midterm error analysis, so final scores on it are comparisons, not unbiased estimates. A new, independent, dated dataset is the most important next step.
- **Data:** BBC 2004–2005, a single publisher in a single language, all lowercase (which weakens NER and sentence cues; spaCy still finds entities, as in the midterm). 32 near-duplicate pairs (TF-IDF cosine > 0.9) remain, and 9 of them span the train/test split, which can inflate holdout scores slightly. Unsupported topics (e.g. health) are still forced into one of the five classes unless confidence falls below the review threshold.
- **Lowercase NER:** spaCy's small English model makes some type errors on the lowercase BBC text (e.g. "eu" tagged PERSON). Counts by entity type are approximate.
- **Lexicon methods:** VADER and the emotion lexicon measure wording, not events. They miss sarcasm and target attribution.
- **Relations and graph:** heuristic, no coreference or alias resolution ("IBM" vs. its full name). Co-occurrence is not causation.
- **Translation:** MarianMT quality varies by language pair. Back-translation similarity is a proxy, not human judgment.
- **Bias:** a single publisher's framing is learned as "normal". Tone differences between categories reflect writing conventions as well as content.
- **Responsible use:** keep a human in the loop for low-confidence predictions (`needs_review`) and for any decision about people named in coverage.

## 9. Future work

A dated news source (RSS or API) to enable real trend analysis; fine-tuning a transformer classifier (bonus research extension); entity linking to Wikidata; a Flask front end (bonus); and human evaluation of summaries and translations.

## 10. References

BBC News Classification dataset (Kaggle); scikit-learn; spaCy; NLTK/VADER (Hutto & Gilbert, 2014); Mihalcea & Tarau (2004), *TextRank*; Blei, Ng & Jordan (2003), *LDA*; Mimno et al. (2011), *UMass coherence*; Reimers & Gurevych (2019), *Sentence-BERT*; Tiedemann & Thottingal (2020), *OPUS-MT*; Lewis et al. (2020), *BART*; Guo et al. (2017), *On Calibration of Modern Neural Networks*.
