# NewsBot 2.0: News Intelligence System

**ITAI 2373 Final Project | Team LeemannTaylor | Kate Leemann and Roderick Taylor**

[Kate's portfolio](https://github.com/SCheeses/Kate-Leemann-AI-Portfolio) · [Roderick's portfolio](https://github.com/RTaylor89/RTaylor89-Roderick_Taylor-AI-Portfolio) · Midterm: [`../ITAI2373-NewsBot-Midterm`](../ITAI2373-NewsBot-Midterm)

NewsBot 2.0 grows our midterm classifier into a news analysis platform for editors and media-monitoring analysts. It sorts articles into sections with calibrated confidence and explanations, discovers themes, tracks tone, maps who is connected to whom, summarizes, searches by meaning, works across languages, and answers plain-English questions about a collection. It is a prototype that keeps a person in the loop. It is not an autonomous publishing system.

## What's new since the midterm

| Midterm | NewsBot 2.0 |
|---|---|
| One notebook | Modular package (`src/`), 7 focused notebooks, 75 automated tests |
| Best single model (SVM), probability by SVC | Calibrated **soft-voting ensemble**, secondary labels, **human-review routing**, term-level **explanations**, calibration error and review-queue analysis |
| Entity counts and co-occurrence | **Relation extraction** and a **knowledge graph** with connection queries |
| VADER per article | Sentence-level confidence, **entity-level tone**, emotion cues, **trend and anomaly** tracking |
| (none) | **LDA / NMF topic modeling** with coherence-based model selection |
| (none) | **Summarization** (extractive + optional abstractive) with hallucination checks; **semantic search** and query expansion |
| (none) | **Language detection**, **translation** with quality indicators, **cross-lingual comparison** |
| (none) | **Conversational interface**: 11 intents, slot filling, follow-up context |

## Quick start

**Colab (recommended):** open any notebook in [`notebooks/`](notebooks/), upload `BBC News Train.csv` to `/content/`, and choose *Runtime → Run all*. The first cell clones this repository and installs everything.

**Local:**

```sh
cd ITAI2373-NewsBot-Final
python -m pip install -r requirements.txt            # + requirements-llm.txt for transformer backends
python -m spacy download en_core_web_sm
python -m nltk.downloader punkt punkt_tab stopwords wordnet vader_lexicon
python -m pytest -q
```

```python
from src.newsbot import NewsBot2System
bot = NewsBot2System()
bot.train(train_df); bot.index_corpus(df)
bot.analyze_article(text)                    # full report for one article
bot.ask("Show me negative business news")    # conversational query
```

Full instructions: [`docs/deployment_guide.md`](docs/deployment_guide.md). Non-technical usage: [`docs/user_guide.md`](docs/user_guide.md).

## Repository layout

```text
ITAI2373-NewsBot-Final/
├── README.md
├── requirements.txt / requirements-llm.txt
├── config/            settings.py (all parameters), api_keys_template.txt
├── src/
│   ├── newsbot.py               # NewsBot2System: integrates every component
│   ├── data_processing/         # text_preprocessor, feature_extractor, data_validator
│   ├── analysis/                # classifier, topic_modeler, sentiment_analyzer, ner_extractor
│   ├── language_models/         # summarizer, embeddings (semantic search), generator (enhancement)
│   ├── multilingual/            # language_detector, translator, cross_lingual_analyzer
│   ├── conversation/            # intent_classifier, query_processor, response_generator
│   └── utils/                   # evaluation, visualization, export, data_loading, deps, demo_data
├── notebooks/         01_Data_Exploration … 07_System_Integration
├── tests/             test_preprocessing, test_classification, test_topic_modeling, test_integration
├── data/              raw/ (multilingual samples, intent eval set; BBC CSV git-ignored), processed/, models/, results/
├── docs/              technical_documentation, user_guide, api_reference, deployment_guide, individual_contributions
├── reports/           submitted deliverables: PDFs and presentation (see reports/README.md)
└── scripts/           build_notebooks, smoke_test_notebooks, generate_api_reference
```

## Course alignment

| Rubric item | Where |
|---|---|
| Topic modeling (LDA/NMF, evolution, visualization, clustering) | `src/analysis/topic_modeler.py`, notebook 03 |
| Language models (summarization, enhancement, semantic search, query expansion) | `src/language_models/`, notebook 04 |
| Multilingual (detection, translation, cross-lingual, cultural context) | `src/multilingual/`, notebook 05 |
| Conversational interface (intents, multi-part queries, context, responses) | `src/conversation/`, notebook 06 |
| Enhanced classification, sentiment evolution, entity relationships | `src/analysis/`, notebooks 02 and 07 |
| Modules 1–12 | Preprocessing (2), TF-IDF (3–4), POS/syntax (5–6, relation extraction), sentiment (6–7), classification (7–8), NER (8), topics (9), neural LMs (10), translation (11), conversational AI (12) |

## Results

Two runs on the real BBC data:
- **Full run (14 Dec 2026, local Mac):** spaCy lemmas and NER, plus VADER sentiment. Outputs are in `data/results/` and in the executed notebooks.
- **Classical reference run (11 Dec 2026):** no spaCy, VADER, or transformers ([details](data/results/reference_classical_backends/README.md)).

Neither run used the optional transformer backends, so summaries are extractive and embeddings use TF-IDF + LSA.

| Measure (BBC holdout n=288 unless noted) | Classical reference run | Full run (spaCy + VADER) |
|---|---:|---:|
| Model chosen by CV macro F1 | ensemble (CV 0.9746) | ensemble (CV 0.9775) |
| Holdout accuracy / macro F1 (midterm SVM: 0.9757 / 0.9740) | 0.9583 / 0.9554 | **0.9653 / 0.9629** |
| Technology recall (midterm: 0.9149) | 0.9149 | **0.9362** |
| Expected calibration error | 0.042 | 0.044 |
| Review threshold 0.6: auto-routed share / accuracy on it | 95.1% / 98.5% | 95.8% / 98.6% |
| Errors that the review flag would have caught | 8 of 12 | 5 of 10 |
| Topic model (by UMass coherence) | NMF, k=5, coherence −1.13, diversity 0.98 | LDA, k=5, coherence −1.03, diversity 0.90 |
| Extractive summary ROUGE-L vs lead-3 / unsupported numbers | 0.651 / 0 | 0.651 / 0 |
| Semantic search precision@5 (5 probe queries) | 0.96 | 0.96 |
| Language detection (16 team-written samples) | 15/16 | 15/16 |
| Intent accuracy (27 held-out queries) | 0.815 | 0.815 |
| Full single-article analysis time | 0.3 s | 0.2 s |

**How this compares with the midterm.** On the same 288 test articles, the ensemble made 10 errors to the midterm SVM's 7. It was chosen by cross-validation on the training data before the test set was scored, and a difference of three articles is within normal variation for a test set this size. What 2.0 adds is visible in the errors:

- The review flag sent half of them to a person.
- In all 5 flagged cases, the correct section was NewsBot's second choice.
- Overall, the correct section was NewsBot's first or second choice for 284 of 288 articles (98.6%).
- Confidence is well calibrated: it tracks actual accuracy within about 4 points.
- The five discovered topics line up closely with the five BBC sections.

## Evaluation honesty and limits

- The BBC holdout is the midterm's, and it already informed midterm error analysis. Scores on it are **comparisons, not unbiased estimates**.
- BBC data is undated, English, single-publisher, and from 2004–2005. Trend features are implemented and tested, but they cannot be evaluated on BBC data. Notebook 03 shows them on a clearly labeled simulated timeline only.
- Tone measures wording. Relations and co-mentions are candidates, not facts. The "glossary gist" fallback is labeled as not a translation.
- Every heavy dependency has a classical fallback. `bot.backends()` and each report show which one ran.

See [`docs/technical_documentation.md`](docs/technical_documentation.md) §8 for the full list.

## Contributions and assistance

Kate Leemann and Roderick Taylor contributed equally, with shared responsibilities (details: [`docs/individual_contributions.md`](docs/individual_contributions.md)). We used Claude (Anthropic) as a coding assistant to help scaffold the package from our midterm code, write tests, and draft documentation. We reviewed, ran, and revised all of it ourselves.

## Data and references

- [BBC News Classification](https://www.kaggle.com/competitions/learn-ai-bbc/data): not redistributed. Download it and accept its terms.
- `data/raw/multilingual_samples.csv` and `intent_eval_queries.csv`: team-written illustrative texts, not real reporting.
- Libraries: scikit-learn, spaCy, NLTK/VADER, networkx, pandas, matplotlib, plotly; optional Hugging Face transformers, sentence-transformers, MarianMT, langdetect.
- Full references: [`docs/technical_documentation.md`](docs/technical_documentation.md) §10.
