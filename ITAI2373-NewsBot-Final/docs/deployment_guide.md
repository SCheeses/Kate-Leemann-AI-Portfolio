# NewsBot 2.0 — Installation and Deployment Guide

## 1. Requirements

- Python 3.10–3.12; CPU is sufficient (a GPU only speeds up the optional transformer models)
- About 1 GB of disk for spaCy and optional transformer weights
- `BBC News Train.csv` from https://www.kaggle.com/competitions/learn-ai-bbc/data (accept the competition terms; the file is not redistributed in this repository)

## 2. Google Colab (recommended for grading)

Open any notebook in `notebooks/` and run all cells. The setup cell:
1. clones `SCheeses/Kate-Leemann-AI-Portfolio`,
2. installs `requirements.txt` (and `requirements-llm.txt` when `INSTALL_LLM = True`),
3. downloads `en_core_web_sm` and the NLTK resources.

Upload the CSV to `/content/` or to `ITAI2373-NewsBot-Final/data/raw/`.

## 3. Local installation (macOS / Linux / Windows)

```sh
git clone https://github.com/SCheeses/Kate-Leemann-AI-Portfolio.git
cd Kate-Leemann-AI-Portfolio/ITAI2373-NewsBot-Final
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-llm.txt   # optional: transformers backends
python -m spacy download en_core_web_sm
python -m nltk.downloader punkt punkt_tab stopwords wordnet vader_lexicon
cp "/path/to/BBC News Train.csv" data/raw/
python -m pytest -q                   # expect all tests to pass
```

Then open the notebooks with Jupyter or VS Code, selecting the `.venv` interpreter as the kernel.

## 4. Configuration

Edit `config/settings.py` or set environment variables:

| Variable | Default | Effect |
|---|---|---|
| `NEWSBOT_DATASET` | (search) | Absolute path to the BBC CSV |
| `NEWSBOT_USE_TRANSFORMERS` | `1` | `0` forces classical backends (fast, offline) |
| `NEWSBOT_N_TOPICS` | `10` | Topic count when not using the selection step |
| `NEWSBOT_TOPIC_METHOD` | `lda` | `lda` or `nmf` |
| `NEWSBOT_LOW_CONFIDENCE` | `0.55` | Below this confidence an article is flagged for review |
| `NEWSBOT_DEMO` | unset | `1` uses synthetic data if the CSV is missing (for code checks only) |

Optional API keys go in `config/.env` (template: `config/api_keys_template.txt`). The project needs none to run.

## 5. Using NewsBot from Python

```python
import sys; sys.path.insert(0, "ITAI2373-NewsBot-Final")
from config.settings import NewsBotConfig
from src.utils.data_loading import load_dataset, train_test
from src.newsbot import NewsBot2System

cfg = NewsBotConfig()
df, report, _ = load_dataset(cfg)
train_df, test_df = train_test(df, cfg)

bot = NewsBot2System(cfg)
bot.train(train_df)
bot.index_corpus(df)          # enables chat, search, enhancement, insights
print(bot.analyze_article(test_df["content"][0])["classification"])
print(bot.ask("Show me negative business news")["response"])
```

`bot.classifier.save("data/models/classifier.pkl")` persists the classifier; load it with `AdvancedNewsClassifier.load(...)`. Only load pickle files you created yourself.

## 6. Production considerations

This is a prototype. Before serving real users:

- **Serving:** wrap `NewsBot2System` in a web API (Flask or FastAPI). Load models once at start-up and keep one `ConversationContext` per user session.
- **Persistence:** store the indexed corpus, embeddings, and graph (for example Parquet + a vector index) instead of rebuilding them on start-up.
- **Throughput:** use `nlp.pipe` batching (already used in `index_corpus`), a GPU for the transformer backends, and asynchronous batch jobs for large collections.
- **Monitoring:** log the confidence distribution and the review-queue share. A rising review share signals drift (new topics or sources).
- **Data:** add a dated, multi-publisher feed and re-evaluate on it. Re-check calibration after retraining.
- **Security:** keep keys in environment variables. Never unpickle untrusted model files.

## 7. Maintenance scripts

| Script | Purpose |
|---|---|
| `scripts/build_notebooks.py` | Regenerate `notebooks/*.ipynb` from reviewed source (clears outputs) |
| `scripts/smoke_test_notebooks.py` | Run every notebook on synthetic data to catch broken cells |
| `scripts/generate_api_reference.py` | Rebuild `docs/api_reference.md` from docstrings |

> **Note:** running `build_notebooks.py` overwrites executed notebooks. Run it before your final Colab run, not after.
