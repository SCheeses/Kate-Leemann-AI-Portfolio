# Reference run: classical backends only (11 Dec 2026)

These results come from running notebooks 01–07 on the real BBC CSV in an environment **without spaCy, NLTK data, or transformers**. Every component therefore used its classical fallback:

| Component | Backend in this run |
|---|---|
| Lemmatization | rule-based suffix lemmatizer (not spaCy) |
| Sentiment | built-in mini-lexicon (not VADER) |
| NER | lowercase gazetteer + "mr/mrs" honorific rule (not spaCy) |
| Summaries | extractive TextRank |
| Embeddings | TF-IDF + LSA |
| Language ID | weighted function-word profiles |
| Translation | glossary gist (no real translation) |

They show that the pipeline runs end to end on the real data and give a classical baseline. The **headline results should come from the full Colab run** (spaCy, VADER, transformers), saved to `data/results/`. Files that contain BBC article text (misclassified examples, example reports, search snippets, processed data) are deliberately excluded, following the midterm's no-redistribution practice.
