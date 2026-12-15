# NewsBot 2.0 — User Guide

This guide is for non-technical users: editors, analysts, and reviewers who want to use NewsBot without reading the code.

## What NewsBot does

| You want to… | NewsBot gives you |
|---|---|
| Sort incoming articles | A suggested section (Business, Entertainment, Politics, Sports, Technology), how confident it is, and the words that drove the decision |
| Read faster | A 1-, 3-, or 5-sentence summary and draft headlines |
| See the tone of coverage | Positive / neutral / negative tone, the most positive and negative sentences, and the tone around each person or company |
| Find themes | The main topics running through a collection, including themes that cross sections |
| Understand who is involved | People, organizations, and places, and how they connect across articles |
| Work across languages | The language of an article and an English translation (when translation models are installed) |
| Ask questions | Plain-English questions such as "Show me negative business news" |

NewsBot **suggests**; a person decides. When NewsBot is unsure, it says so (see "Low confidence" below).

## Getting started (Google Colab, no installation)

1. Open a notebook from the `notebooks/` folder on GitHub and choose **Open in Colab** (or upload it at colab.research.google.com).
2. Upload `BBC News Train.csv` using Colab's file panel (folder icon on the left) so that it is at `/content/BBC News Train.csv`.
3. Choose **Runtime → Run all**. The first cell downloads the project and installs everything (about 3–5 minutes).
4. Results appear under each cell and are saved to `data/results/`.

| Notebook | Use it to |
|---|---|
| 01 Data Exploration | See what is in the dataset |
| 02 Advanced Classification | Train and check the section classifier |
| 03 Topic Modeling | Discover themes |
| 04 Language Models | Summaries and semantic search |
| 05 Multilingual Analysis | Language detection and translation |
| 06 Conversational Interface | Chat with NewsBot |
| 07 System Integration | Full analysis reports for any article |

## Analyzing one article

In notebook 07, replace the article text and run the cell:

```python
analysis = bot.analyze_article("""Paste the article here...""")
print(analysis_to_markdown(analysis))
```

You get a short report: language, section and confidence, key words, tone, summary, entities, likely relationships, topics, and related coverage from the collection.

## Asking questions

In notebook 06, use `bot.ask("your question", ctx)`. Examples:

| Question | What happens |
|---|---|
| Show me positive tech news | Lists matching articles with their tone |
| Only negative ones | Keeps "tech" and switches to negative tone |
| What about business? | Same filters, different section |
| Summarize articles about oil prices | One combined summary of the most relevant articles |
| Which category is most negative? | Average tone per section |
| Who is mentioned in politics news? | The most frequent people |
| How are Blair and Brown connected? | Shared articles, shared contacts, and the shortest link |
| Compare Microsoft and Google coverage | Article counts, tone, and sections side by side |
| What topics are in the news? | The main themes and their key words |
| Classify: (paste article) | Section, confidence, and key words |
| Translate: (paste text) | Detected language and English translation |
| help | A list of things to try |

## Reading the results

- **Confidence** is a probability between 0% and 100%. Below 55%, the article is marked **needs review**: send it to a person.
- **Secondary category** appears when an article plausibly belongs to two sections (e.g. a technology company's earnings).
- **Tone** runs from −1 (very negative) to +1 (very positive) and describes *wording*, not whether events are good or bad. A report of a tragedy is negative in tone even when it is accurate and balanced.
- **Relationships** come from sentence structure and co-mentions. They point to where to look, not to verified facts.
- **"Glossary gist"** in a translation means real translation models are not installed. Only key words were swapped, so do not quote it as a translation.
- **Backends** at the bottom of a report shows which engine ran each step (e.g. `vader` or `mini-lexicon`).

## FAQ and troubleshooting

**"BBC News Train.csv not found."** Upload the file to `/content/` in Colab or to `data/raw/` locally, or set `NEWSBOT_DATASET` to its full path.

**"No words matched the trained vocabulary."** The text has no words NewsBot learned from. This often means it is not English or is very short. Human review is required.

**The first run is slow.** Colab downloads language models on the first run. Set `INSTALL_LLM = False` in the first cell for a faster run without the transformer models (summaries become extractive only, and translation becomes a gist).

**"How has sentiment changed over time?" says there are no dates.** The BBC dataset has no publication dates. Trend features work once you load articles that include a `date` column.

**Can it handle health or science news?** Not reliably. It was trained on five sections only. Such articles get the closest section, often with low confidence.

**Is my text sent anywhere?** No. Everything runs in your notebook session. Transformer models are downloaded once from Hugging Face, and your text is not uploaded.

## Presentation

The team presentation, with speaker notes, is [`reports/FP_Presentation_KateLeemann_LeemannTaylor_ITAI2373.pptx`](../reports/FP_Presentation_KateLeemann_LeemannTaylor_ITAI2373.pptx).
