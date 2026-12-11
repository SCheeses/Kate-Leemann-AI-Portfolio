# Individual Contributions — Team LeemannTaylor

**Members:** Kate Leemann ([SCheeses](https://github.com/SCheeses)) and Roderick Taylor ([RTaylor89](https://github.com/RTaylor89))

As in the midterm, we contributed equally and shared responsibilities across the project rather than dividing it by module. Both of us reviewed the design, the code, the evaluation results, and the documentation.

| Area | Shared responsibility |
|---|---|
| Architecture and configuration | Module layout, `config/settings.py`, graceful-degradation design |
| Module A: Content analysis | Calibrated ensemble classifier, LDA/NMF topic modeling, sentiment evolution, entity relationships and knowledge graph |
| Module B: Language models | Extractive/abstractive summarization, semantic search, query expansion, grounded content enhancement |
| Module C: Multilingual | Language detection, translation with quality checks, cross-lingual comparison, multilingual sample set |
| Module D: Conversation | Intent classifier, slot extraction, follow-up context, response templates, held-out intent queries |
| Testing and evaluation | `tests/` suite, notebook smoke test, calibration and review-queue analysis |
| Documentation and deliverables | README, `docs/`, technical documentation, executive summary, presentation, reflective journal |

## AI assistance

We used Claude (Anthropic) as a coding assistant to help scaffold the `src/` package from our midterm code, write unit tests, and draft documentation. We reviewed, ran, and revised the generated code and text ourselves, and we take responsibility for the submitted work. The design choices, evaluation interpretation, and limitations discussion reflect our own judgment. Commits made with AI help carry a `Co-Authored-By` line in the Git history.

*Edit this file if the split of work changes. The course requires each member's contribution to be documented accurately.*
