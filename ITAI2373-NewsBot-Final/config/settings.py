"""Central configuration for NewsBot 2.0.

Every tunable value lives here so notebooks, tests, and the integrated system
share one source of truth. Values can be overridden with environment variables
prefixed ``NEWSBOT_`` (for example ``NEWSBOT_N_TOPICS=8``).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _env(name: str, default):
    """Read ``NEWSBOT_<name>`` and cast it to the type of ``default``."""
    raw = os.environ.get(f"NEWSBOT_{name}")
    if raw is None:
        return default
    if isinstance(default, bool):
        return raw.strip().lower() in {"1", "true", "yes"}
    return type(default)(raw)


@dataclass
class NewsBotConfig:
    """Settings for every NewsBot 2.0 component."""

    # Paths -----------------------------------------------------------------
    project_root: Path = PROJECT_ROOT
    raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    models_dir: Path = PROJECT_ROOT / "data" / "models"
    results_dir: Path = PROJECT_ROOT / "data" / "results"
    dataset_filename: str = "BBC News Train.csv"

    # Reproducibility ---------------------------------------------------------
    random_state: int = 42
    test_size: float = 0.20
    cv_folds: int = 3

    # Preprocessing / features --------------------------------------------------
    spacy_model: str = "en_core_web_sm"
    tfidf_max_features: int = 5000
    tfidf_ngram_range: tuple = (1, 2)
    tfidf_min_df: int = 2
    tfidf_max_df: float = 0.8

    # Classification ----------------------------------------------------------
    # Below this top-class probability the system flags the article for review.
    low_confidence_threshold: float = field(default_factory=lambda: _env("LOW_CONFIDENCE", 0.55))
    # A second category is reported as a secondary label above this probability.
    secondary_label_threshold: float = 0.25

    # Topic modeling ----------------------------------------------------------
    n_topics: int = field(default_factory=lambda: _env("N_TOPICS", 10))
    topic_method: str = field(default_factory=lambda: _env("TOPIC_METHOD", "lda"))
    topic_top_words: int = 10

    # Sentiment ---------------------------------------------------------------
    sentiment_positive: float = 0.05
    sentiment_negative: float = -0.05
    anomaly_z_threshold: float = 2.0

    # Language models -----------------------------------------------------------
    # Optional transformer models; each component falls back to a classical
    # method when the library or weights are unavailable.
    use_transformers: bool = field(default_factory=lambda: _env("USE_TRANSFORMERS", True))
    summarizer_model: str = "sshleifer/distilbart-cnn-12-6"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    translation_model_template: str = "Helsinki-NLP/opus-mt-{src}-{tgt}"
    summary_sentences: dict = field(default_factory=lambda: {"brief": 1, "balanced": 3, "detailed": 5})

    # Multilingual ------------------------------------------------------------
    supported_languages: tuple = ("en", "es", "fr", "de", "it", "pt")
    language_confidence_threshold: float = 0.50

    # Conversation ------------------------------------------------------------
    max_results: int = 5
    max_history_turns: int = 10

    def ensure_dirs(self) -> None:
        """Create the data directories if they do not exist."""
        for path in (self.raw_dir, self.processed_dir, self.models_dir, self.results_dir):
            path.mkdir(parents=True, exist_ok=True)

    def find_dataset(self) -> Path | None:
        """Locate the BBC CSV in the usual places (env var, data/raw, cwd, Colab)."""
        candidates = []
        if os.environ.get("NEWSBOT_DATASET"):
            candidates.append(Path(os.environ["NEWSBOT_DATASET"]))
        candidates += [
            self.raw_dir / self.dataset_filename,
            Path.cwd() / self.dataset_filename,
            Path.cwd().parent / "data" / "raw" / self.dataset_filename,
            Path("/content") / self.dataset_filename,
        ]
        return next((p for p in candidates if p.is_file()), None)

    def to_dict(self) -> dict:
        return {k: str(v) if isinstance(v, Path) else v for k, v in asdict(self).items()}


DEFAULT_CONFIG = NewsBotConfig()
