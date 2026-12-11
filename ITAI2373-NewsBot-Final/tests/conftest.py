"""Shared fixtures. The synthetic corpus tests *behaviour* only; its scores are
never reported as project accuracy (the BBC holdout is used for that)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.demo_data import make_corpus  # noqa: E402


@pytest.fixture(scope="session")
def corpus():
    return make_corpus()


@pytest.fixture(scope="session")
def trained_bot(corpus):
    from config.settings import NewsBotConfig
    from src.newsbot import NewsBot2System
    cfg = NewsBotConfig()
    cfg.use_transformers = False  # keep tests fast and offline
    cfg.n_topics = 5
    cfg.tfidf_min_df = 1
    bot = NewsBot2System(cfg)
    bot.train(corpus)
    bot.index_corpus(corpus)
    return bot
