"""Topic modeling: shapes, quality metrics, trends, and model selection."""
import numpy as np
import pytest

from src.analysis.topic_modeler import TopicModeler
from src.data_processing.text_preprocessor import TextPreprocessor


@pytest.fixture(scope="module")
def docs(corpus):
    return TextPreprocessor().preprocess_many(corpus["content"])


@pytest.mark.parametrize("method", ["lda", "nmf"])
def test_fit_transform_distributions(docs, method):
    tm = TopicModeler(n_topics=5, method=method)
    W = tm.fit_transform(docs)
    assert W.shape == (len(docs), 5)
    assert np.allclose(W.sum(axis=1), 1)
    assert len(tm.get_topic_words(0, 5)) == 5 and len(tm.labels_) == 5


def test_quality_metrics_in_range(docs):
    tm = TopicModeler(n_topics=5, method="nmf")
    tm.fit_transform(docs)
    assert tm.coherence() <= 0
    assert 0 < tm.diversity() <= 1


def test_topics_recover_categories(docs, corpus):
    tm = TopicModeler(n_topics=5, method="nmf")
    tm.fit_transform(docs)
    tab = tm.topic_category_crosstab(corpus["category"])
    # On cleanly separated synthetic data most topics should be dominated by one category.
    assert (tab.max(axis=1) > 0.6).mean() >= 0.6


def test_article_topics(docs):
    tm = TopicModeler(n_topics=5, method="lda")
    tm.fit_transform(docs)
    top = tm.get_article_topics(docs[0], 2)
    assert len(top) == 2 and top[0]["weight"] >= top[1]["weight"]


def test_select_n_topics(docs):
    table = TopicModeler(method="lda").select_n_topics(docs, candidates=(3, 5))
    assert list(table["n_topics"]) == [3, 5] and "perplexity" in table


def test_topic_trends_and_emerging(docs, corpus):
    tm = TopicModeler(n_topics=4, method="nmf")
    tm.fit_transform(docs)
    trends = tm.topic_trends(corpus["date"], freq="W")
    assert len(trends) > 2 and np.allclose(trends.sum(axis=1), 1)
    em = tm.emerging_topics(trends)
    assert len(em["emerging"]) == 3


def test_trends_require_dates(docs):
    tm = TopicModeler(n_topics=3, method="nmf")
    tm.fit_transform(docs)
    with pytest.raises(ValueError):
        tm.topic_trends([None] * len(docs))


def test_invalid_method():
    with pytest.raises(ValueError):
        TopicModeler(method="kmeans")
