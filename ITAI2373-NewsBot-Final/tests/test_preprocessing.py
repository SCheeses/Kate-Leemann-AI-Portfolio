"""Preprocessing regressions (midterm fixes must keep working) and data validation."""
import pandas as pd
import pytest

from src.data_processing.data_validator import DataValidator, validate_article_text
from src.data_processing.feature_extractor import FeatureExtractor, handcrafted_features
from src.data_processing.text_preprocessor import (TextPreprocessor, clean_text, normalize_for_language,
                                                   split_sentences)


@pytest.mark.parametrize("raw, expected", [
    ("state-of-the-art technology", "state of the art technology"),
    ("profit &amp; growth", "profit growth"),
    ("<p>first</p><p>second</p>", "first second"),
    ("<script>alert(1)</script>News", "news"),
    (None, ""),
    (float("nan"), ""),
])
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected


def test_contractions_and_negation_kept():
    pre = TextPreprocessor()
    assert "not" in clean_text("This isn’t good")
    assert "not" in pre.preprocess("The product is not good.").split()


def test_lemmatization_reduces_inflections():
    assert "run" in TextPreprocessor().preprocess("The athletes were running.").split()


def test_urls_and_emails_removed():
    assert clean_text("see https://bbc.co.uk or mail a@b.com now") == "see or mail now"


def test_normalize_keeps_accents():
    assert normalize_for_language("¡El niño ganó 3-1!") == "el niño ganó"


def test_split_sentences_handles_headline_line():
    sents = split_sentences("Ad sales boost Time Warner profit\nQuarterly profits rose 76%. Sales grew too.")
    assert sents[0] == "Ad sales boost Time Warner profit" and len(sents) == 3


def test_validator_dedupes_and_maps_categories():
    df = pd.DataFrame({"ArticleId": [1, 2, 3, 4], "Text": ["a b c " * 10, "a b c " * 10, "x y z " * 10, " "],
                       "Category": ["tech", "tech", "sport", "business"]})
    clean, report = DataValidator().clean(df)
    assert report.duplicates_removed == 1 and report.empty_removed == 1
    assert set(clean["category"]) == {"Technology", "Sports"}


def test_validator_drops_conflicting_labels():
    df = pd.DataFrame({"Text": ["same text " * 5, "same text " * 5, "other " * 25],
                       "Category": ["tech", "sport", "tech"]})
    clean, report = DataValidator().clean(df)
    assert report.conflicting_labels == 1 and len(clean) == 1


def test_validate_article_text():
    with pytest.raises(ValueError):
        validate_article_text("short")
    with pytest.raises(ValueError):
        validate_article_text(123)


def test_feature_extractor_dense_is_normalized(corpus):
    pre = TextPreprocessor()
    docs = pre.preprocess_many(corpus["content"])
    fx = FeatureExtractor(min_df=1, n_components=10).fit(docs)
    Z = fx.dense(docs[:5])
    assert Z.shape[0] == 5 and abs((Z ** 2).sum(axis=1) - 1).max() < 1e-6
    assert fx.top_terms(docs[0], 3)


def test_handcrafted_features():
    f = handcrafted_features("The cat sat. The dog ran!")
    assert f["sentence_count"] == 2 and f["word_count"] == 6


def test_split_sentences_lowercase_bbc_text():
    # The BBC CSV is lowercase; sentences must still split, abbreviations must not.
    sents = split_sentences("mr. brown said profits rose. the u.s. market fell 2.5%. analysts agreed.")
    assert sents == ["mr. brown said profits rose.", "the u.s. market fell 2.5%.", "analysts agreed."]
