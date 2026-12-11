"""Classifier behaviour: confidence, alternatives, explanations, rejection, persistence."""
import numpy as np
import pytest

from src.analysis.classifier import AdvancedNewsClassifier
from src.utils.evaluation import classification_metrics, expected_calibration_error, review_queue_tradeoff


@pytest.fixture(scope="module")
def clf(corpus):
    return AdvancedNewsClassifier(tfidf_params={"min_df": 1}).train(corpus["content"], corpus["category"])


def test_probabilities_sum_to_one(clf, corpus):
    p = clf.predict_proba(corpus["content"][:5])
    assert np.allclose(p.sum(axis=1), 1)


def test_predict_with_confidence_structure(clf):
    pred = clf.predict_with_confidence("Chelsea won the cup final after the striker scored twice at the stadium.")
    assert pred.category == "Sports"
    assert 0 <= pred.confidence <= 1 and len(pred.alternatives) == 2
    assert pred.explanation and all(score > 0 for _, score in pred.explanation)
    assert pred.confidence >= pred.alternatives[0][1]


def test_explanation_terms_come_from_article(clf):
    pred = clf.predict_with_confidence("The government published its election manifesto in parliament.")
    words = set(clf.pre.preprocess("The government published its election manifesto in parliament.").split())
    assert all(set(term.split()) <= words for term, _ in pred.explanation)


def test_unknown_vocabulary_rejected(clf):
    with pytest.raises(ValueError):
        clf.predict_with_confidence("zzzxxyqq qqqzzzxxx blorptang")


@pytest.mark.parametrize("model_type", ["naive_bayes", "logistic_regression", "svm"])
def test_single_models_train(corpus, model_type):
    m = AdvancedNewsClassifier(model_type, tfidf_params={"min_df": 1}).train(corpus["content"], corpus["category"])
    assert set(m.predict(corpus["content"][:3])) <= set(corpus["category"])


def test_tuning_records_cv_results(corpus):
    m = AdvancedNewsClassifier("logistic_regression", tfidf_params={"min_df": 1})
    m.train(corpus["content"], corpus["category"], tune=True,
            param_grid={"tfidf__ngram_range": [(1, 1), (1, 2)]})
    assert m.cv_results_ is not None and "tfidf__ngram_range" in m.best_params_


def test_save_and_load_roundtrip(clf, tmp_path):
    path = tmp_path / "clf.pkl"
    clf.save(path)
    loaded = AdvancedNewsClassifier.load(path)
    text = "Microsoft launched a new phone with faster software."
    assert loaded.predict([text])[0] == clf.predict([text])[0]


def test_untrained_classifier_raises():
    with pytest.raises(RuntimeError):
        AdvancedNewsClassifier().predict(["anything"])


def test_evaluation_utilities(clf, corpus):
    y = corpus["category"].tolist()
    m = classification_metrics(y, clf.predict(corpus["content"]))
    assert 0 <= m["macro_f1"] <= 1 and m["confusion_matrix"].values.sum() == len(y)
    proba = clf.predict_proba(corpus["content"])
    assert 0 <= expected_calibration_error(y, proba, clf.classes_)["ece"] <= 1
    tradeoff = review_queue_tradeoff(y, proba, clf.classes_)
    assert tradeoff["auto_routed_share"].is_monotonic_decreasing
