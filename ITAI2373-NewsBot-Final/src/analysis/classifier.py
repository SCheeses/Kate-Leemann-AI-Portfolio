"""Enhanced news classification (Module A).

Improvements over the midterm classifier:
* Calibrated probabilities (``CalibratedClassifierCV``) so confidence scores
  are meaningful rather than raw SVM margins.
* Soft-voting ensemble of the three midterm algorithms.
* Multi-level output: primary label, ranked alternatives, a secondary label
  when an article plausibly spans two categories, and a low-confidence flag
  that routes the article to human review.
* Explanations: the processed terms that pushed the decision toward the
  predicted class (per-class log-odds for linear models).
* Out-of-vocabulary rejection carried forward from the midterm correction.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.data_processing.feature_extractor import build_tfidf
from src.data_processing.text_preprocessor import TextPreprocessor


@dataclass
class Prediction:
    category: str
    confidence: float
    probabilities: dict
    alternatives: list
    secondary_category: str | None = None
    needs_review: bool = False
    explanation: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _base_estimators(random_state=42):
    return {
        "naive_bayes": MultinomialNB(alpha=0.1),
        "logistic_regression": LogisticRegression(max_iter=2000, C=10, random_state=random_state),
        # LinearSVC is much faster than SVC(kernel='linear'); calibration adds probabilities.
        "svm": CalibratedClassifierCV(LinearSVC(C=1.0, random_state=random_state), cv=3),
    }


class AdvancedNewsClassifier:
    """TF-IDF + calibrated ensemble classifier with confidence and explanations."""

    def __init__(self, model_type: str = "ensemble", preprocessor: TextPreprocessor | None = None,
                 low_confidence_threshold: float = 0.55, secondary_threshold: float = 0.25,
                 tfidf_params: dict | None = None, random_state: int = 42):
        self.model_type = model_type
        self.pre = preprocessor or TextPreprocessor()
        self.low_conf = low_confidence_threshold
        self.secondary = secondary_threshold
        self.tfidf_params = tfidf_params or {}
        self.random_state = random_state
        self.pipeline: Pipeline | None = None
        self.cv_results_ = None
        self._explainer = None  # logistic regression used for term explanations

    # ------------------------------------------------------------------ build
    def _make_estimator(self):
        bases = _base_estimators(self.random_state)
        if self.model_type == "ensemble":
            return VotingClassifier(estimators=list(bases.items()), voting="soft")
        if self.model_type not in bases:
            raise ValueError(f"model_type must be 'ensemble' or one of {list(bases)}")
        return bases[self.model_type]

    def _make_pipeline(self):
        return Pipeline([("tfidf", build_tfidf(**self.tfidf_params)), ("clf", self._make_estimator())])

    # ------------------------------------------------------------------ train
    def train(self, texts, labels, processed: bool = False, tune: bool = False, param_grid=None):
        """Fit on raw (or already processed) texts.

        With ``tune=True`` a cross-validated grid search over TF-IDF settings is
        run on the training data only, scored by macro F1 (equal weight per class).
        """
        X = list(texts) if processed else self.pre.preprocess_many(texts)
        y = list(labels)
        self.pipeline = self._make_pipeline()
        if tune:
            grid = param_grid or {"tfidf__ngram_range": [(1, 1), (1, 2)],
                                  "tfidf__max_features": [2000, 5000]}
            n_splits = min(3, min(np.unique(y, return_counts=True)[1]))
            search = GridSearchCV(self.pipeline, grid, scoring="f1_macro",
                                  cv=StratifiedKFold(n_splits=max(2, n_splits), shuffle=True,
                                                     random_state=self.random_state), n_jobs=1)
            search.fit(X, y)
            self.pipeline, self.cv_results_ = search.best_estimator_, search.cv_results_
            self.best_params_ = search.best_params_
        else:
            self.pipeline.fit(X, y)
        # A plain logistic regression on the same features provides readable
        # per-class term weights for explanations regardless of model_type.
        self._explainer = LogisticRegression(max_iter=2000, C=10, random_state=self.random_state)
        self._explainer.fit(self.pipeline.named_steps["tfidf"].transform(X), y)
        return self

    fit = train

    @property
    def classes_(self):
        return self.pipeline.classes_

    def _check_fitted(self):
        if self.pipeline is None:
            raise RuntimeError("Classifier is not trained. Call train() or load() first.")

    # ---------------------------------------------------------------- predict
    def predict(self, texts, processed: bool = False):
        """Predicted category for each text."""
        self._check_fitted()
        X = list(texts) if processed else self.pre.preprocess_many(texts)
        return self.pipeline.predict(X)

    def predict_proba(self, texts, processed: bool = False):
        """Calibrated class probabilities (columns follow ``classes_``)."""
        self._check_fitted()
        X = list(texts) if processed else self.pre.preprocess_many(texts)
        return self.pipeline.predict_proba(X)

    def predict_with_confidence(self, article_text: str, n_explain: int = 8) -> Prediction:
        """Primary label, confidence, alternatives, secondary label, review flag, reasons."""
        self._check_fitted()
        processed = self.pre.preprocess(article_text)
        if not processed:
            raise ValueError("No usable words remained after preprocessing.")
        if self.pipeline.named_steps["tfidf"].transform([processed]).nnz == 0:
            raise ValueError("No words matched the trained vocabulary; human review is required.")
        probs = self.pipeline.predict_proba([processed])[0]
        order = np.argsort(probs)[::-1]
        classes = self.pipeline.classes_
        ranked = [(str(classes[i]), float(probs[i])) for i in order]
        top, conf = ranked[0]
        secondary = ranked[1][0] if len(ranked) > 1 and ranked[1][1] >= self.secondary else None
        return Prediction(category=top, confidence=conf,
                          probabilities={c: p for c, p in ranked}, alternatives=ranked[1:3],
                          secondary_category=secondary, needs_review=conf < self.low_conf,
                          explanation=self.explain_prediction(article_text, top, n_explain, processed))

    def explain_prediction(self, article_text: str, target: str | None = None, n_terms: int = 8,
                           processed: str | None = None) -> list:
        """Terms in this article with the largest contribution toward ``target``.

        Contribution = TF-IDF weight in the article x (class coefficient minus the
        mean coefficient of the other classes). Positive values support the class.
        """
        self._check_fitted()
        processed = processed if processed is not None else self.pre.preprocess(article_text)
        vec = self.pipeline.named_steps["tfidf"].transform([processed])
        classes = list(self._explainer.classes_)
        target = target or self.pipeline.predict([processed])[0]
        coef = self._explainer.coef_
        if coef.shape[0] == 1:  # binary case: one row for classes[1]
            coef = np.vstack([-coef[0], coef[0]])
        k = classes.index(target)
        others = np.delete(coef, k, axis=0).mean(axis=0) if coef.shape[0] > 1 else 0
        relative = coef[k] - others
        names = self.pipeline.named_steps["tfidf"].get_feature_names_out()
        idx = vec.indices
        contrib = vec.data * relative[idx]
        best = np.argsort(contrib)[::-1][:n_terms]
        return [(str(names[idx[i]]), round(float(contrib[i]), 4)) for i in best if contrib[i] > 0]

    def top_features_per_class(self, n: int = 10) -> dict:
        """Most indicative TF-IDF terms for each category."""
        self._check_fitted()
        names = self.pipeline.named_steps["tfidf"].get_feature_names_out()
        coef = self._explainer.coef_
        classes = self._explainer.classes_
        if coef.shape[0] == 1:
            coef = np.vstack([-coef[0], coef[0]])
        return {str(c): [str(names[i]) for i in np.argsort(coef[k])[::-1][:n]]
                for k, c in enumerate(classes)}

    # ------------------------------------------------------------- persistence
    def save(self, path: str | Path):
        """Pickle the fitted pipeline and explainer."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump({"pipeline": self.pipeline, "explainer": self._explainer,
                         "model_type": self.model_type, "low_conf": self.low_conf,
                         "secondary": self.secondary}, fh)

    @classmethod
    def load(cls, path: str | Path, preprocessor: TextPreprocessor | None = None):
        """Load a classifier saved with ``save`` (trusted files only)."""
        # Only load model files you created yourself: pickle can execute code.
        with open(path, "rb") as fh:
            state = pickle.load(fh)
        obj = cls(model_type=state["model_type"], preprocessor=preprocessor,
                  low_confidence_threshold=state["low_conf"], secondary_threshold=state["secondary"])
        obj.pipeline, obj._explainer = state["pipeline"], state["explainer"]
        return obj
