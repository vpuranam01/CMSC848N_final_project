"""Task-group classifier (proposal Step 1): predicts a coarse problem
category (arrays/strings, dynamic programming, graphs/trees, math/greedy,
other) from the problem statement text alone.

TF-IDF + logistic regression is a deliberately simple baseline -- it's
cheap to train/retrain as more tagged data comes in (e.g. more
CodeContests train shards on Zaratan) and gives an interpretable per-class
probability, which the router needs anyway.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline


@dataclass
class ClassifierEvalResult:
    accuracy: float
    macro_f1: float
    report: str


class GroupClassifier:
    def __init__(self, max_features: int = 5000, C: float = 1.0):
        self.pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), min_df=1),
                ),
                (
                    "clf",
                    LogisticRegression(max_iter=2000, C=C, class_weight="balanced"),
                ),
            ]
        )

    def fit(self, texts: list[str], labels: list[str]) -> "GroupClassifier":
        self.pipeline.fit(texts, labels)
        return self

    def predict(self, texts: list[str]) -> list[str]:
        return list(self.pipeline.predict(texts))

    def predict_proba(self, texts: list[str]) -> list[dict[str, float]]:
        probs = self.pipeline.predict_proba(texts)
        classes = self.pipeline.named_steps["clf"].classes_
        return [dict(zip(classes, row, strict=True)) for row in probs]

    def evaluate(self, texts: list[str], labels: list[str]) -> ClassifierEvalResult:
        preds = self.predict(texts)
        return ClassifierEvalResult(
            accuracy=accuracy_score(labels, preds),
            macro_f1=f1_score(labels, preds, average="macro", zero_division=0),
            report=classification_report(labels, preds, zero_division=0),
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, path)

    @classmethod
    def load(cls, path: str | Path) -> "GroupClassifier":
        obj = cls()
        obj.pipeline = joblib.load(path)
        return obj
