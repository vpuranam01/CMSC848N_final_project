"""Small-model failure-risk predictor (proposal Step 2): estimates
P(small model fails the task) from the problem statement text and its
(predicted or reference) task group, BEFORE generation.

Target label comes from executable test results (RunRecord.passed for
model_name == "small"), not a subjective difficulty rating, per the
proposal. Features are TF-IDF over the problem text plus a one-hot of the
task group, fed to a logistic regression -- same rationale as the group
classifier: cheap to retrain, calibrated probabilities out of the box.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


@dataclass
class RiskEvalResult:
    n: int
    base_fail_rate: float
    auc: float | None
    """None if the evaluation set has only one class (AUC undefined)."""
    log_loss: float
    brier: float


def _frame(texts: list[str], groups: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"text": texts, "group": groups})


class RiskPredictor:
    def __init__(self, max_features: int = 5000, C: float = 1.0):
        self.pipeline = Pipeline(
            [
                (
                    "features",
                    ColumnTransformer(
                        [
                            (
                                "tfidf",
                                TfidfVectorizer(max_features=max_features, ngram_range=(1, 2)),
                                "text",
                            ),
                            (
                                "group",
                                OneHotEncoder(handle_unknown="ignore"),
                                ["group"],
                            ),
                        ]
                    ),
                ),
                ("clf", LogisticRegression(max_iter=2000, C=C, class_weight="balanced")),
            ]
        )

    def fit(self, texts: list[str], groups: list[str], failed: list[bool]) -> "RiskPredictor":
        self.pipeline.fit(_frame(texts, groups), failed)
        return self

    def predict_proba(self, texts: list[str], groups: list[str]) -> list[float]:
        """Returns P(fail) for each (text, group) pair."""
        probs = self.pipeline.predict_proba(_frame(texts, groups))
        classes = list(self.pipeline.named_steps["clf"].classes_)
        fail_idx = classes.index(True)
        return [row[fail_idx] for row in probs]

    def evaluate(self, texts: list[str], groups: list[str], failed: list[bool]) -> RiskEvalResult:
        risks = self.predict_proba(texts, groups)
        n = len(failed)
        base_rate = sum(failed) / n if n else 0.0
        auc = roc_auc_score(failed, risks) if len(set(failed)) > 1 else None
        return RiskEvalResult(
            n=n,
            base_fail_rate=base_rate,
            auc=auc,
            log_loss=log_loss(failed, risks, labels=[False, True]),
            brier=brier_score_loss(failed, risks),
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, path)

    @classmethod
    def load(cls, path: str | Path) -> "RiskPredictor":
        obj = cls()
        obj.pipeline = joblib.load(path)
        return obj
