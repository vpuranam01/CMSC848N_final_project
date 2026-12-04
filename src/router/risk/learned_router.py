"""Learned-router baselines from the routing literature, trained on prompt
embeddings only (pre-generation: neither model has to run to route).

  lr_router        Hybrid LLM style (Ding et al., ICLR 2024): a classifier on
                   the prompt. Their `r_det` label is "the small model is not
                   as good as the large one"; with pass/fail quality that is
                   exactly the large-only problems. The same model can be
                   trained on our own label ("the small model fails") to
                   separate the effect of the label from the encoder.
                   Hybrid LLM fine-tunes DeBERTa on ~10k queries; with ~1k
                   problems we keep the encoder frozen and fit a regularised
                   logistic head (C picked by cross-validated AUC).

  sw_ranking       RouteLLM's similarity-weighted ranking (Ong et al., 2024):
                   every training prompt is a "battle" between the two
                   models, weighted by w_i = gamma^(1 + S_i / max_j S_j) with
                   S the cosine similarity to the query, and a weighted
                   Bradley-Terry fit gives P(large beats small). With two
                   models that fit has a closed form: the weighted share of
                   battles the large model wins, a tie (both pass / both
                   fail) counting half.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

C_GRID = (0.001, 0.01, 0.1, 1.0)


def _lr(C: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced"))


def fit_lr_router(X: np.ndarray, y: np.ndarray, seed: int = 0, c_grid=C_GRID):
    """Logistic head on frozen embeddings; returns (fitted model, C, cv auc).
    Score = predict_proba(X)[:, 1] = estimated P(label)."""
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    best = None
    for C in c_grid:
        oof = cross_val_predict(_lr(C), X, y, cv=cv, method="predict_proba")[:, 1]
        auc = roc_auc_score(y, oof)
        if best is None or auc > best[1]:
            best = (C, auc)
    return _lr(best[0]).fit(X, y), best[0], best[1]


def sw_ranking(E_train: np.ndarray, small_ok: np.ndarray, large_ok: np.ndarray,
               E_query: np.ndarray, gamma: float = 10.0) -> np.ndarray:
    """P(large beats small) per query prompt (RouteLLM SW ranking, two models).

    E_* are L2-normalised embeddings, so the dot product is the cosine."""
    outcome = (1.0 + large_ok.astype(float) - small_ok.astype(float)) / 2.0  # 1 large wins, 0.5 tie, 0 small wins
    S = E_query @ E_train.T                                                  # [n_query, n_train]
    S_max = S.max(axis=1, keepdims=True)
    S_max = np.where(S_max > 0, S_max, 1.0)
    W = gamma ** (1.0 + S / S_max)
    return (W @ outcome) / W.sum(axis=1)
