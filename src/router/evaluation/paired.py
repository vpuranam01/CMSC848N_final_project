"""Paired comparisons between routers, with bootstrap confidence intervals.

Every router is scored on the SAME test problems in a split, so "is A better
than B?" should be asked problem by problem, not by comparing two averages
that each carry the split's luck (an easy split lifts every router).

Over the repeated random splits each pool problem lands in the test set
several times. For each router we average, per problem, its outcome over the
splits where that problem was a test problem (correct or not; answered by
the 7B or not). That averages out the training/calibration randomness. The
difference A - B is then a per-problem number, and a bootstrap over PROBLEMS
(resample the pool with replacement) gives a 95% interval for its mean: the
uncertainty that comes from having only this many problems, i.e. "would the
gap hold on a fresh set of problems like these?".

The mean differs slightly from the mean over splits in the main table,
because each problem gets equal weight here, not weight by how often it was
tested.
"""

from __future__ import annotations

import numpy as np


class OutcomeAccumulator:
    """Per-problem running sums of each router's outcomes over splits."""

    def __init__(self, n_problems: int):
        self.n = n_problems
        self._sum: dict[str, dict[str, np.ndarray]] = {}
        self._count: dict[str, np.ndarray] = {}

    def add(self, name: str, test_idx: np.ndarray, **values: np.ndarray) -> None:
        """Record one split: `values` are arrays aligned with `test_idx`
        (e.g. correct=..., to_large=...)."""
        if name not in self._count:
            self._count[name] = np.zeros(self.n)
            self._sum[name] = {}
        np.add.at(self._count[name], test_idx, 1)
        for k, v in values.items():
            acc = self._sum[name].setdefault(k, np.zeros(self.n))
            np.add.at(acc, test_idx, np.asarray(v, float))

    def names(self) -> list[str]:
        return list(self._count)

    def per_problem(self, name: str, key: str) -> np.ndarray:
        """Mean of `key` per problem over the splits where it was tested
        (NaN for problems never tested)."""
        c = self._count[name]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(c > 0, self._sum[name][key] / c, np.nan)


def paired_bootstrap(a: np.ndarray, b: np.ndarray, reps: int = 5000, seed: int = 0,
                     level: float = 0.95) -> dict:
    """Mean of a - b over problems (NaNs dropped), its bootstrap interval,
    and the share of bootstrap means on the other side of zero from the
    estimate (a rough two-sided p-value is twice that)."""
    m = ~(np.isnan(a) | np.isnan(b))
    d = np.asarray(a, float)[m] - np.asarray(b, float)[m]
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(reps, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boots, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    est = float(d.mean())
    other_side = float(np.mean(boots <= 0)) if est > 0 else float(np.mean(boots >= 0))
    return {"diff": est, "lo": float(lo), "hi": float(hi), "n": int(m.sum()),
            "excludes_zero": bool(lo > 0 or hi < 0), "share_other_side": other_side}


def at_budget(score: np.ndarray, S: np.ndarray, L: np.ndarray, budget: float) -> tuple[np.ndarray, np.ndarray]:
    """(correct, to_large) per test problem when the top `budget` share by
    score goes to the 7B."""
    k = int(round(budget * len(S)))
    to_large = np.zeros(len(S), bool)
    to_large[np.argsort(-np.asarray(score), kind="stable")[:k]] = True
    return np.where(to_large, L, S), to_large


def random_at_budget(S: np.ndarray, L: np.ndarray, budget: float) -> tuple[np.ndarray, np.ndarray]:
    """Expected (correct, to_large) per problem for routing a random `budget`
    share to the 7B (exact expectation, no sampling noise)."""
    q = int(round(budget * len(S))) / len(S)
    return (1 - q) * S + q * L, np.full(len(S), q)
