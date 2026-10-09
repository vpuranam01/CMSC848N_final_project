"""Joins a baseline-run RunRecord file (from `cli.run_baseline`) with the
original Problem list into one row per problem with both models' outcomes
-- the unit the rest of the evaluation pipeline (classifier, risk
predictor, calibration, routing, simulation) operates on.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from sklearn.model_selection import train_test_split

from CMSC848N_final_project.src.router.data.groups import assign_group
from CMSC848N_final_project.src.router.data.types import Problem
from CMSC848N_final_project.src.router.storage.records import RunRecord

if TYPE_CHECKING:
    from CMSC848N_final_project.src.router.classification.group_classifier import GroupClassifier

DuplicatePolicy = Literal["error", "first", "last", "majority_vote"]


@dataclass
class EvalItem:
    task_id: str
    text: str
    """Raw problem statement (NOT the wrapped instruction prompt) -- what
    the classifier/risk predictor see, matching what they'd see at
    inference time before any model-specific prompting is applied."""
    true_group: str | None
    """Reference group from benchmark tags, via `assign_group`. For
    CodeContests this comes from real Codeforces tags; for HumanEval it
    comes from data/labels/humaneval_groups.json's single-rater LLM
    labeling (NOT independently verified -- see that file's `_meta`), not
    an official benchmark tag. None for untagged items."""
    small_passed: bool
    large_passed: bool
    small_latency_s: float
    large_latency_s: float


def _resolve_duplicate_records(
    records_for_one: list[RunRecord], policy: DuplicatePolicy, task_id: str, model_name: str
) -> RunRecord:
    if len(records_for_one) == 1:
        return records_for_one[0]

    if policy == "error":
        raise ValueError(
            f"{len(records_for_one)} RunRecords found for task_id={task_id!r}, "
            f"model_name={model_name!r} (e.g. from samples_per_problem > 1 in "
            f"cli.run_baseline). An earlier version of build_eval_items silently kept "
            f"only the last one, discarding the rest -- that's no longer the default. "
            f"Pass on_duplicate='first', 'last', or 'majority_vote' to resolve this "
            f"explicitly."
        )
    if policy == "first":
        return records_for_one[0]
    if policy == "last":
        return records_for_one[-1]
    if policy == "majority_vote":
        n_passed = sum(r.passed for r in records_for_one)
        base = records_for_one[0]
        return replace(
            base,
            passed=(n_passed * 2 > len(records_for_one)),
            latency_s=statistics.mean(r.latency_s for r in records_for_one),
            score_reason=f"majority_vote({n_passed}/{len(records_for_one)} passed)",
        )
    raise ValueError(f"Unknown on_duplicate policy: {policy!r}")


def build_eval_items(
    problems: list[Problem],
    records: list[RunRecord],
    on_duplicate: DuplicatePolicy = "error",
    exclude_call_errors: bool = True,
) -> list[EvalItem]:
    """Join problems with their (small, large) RunRecords.

    `on_duplicate` controls what happens if a (task_id, model_name) pair
    has more than one RunRecord (e.g. `samples_per_problem > 1` in
    cli.run_baseline): "error" (default, since this pipeline otherwise
    treats pass/fail as a single binary outcome per item and silently
    picking one sample would misrepresent that), "first", "last", or
    "majority_vote" (passed = majority of samples passed; latency =
    mean across samples).

    `exclude_call_errors` (default True): a RunRecord with `call_error` set
    means the MODEL CALL FAILED (timeout, connection error) -- it was
    recorded with `passed=False` so a run never crashes on one bad
    request, but that's NOT the same as "the model tried and wrote wrong
    code". Treating a timeout as a genuine coding failure would silently
    contaminate risk-predictor training, calibration, and every quality
    metric with infrastructure noise. Excluding these items is the
    default; problems this drops are printed so a run with many
    infrastructure failures is visible, not silent.
    """
    by_task: dict[str, dict[str, list[RunRecord]]] = {}
    for rec in records:
        by_task.setdefault(rec.task_id, {}).setdefault(rec.model_name, []).append(rec)

    items = []
    n_missing_pair = 0
    n_call_error = 0
    for problem in problems:
        per_model = by_task.get(problem.task_id)
        if not per_model or "small" not in per_model or "large" not in per_model:
            n_missing_pair += 1
            continue  # need both models' results to form a routing decision
        small = _resolve_duplicate_records(per_model["small"], on_duplicate, problem.task_id, "small")
        large = _resolve_duplicate_records(per_model["large"], on_duplicate, problem.task_id, "large")
        if exclude_call_errors and (small.call_error or large.call_error):
            n_call_error += 1
            continue
        items.append(
            EvalItem(
                task_id=problem.task_id,
                text=problem.prompt,
                true_group=assign_group(problem.tags) if problem.tags else None,
                small_passed=small.passed,
                large_passed=large.passed,
                small_latency_s=small.latency_s,
                large_latency_s=large.latency_s,
            )
        )
    if n_missing_pair or n_call_error:
        print(
            f"build_eval_items: {len(items)} usable, {n_missing_pair} dropped "
            f"(missing small/large pair), {n_call_error} dropped (model-call "
            f"error on small or large -- timeout/connection failure, not a "
            f"real coding outcome)."
        )
    return items


def split_eval_items(
    items: list[EvalItem], calib_fraction: float = 0.3, seed: int = 0
) -> tuple[list[EvalItem], list[EvalItem]]:
    """Deterministic 2-way train/calibration split. Kept for callers that
    only need those two (e.g. unit tests); real pipeline runs should use
    `split_eval_items_3way` instead -- see its docstring for why a 2-way
    split isn't enough once calibration and final evaluation both need
    their own disjoint data.
    """
    if len(items) < 2:
        return items, []
    train, calib = train_test_split(items, test_size=calib_fraction, random_state=seed)
    return train, calib


def split_eval_items_3way(
    items: list[EvalItem],
    calib_fraction: float = 0.3,
    test_fraction: float = 0.3,
    seed: int = 0,
) -> tuple[list[EvalItem], list[EvalItem], list[EvalItem]]:
    """Deterministic train/calibration/test split, reused across
    `cli.train_risk_predictor` (train), `cli.calibrate_thresholds` (calib),
    and `cli.run_experiment` (test) with the same `items`, fractions, and
    seed.

    An earlier version of this pipeline only split train/calibration and
    had `run_experiment` evaluate on that same calibration split -- which
    means the reported routing metrics were partly measured on the exact
    data used to pick the thresholds, not independent evidence. Thresholds
    were chosen to make the calibration set look exactly as good as the
    target risk allows; evaluating "did we hit the target?" on that same
    set is close to circular. This 3-way split exists so `run_experiment`
    never touches calibration or training data.
    """
    if len(items) < 3:
        return items, [], []
    train, rest = train_test_split(
        items, test_size=calib_fraction + test_fraction, random_state=seed
    )
    calib, test = train_test_split(
        rest, test_size=test_fraction / (calib_fraction + test_fraction), random_state=seed
    )
    return train, calib, test


def split_fingerprint(
    train: list[EvalItem], calib: list[EvalItem], test: list[EvalItem]
) -> dict[str, list[str]]:
    """Exact task_id membership of each partition, for cross-CLI
    verification (see `validate_split_fingerprint`). Matching
    --seed/--calib-fraction/--test-fraction across train_risk_predictor /
    calibrate_thresholds / run_experiment was previously just a
    convention enforced by nothing -- mismatched flags (or a changed
    --records file between runs) could silently leak test data into
    training/calibration with no error. Comparing actual task_id sets
    (not just the flags) catches that even if the flags look right but
    the underlying item set changed.
    """
    return {
        "train_task_ids": sorted(i.task_id for i in train),
        "calib_task_ids": sorted(i.task_id for i in calib),
        "test_task_ids": sorted(i.task_id for i in test),
    }


def validate_split_fingerprint(
    expected: dict[str, list[str]], actual: dict[str, list[str]], keys: tuple[str, ...]
) -> None:
    """Raise if `actual`'s task_id sets (for the given keys, e.g.
    ("train_task_ids", "calib_task_ids")) don't exactly match `expected`'s
    -- meaning this invocation's split disagrees with whatever upstream
    artifact (risk predictor, thresholds) `expected` came from.
    """
    for key in keys:
        exp, act = set(expected.get(key, [])), set(actual.get(key, []))
        if exp != act:
            missing, extra = exp - act, act - exp
            raise ValueError(
                f"Split mismatch on {key!r}: this invocation's split disagrees with the "
                f"upstream artifact's recorded split (likely --seed/--calib-fraction/"
                f"--test-fraction don't match, or --records points at different data). "
                f"{len(missing)} task_ids expected but missing, {len(extra)} unexpected "
                f"extra. Recompute with matching arguments, or regenerate the upstream "
                f"artifact."
            )


def resolve_groups(
    items: list[EvalItem],
    group_classifier: "GroupClassifier | None",
    force_predicted: bool = False,
) -> list[str]:
    """Group per item: the benchmark's reference tag when the item has one
    and `force_predicted` is False, otherwise a prediction from
    `group_classifier`.

    `force_predicted=True` is proposal Step 1's OTHER ablation arm: once
    HumanEval items have reference labels (data/labels/humaneval_groups.json),
    this function would otherwise use them for every item and never invoke
    the classifier at all -- silently skipping the "classifier's predicted
    tag" path entirely, which defeats the comparison Step 1 asks for
    (especially now that we know the classifier transfers poorly
    out-of-domain -- see cli.eval_group_classifier_cross_domain). Pass
    `force_predicted=True` to get that arm explicitly; cli.run_experiment
    runs both and reports the difference.
    """
    groups: list[str | None] = []
    need_predict = []
    for i, item in enumerate(items):
        if item.true_group is not None and not force_predicted:
            groups.append(item.true_group)
        else:
            groups.append(None)
            need_predict.append(i)
    if need_predict:
        if group_classifier is None:
            raise ValueError(
                f"{len(need_predict)} items have no reference group and no "
                "group_classifier was given to predict one."
            )
        preds = group_classifier.predict([items[i].text for i in need_predict])
        for i, pred in zip(need_predict, preds, strict=True):
            groups[i] = pred
    return groups  # type: ignore[return-value]
