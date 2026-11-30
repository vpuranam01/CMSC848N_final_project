"""Soft pass@1 labels (evaluation.soft_labels) and multi-sample generation
with resume (cli.run_baseline)."""

import itertools

import pytest

from router.cli import run_baseline
from router.config import ModelConfig, RunConfig
from router.data.types import Problem
from router.evaluation.soft_labels import (
    Thresholds,
    classify,
    compute_soft_labels,
    model_stats,
    wilson_interval,
)
from router.models.mock import MockModelClient
from router.storage import RunRecord, read_records


def _rec(task, model, passed, idx=None, call_error=None, ts="t"):
    return RunRecord(
        task_id=task, tags=[], model_name=model, model_id=f"m-{model}", prompt_text="",
        raw_response="", extracted_code="", passed=passed, score_reason="", latency_s=0.0,
        timestamp=ts, call_error=call_error, extra={} if idx is None else {"sample_idx": idx},
    )


@pytest.mark.parametrize(
    "small,large,expected",
    [
        (0.0, 1.0, "large_only"),
        (0.2, 0.8, "large_only"),  # thresholds are inclusive
        (1.0, 0.9, "both_pass"),
        (0.1, 0.0, "both_fail"),
        (0.9, 0.1, "small_only"),
        (0.5, 1.0, "uncertain"),
        (0.0, 0.6, "uncertain"),
    ],
)
def test_classify(small, large, expected):
    assert classify(small, large, Thresholds(0.2, 0.8)) == expected


def test_model_stats_excludes_call_errors_and_dedupes_retried_samples():
    recs = [
        _rec("t", "small", True, idx=0),
        _rec("t", "small", False, idx=1, call_error="timeout"),  # failed call ...
        _rec("t", "small", False, idx=1),  # ... retried on resume
        _rec("t", "small", True, idx=2),
    ]
    s = model_stats(recs)
    assert (s.n, s.k, s.n_call_errors) == (3, 2, 1)


def test_compute_soft_labels_buckets_problems():
    recs = (
        [_rec("A", "small", i < 1, idx=i) for i in range(10)]   # small 1/10
        + [_rec("A", "large", i < 9, idx=i) for i in range(10)]  # large 9/10
        + [_rec("B", "small", True, idx=i) for i in range(10)]
        + [_rec("B", "large", True, idx=i) for i in range(10)]
        + [_rec("C", "small", True, idx=0)]  # no large samples -> dropped
    )
    labels = {l.task_id: l for l in compute_soft_labels(recs)}
    assert set(labels) == {"A", "B"}
    assert labels["A"].outcome == "large_only"
    assert labels["A"].small.pass_rate == pytest.approx(0.1)
    assert labels["B"].outcome == "both_pass"


def test_wilson_interval_contains_point_estimate():
    lo, hi = wilson_interval(3, 10)
    assert 0.0 < lo < 0.3 < hi < 1.0
    assert wilson_interval(0, 0) == (0.0, 1.0)


PROBLEM = Problem(
    task_id="synthetic/0",
    prompt="def double(x):\n    \"\"\"Return x doubled.\"\"\"\n",
    canonical_solution="    return x * 2\n",
    test="def check(candidate):\n    assert candidate(3) == 6\n",
    entry_point="double",
)
GOOD = "```python\ndef double(x):\n    return x * 2\n```"
BAD = "```python\ndef double(x):\n    return x + 2\n```"


def _cfg(tmp_path, samples):
    return RunConfig(
        models=[
            ModelConfig(name="small", model_id="mock-small", backend="mock"),
            ModelConfig(name="large", model_id="mock-large", backend="mock"),
        ],
        samples_per_problem=samples,
        output_path=tmp_path / "run.jsonl",
        cache_dir=tmp_path,
    )


def test_run_baseline_multi_sample_records_indices_and_resumes(tmp_path, monkeypatch):
    calls = {"small": 0, "large": 0}
    # small passes every 4th call, large always passes
    small_answers = itertools.cycle([GOOD, BAD, BAD, BAD])

    def fake_client(model_cfg):
        def responder(_prompt):
            calls[model_cfg.name] += 1
            return next(small_answers) if model_cfg.name == "small" else GOOD
        return MockModelClient(model_cfg, responder=responder)

    monkeypatch.setattr(run_baseline, "load_benchmark", lambda *_, **__: [PROBLEM])
    monkeypatch.setattr(run_baseline, "build_client", fake_client)

    # First invocation: only 2 of the 4 samples (simulates an interrupted run).
    assert run_baseline.run(_cfg(tmp_path, samples=2))
    # Second invocation asks for 4: should generate only samples 2 and 3.
    assert run_baseline.run(_cfg(tmp_path, samples=4))
    assert calls == {"small": 4, "large": 4}

    recs = read_records(tmp_path / "run.jsonl")
    assert sorted(r.extra["sample_idx"] for r in recs if r.model_name == "small") == [0, 1, 2, 3]

    (label,) = compute_soft_labels(recs)
    assert (label.small.k, label.small.n) == (1, 4)
    assert (label.large.k, label.large.n) == (4, 4)
    assert label.outcome == "uncertain"  # small 1/4 = 0.25 is above the 0.2 'rarely' cutoff

    # A third run with nothing left to do generates nothing.
    assert run_baseline.run(_cfg(tmp_path, samples=4))
    assert calls == {"small": 4, "large": 4}
