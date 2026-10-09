import pytest

from CMSC848N_final_project.src.router.evaluation.dataset import EvalItem, split_fingerprint, validate_split_fingerprint


def _item(task_id):
    return EvalItem(task_id, "x", None, small_passed=True, large_passed=True, small_latency_s=1, large_latency_s=1)


def test_fingerprint_captures_exact_membership():
    train = [_item("a"), _item("b")]
    calib = [_item("c")]
    test = [_item("d")]
    fp = split_fingerprint(train, calib, test)
    assert fp["train_task_ids"] == ["a", "b"]
    assert fp["calib_task_ids"] == ["c"]
    assert fp["test_task_ids"] == ["d"]


def test_validate_passes_on_identical_fingerprints():
    fp = split_fingerprint([_item("a")], [_item("b")], [_item("c")])
    validate_split_fingerprint(fp, fp, keys=("train_task_ids", "calib_task_ids"))  # no raise


def test_validate_raises_on_mismatched_calib_set():
    expected = split_fingerprint([_item("a")], [_item("b")], [_item("c")])
    actual = split_fingerprint([_item("a")], [_item("x")], [_item("c")])  # different calib item
    with pytest.raises(ValueError, match="Split mismatch"):
        validate_split_fingerprint(expected, actual, keys=("calib_task_ids",))


def test_validate_ignores_keys_not_requested():
    expected = split_fingerprint([_item("a")], [_item("b")], [_item("c")])
    actual = split_fingerprint([_item("different")], [_item("b")], [_item("c")])
    # train_task_ids differs, but we only check calib -- should not raise.
    validate_split_fingerprint(expected, actual, keys=("calib_task_ids",))
