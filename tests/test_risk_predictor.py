import random

from CMSC848N_final_project.src.router.risk.risk_predictor import RiskPredictor

random.seed(0)

# Synthetic signal: "hard" problems (containing "dynamic programming") fail
# much more often than "easy" ones, and the group feature should pick up
# the same split, so a well-fit model should separate them with decent AUC.
GROUPS = ["dynamic_programming", "arrays_strings"]


def _make_dataset(n_per_group: int = 40):
    texts, groups, failed = [], [], []
    for group in GROUPS:
        fail_rate = 0.8 if group == "dynamic_programming" else 0.1
        for i in range(n_per_group):
            texts.append(f"Problem {i} about {group.replace('_', ' ')} with constraints")
            groups.append(group)
            failed.append(random.random() < fail_rate)
    return texts, groups, failed


def test_fit_predict_proba_in_range():
    texts, groups, failed = _make_dataset()
    model = RiskPredictor().fit(texts, groups, failed)
    risks = model.predict_proba(texts, groups)
    assert all(0.0 <= r <= 1.0 for r in risks)


def test_dp_group_gets_higher_average_risk_than_arrays_group():
    texts, groups, failed = _make_dataset()
    model = RiskPredictor().fit(texts, groups, failed)

    dp_texts = ["A new dynamic programming problem with constraints"] * 5
    dp_groups = ["dynamic_programming"] * 5
    arr_texts = ["A new arrays strings problem with constraints"] * 5
    arr_groups = ["arrays_strings"] * 5

    dp_risk = sum(model.predict_proba(dp_texts, dp_groups)) / 5
    arr_risk = sum(model.predict_proba(arr_texts, arr_groups)) / 5
    assert dp_risk > arr_risk


def test_evaluate_reports_auc_and_base_rate():
    texts, groups, failed = _make_dataset()
    model = RiskPredictor().fit(texts, groups, failed)
    result = model.evaluate(texts, groups, failed)
    assert result.n == len(texts)
    assert result.auc is not None
    assert result.auc > 0.6  # should clearly beat chance given the synthetic split


def test_save_and_load_round_trip(tmp_path):
    texts, groups, failed = _make_dataset()
    model = RiskPredictor().fit(texts, groups, failed)
    path = tmp_path / "risk_model.joblib"
    model.save(path)
    loaded = RiskPredictor.load(path)
    assert loaded.predict_proba(texts, groups) == model.predict_proba(texts, groups)
