from CMSC848N_final_project.src.router.classification.group_classifier import GroupClassifier

# Small, clearly-separable synthetic corpus so a TF-IDF + logistic model
# can learn it deterministically without needing real benchmark data.
TEXTS = [
    "Compute the longest increasing subsequence using dynamic programming memoization",
    "Find the minimum number of coins using dynamic programming over a table",
    "Find shortest path in a graph using breadth first search traversal",
    "Determine if a tree is balanced using depth first search on nodes",
    "Reverse a string and check if it is a palindrome substring",
    "Sort an array of integers and remove duplicate elements",
    "Compute the greatest common divisor using number theory and math",
    "Greedily select the maximum number of non overlapping intervals",
] * 4
LABELS = [
    "dynamic_programming", "dynamic_programming",
    "graphs_trees", "graphs_trees",
    "arrays_strings", "arrays_strings",
    "math_greedy", "math_greedy",
] * 4


def test_fit_predict_recovers_labels():
    clf = GroupClassifier().fit(TEXTS, LABELS)
    preds = clf.predict(TEXTS)
    # Not asserting perfect accuracy (it's a tiny linear model) but it
    # should do well above chance (4 classes -> 25% baseline).
    acc = sum(p == y for p, y in zip(preds, LABELS, strict=True)) / len(LABELS)
    assert acc > 0.9


def test_predict_proba_sums_to_one_and_covers_classes():
    clf = GroupClassifier().fit(TEXTS, LABELS)
    probs = clf.predict_proba(TEXTS[:1])
    assert set(probs[0]) == set(LABELS)
    assert abs(sum(probs[0].values()) - 1.0) < 1e-6


def test_evaluate_returns_reasonable_metrics():
    clf = GroupClassifier().fit(TEXTS, LABELS)
    result = clf.evaluate(TEXTS, LABELS)
    assert 0.0 <= result.accuracy <= 1.0
    assert 0.0 <= result.macro_f1 <= 1.0
    assert result.accuracy > 0.9


def test_save_and_load_round_trip(tmp_path):
    clf = GroupClassifier().fit(TEXTS, LABELS)
    path = tmp_path / "group_clf.joblib"
    clf.save(path)
    loaded = GroupClassifier.load(path)
    assert loaded.predict(TEXTS) == clf.predict(TEXTS)
