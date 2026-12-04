import numpy as np

from router.cli.analyze_combined import split_indices
from router.cli.learning_curve import doubling_slope


def test_doubling_slope():
    n = np.array([100, 200, 400, 800])
    assert abs(doubling_slope(n, 0.5 + 0.02 * np.log2(n / 100)) - 0.02) < 1e-9
    assert abs(doubling_slope(n, np.full(4, 0.55))) < 1e-9
    # NaN AUCs (a test set with one class) are skipped
    assert abs(doubling_slope(n, np.array([0.5, np.nan, 0.54, 0.56])) - 0.02) < 1e-9


def test_split_indices_partition_and_reproducible():
    rng = np.random.default_rng(0)
    bench = np.array(["he"] * 50 + ["mp"] * 150)
    y = rng.random(200) < 0.4
    tr, cal, te = split_indices(3, bench, y)
    assert sorted(np.concatenate([tr, cal, te]).tolist()) == list(range(200))
    tr2, cal2, te2 = split_indices(3, bench, y)
    assert np.array_equal(te, te2) and np.array_equal(tr, tr2)
