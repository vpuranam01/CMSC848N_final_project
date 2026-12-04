import numpy as np

from router.cli.analyze_combined import curve_stats, share_curve
from router.risk.learned_router import fit_lr_router, sw_ranking
from router.risk.prompt_embeddings import embed_prompts


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def test_sw_ranking_follows_similar_battles():
    # two clusters: near [1,0] the large model wins, near [0,1] it is a tie
    E_tr = _unit([[1, 0.05], [1, -0.05], [0.05, 1], [-0.05, 1]])
    s_ok = np.array([False, False, True, True])
    l_ok = np.array([True, True, True, True])
    p = sw_ranking(E_tr, s_ok, l_ok, _unit([[1, 0], [0, 1]]))
    assert p[0] > p[1]
    assert 0.5 <= p[1] < p[0] <= 1.0


def test_sw_ranking_all_ties_is_half():
    E = _unit(np.random.default_rng(0).normal(size=(6, 4)))
    ok = np.array([True, False, True, False, True, False])
    assert np.allclose(sw_ranking(E, ok, ok, E[:2]), 0.5)


def test_fit_lr_router_learns_separable_label():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    y = X[:, 0] > 0
    model, C, auc = fit_lr_router(X, y, seed=0)
    assert auc > 0.9
    assert model.predict_proba(np.array([[3, 0, 0, 0, 0]]))[0, 1] > 0.9


def test_share_curve_endpoints_and_flag():
    S = np.array([True, False, True, False])
    L = np.array([True, True, False, False])
    score = np.array([0.1, 0.9, 0.2, 0.5])
    sh, p = share_curve(score, S, L, n_points=5)
    assert sh[0] == 0 and p[0] == S.mean()
    assert sh[-1] == 1 and p[-1] == L.mean()
    assert p[1] == 0.75   # top-1 is the large-only problem
    sh, _ = share_curve(score, S, L, flag=np.array([False, False, False, True]), n_points=5)
    assert sh[0] == 0.25   # flagged problem is escalated even at q = 0


def test_curve_stats():
    sh = np.linspace(0, 1, 11)
    st = curve_stats(sh, 0.6 + 0.2 * sh, large_pass=0.8)
    assert abs(st["area"] - 0.7) < 1e-9
    assert abs(st["pass_at_30pct"] - 0.66) < 1e-9
    assert abs(st["share_for_large_minus_1pt"] - 1.0) < 1e-9


def test_embed_prompts_caches(tmp_path):
    calls = []

    def fake(texts):
        calls.append(list(texts))
        return np.array([[len(t), 1.0] for t in texts])

    a = embed_prompts(["ab", "abc"], tmp_path, "fake/enc", encode_fn=fake)
    b = embed_prompts(["abc", "abcd"], tmp_path, "fake/enc", encode_fn=fake)
    assert a.shape == (2, 2) and b[0, 0] == 3 and b[1, 0] == 4
    assert calls == [["ab", "abc"], ["abcd"]]
