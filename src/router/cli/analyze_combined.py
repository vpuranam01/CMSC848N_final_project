"""Hidden-state probe + docstring-example check, on the same problems.

Pool: HumanEval (164) + MBPP+ (378), both answered by the Zaratan vLLM
setup (temperature 0). These are the two benchmarks where the examples the
router can see differ from the hidden tests (our original MBPP prompts show
the very asserts that score them, so an example check there is the oracle).

Per random split of the pool (train/calib/test = 0.4/0.3/0.3, stratified by
benchmark x small-model outcome), on test:

  always_small / always_large / oracle     reference points
  probe            pre-generation: LR on the 1.5B's last-prompt-token hidden
                   state; CRC threshold (alpha) on calib.
  example_cascade  post-generation (Aadesh): run the 1.5B, escalate iff its
                   answer fails an example shown in the prompt. No threshold.
  probe_then_check probe first (high risk -> 7B, the 1.5B never runs), then
                   the example check on the rest. The probe threshold is
                   calibrated by CRC on the calib problems the check does NOT
                   flag, i.e. on exactly the set that can end up kept, so the
                   (F+1)/(k+1) bound is on the final kept set.
  stacked_post     post-generation: LR on [probe score, flagged, share of
                   examples failed, has examples, answer log-prob/entropy];
                   CRC on calib.
  probe_transfer   the probe trained ONLY on original-MBPP problems that are
                   not in MBPP+ (no pool data): does it transfer?

Learned-router baselines from the literature (risk.learned_router), all
pre-generation and all on a frozen off-the-shelf text encoder's prompt
embedding (BGE-small by default, not either code model):

  hybrid_det       Hybrid LLM r_det: logistic head, label = large-only
                   (small fails AND large passes).
  hybrid_fail      same model, our label (small fails): isolates the label.
  routellm_sw      RouteLLM similarity-weighted ranking: P(large beats small)
                   from similarity-weighted training "battles".

Each scored router gets a CRC point at alpha AND a full quality vs
large-share curve (its threshold swept on test), averaged over splits and
plotted to quality_vs_large_share.png.

Paired comparisons (evaluation.paired): A - B on the same test problems,
with a 95% bootstrap interval over problems, both at each router's alpha
threshold and at a fixed share sent to the 7B (--budget) against random
routing, so "is A really better than B?" has an answer that is not hidden
by how easy each split happened to be.

Probe training data = pool train split + original MBPP problems whose task
number is not in MBPP+ (disjoint tasks, so no problem leaks into test).

Cost columns: `to_large` = share answered by the 7B; `small_runs` = share
where the 1.5B generated at all; `both_ran` = 1.5B ran and was then
escalated (paid twice).

Usage (defaults are the committed Zaratan records and signals):
    PYTHONPATH=src python -m router.cli.analyze_combined \\
        [--mbpp-plus-records data/results/zaratan/zaratan_mbpp_plus_baseline.jsonl] \\
        [--mbpp-plus-signals data/results/signals_<job>.npz]
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from router.calibration.thresholds import _search_threshold
from router.data.benchmarks import load_problems
from router.evaluation.example_check import run_examples, validate_examples
from router.evaluation.paired import OutcomeAccumulator, at_budget, paired_bootstrap, random_at_budget
from router.risk.learned_router import fit_lr_router, sw_ranking
from router.risk.prompt_embeddings import DEFAULT_ENCODER, embed_prompts

POST_SCALARS = ["answer_logprob_mean", "answer_logprob_min", "answer_entropy_mean"]


def _lr(C: float = 1.0):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced"))


def _records(path: str, rename, keep) -> dict[str, dict[str, dict]]:
    """{model_name: {key: record}} for task ids passing `keep`, first record wins."""
    out: dict[str, dict[str, dict]] = {"small": {}, "large": {}}
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if not keep(r["task_id"]) or r.get("call_error") or r["model_name"] not in out:
            continue
        out[r["model_name"]].setdefault(rename(r["task_id"]), r)
    return out


def _signals(path: str, rename, keep) -> dict[str, dict]:
    z = np.load(path, allow_pickle=False)
    names = list(z["scalar_names"])
    layers = [int(l) for l in z["layers"]]
    out = {}
    for k, t in enumerate(z["task_ids"]):
        t = str(t)
        if keep(t):
            out[rename(t)] = {
                "hidden": z["hidden_last"][k].astype(np.float32),   # [layers, H]
                "scalars": {n: float(z["scalars"][k, j]) for j, n in enumerate(names)},
                "passed": bool(z["passed"][k]),
            }
    return {"layers": layers, "by_key": out}


def example_checks(problems: dict, small: dict[str, dict], cache: Path, workers: int = 8) -> dict[str, dict]:
    """{key: {n_examples, n_failed, flagged, crashed}}; cached as JSONL."""
    done = {}
    if cache.exists():
        for line in open(cache, encoding="utf-8"):
            r = json.loads(line)
            done[r["key"]] = r
    todo = [k for k in small if k not in done]
    if todo:
        print(f"example check: running {len(todo)} answers ({len(done)} cached)")

        def one(k):
            p = problems[k]
            ex = validate_examples(p)
            c = run_examples(small[k]["extracted_code"] or "", p, ex)
            return {"key": k, "n_examples": c.n_examples, "n_failed": c.n_failed,
                    "crashed": c.crashed, "flagged": c.flagged}

        with ThreadPoolExecutor(workers) as pool:
            new = list(pool.map(one, todo))
        with open(cache, "a", encoding="utf-8") as f:
            for r in new:
                f.write(json.dumps(r) + "\n")
                done[r["key"]] = r
    return done


def _crc(score_cal, fail_cal, alpha):
    tau, _ = _search_threshold(list(map(float, score_cal)), list(map(bool, fail_cal)), alpha)
    return tau


def _outcome(to_large, small_ran, s_ok, l_ok) -> dict:
    kept = ~to_large
    return {
        "pass": float(np.where(to_large, l_ok, s_ok).mean()),
        "to_large": float(to_large.mean()),
        "small_runs": float(small_ran.mean()),
        "both_ran": float((small_ran & to_large).mean()),
        "retained_failure": float((~s_ok[kept]).mean()) if kept.any() else None,
        "n_kept": int(kept.sum()),
    }


def _fit_probe(H_tr, y_tr, layers, seed):
    """Pick layer and C by 5-fold CV AUC on train; return (layer index, C, cv auc)."""
    best = None
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    for j in range(len(layers)):
        for C in (0.001, 0.01, 0.1):
            oof = cross_val_predict(_lr(C), H_tr[:, j], y_tr, cv=cv, method="predict_proba")[:, 1]
            auc = roc_auc_score(y_tr, oof)
            if best is None or auc > best[2]:
                best = (j, C, auc)
    return best


def split_indices(seed: int, bench: np.ndarray, y: np.ndarray):
    """(train, calib, test) pool indices = 0.4/0.3/0.3, stratified by
    benchmark x small-model outcome. Shared with cli.learning_curve."""
    strat = np.array([f"{b}:{int(v)}" for b, v in zip(bench, y)])
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, train_size=0.4, random_state=seed, stratify=strat)
    cal, te = train_test_split(rest, train_size=0.5, random_state=seed, stratify=strat[rest])
    return tr, cal, te


def learned_scores(tr, E, s_ok, l_ok, extra_E, extra_s_ok, extra_l_ok, seed) -> tuple[dict, dict]:
    """Scores on ALL pool problems for the learned-router baselines, trained
    on pool-train + the extra original-MBPP problems; plus fit info."""
    E_tr = np.concatenate([E[tr], extra_E])
    s_tr = np.concatenate([s_ok[tr], extra_s_ok])
    l_tr = np.concatenate([l_ok[tr], extra_l_ok])
    scores, info = {}, {}
    for name, label in (("hybrid_det", ~s_tr & l_tr), ("hybrid_fail", ~s_tr)):
        model, C, cv_auc = fit_lr_router(E_tr, label, seed)
        scores[name] = model.predict_proba(E)[:, 1]
        info[name] = {"C": C, "train_cv_auc": cv_auc}
    scores["routellm_sw"] = sw_ranking(E_tr, s_tr, l_tr, E)
    return scores, info


def one_split(seed, keys, bench, y, s_ok, l_ok, H, flag, frac_failed, has_ex, post, extra_H, extra_y,
              layers, alpha, decisions: dict | None = None, learned: dict | None = None,
              scores: dict | None = None) -> dict:
    """If `decisions` is given, it is filled with {router: {"test", "to_large",
    "small_ran", "score"}} (test indices, the two masks over them, and the
    router's score on them, or None for fixed rules), so other analyses
    (cli.analyze_cost) can score exactly the same routing decisions.

    If `scores` is given, it is filled with {"split": (train, calib, test),
    "probe", "stacked_post"}: those scores on ALL pool problems, so other
    analyses (cli.analyze_ablations) can recalibrate their thresholds.

    `learned` = {"E", "extra_E", "extra_s_ok", "extra_l_ok"} adds the
    learned-router baselines (prompt embeddings for pool and extra problems)."""
    tr, cal, te = split_indices(seed, bench, y)

    H_tr = np.concatenate([H[tr], extra_H])
    y_tr = np.concatenate([y[tr], extra_y])
    j, C, cv_auc = _fit_probe(H_tr, y_tr, layers, seed)
    probe = _lr(C).fit(H_tr[:, j], y_tr)
    p_all = probe.predict_proba(H[:, j])[:, 1]

    # transfer-only probe: same layer/C choice procedure, original-MBPP data only
    jt, Ct, _ = _fit_probe(extra_H, extra_y, layers, seed)
    p_tr_only = _lr(Ct).fit(extra_H[:, jt], extra_y).predict_proba(H[:, jt])[:, 1]

    # out-of-fold probe scores on pool-train for the stacked model
    oof = np.zeros(len(tr))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, y[tr]):
        m = _lr(C).fit(np.concatenate([H[tr[a], j], extra_H[:, j]]), np.concatenate([y[tr[a]], extra_y]))
        oof[b] = m.predict_proba(H[tr[b], j])[:, 1]
    X_post = np.column_stack([flag, frac_failed, has_ex, post])
    stack_tr = np.column_stack([oof, X_post[tr]])
    stacker = _lr().fit(stack_tr, y[tr])
    s_post = stacker.predict_proba(np.column_stack([p_all, X_post]))[:, 1]
    if scores is not None:
        scores.update(split=(tr, cal, te), probe=p_all, stacked_post=s_post)

    S, L, ones = s_ok[te], l_ok[te], np.ones(len(te), bool)
    res = {"n_test": len(te), "probe_layer": layers[j], "probe_C": C, "probe_train_cv_auc": cv_auc}

    def outcome(name, to_large, small_ran, score=None) -> dict:
        if decisions is not None:
            decisions[name] = {"test": te, "to_large": to_large, "small_ran": small_ran, "score": score}
        res[name] = _outcome(to_large, small_ran, S, L)
        return res[name]

    outcome("always_small", ~ones, ones)
    outcome("always_large", ones, ~ones)
    outcome("oracle", ~S & L, ones)

    for name, sc in (("probe", p_all), ("probe_transfer", p_tr_only)):
        tau = _crc(sc[cal], y[cal], alpha)
        outcome(name, sc[te] > tau, sc[te] <= tau, sc[te])
        res[name]["auc"] = float(roc_auc_score(y[te], sc[te]))
        res[name]["tau_finite"] = bool(np.isfinite(tau))

    outcome("example_cascade", flag[te], ones)
    res["example_cascade"]["auc"] = float(roc_auc_score(y[te], flag[te] + 1e-3 * frac_failed[te]))

    ok_cal = cal[~flag[cal]]
    tau = _crc(p_all[ok_cal], y[ok_cal], alpha)
    pre = p_all[te] > tau
    outcome("probe_then_check", pre | flag[te], ~pre, p_all[te])
    res["probe_then_check"]["tau_finite"] = bool(np.isfinite(tau))

    tau = _crc(s_post[cal], y[cal], alpha)
    outcome("stacked_post", s_post[te] > tau, ones, s_post[te])
    res["stacked_post"]["auc"] = float(roc_auc_score(y[te], s_post[te]))

    if learned is not None:
        scores, info = learned_scores(tr, learned["E"], s_ok, l_ok, learned["extra_E"],
                                      learned["extra_s_ok"], learned["extra_l_ok"], seed)
        gain = ~s_ok & l_ok
        for name in LEARNED:
            sc = scores[name]
            tau = _crc(sc[cal], y[cal], alpha)   # same (F+1)/(k+1) risk as every other router
            outcome(name, sc[te] > tau, sc[te] <= tau, sc[te])
            res[name].update(info.get(name, {}))
            res[name]["auc"] = float(roc_auc_score(y[te], sc[te]))
            res[name]["auc_large_only"] = float(roc_auc_score(gain[te], sc[te]))
            res[name]["tau_finite"] = bool(np.isfinite(tau))
    return res


LEARNED = ["hybrid_det", "hybrid_fail", "routellm_sw"]
ROUTERS = ["always_small", "always_large", "oracle", "probe", "probe_transfer",
           "example_cascade", "probe_then_check", "stacked_post", *LEARNED]
METRICS = ["pass", "to_large", "small_runs", "both_ran", "retained_failure", "auc", "auc_large_only"]

# Routers whose score can be swept into a quality vs large-share curve.
CURVE_ROUTERS = ["probe", "probe_then_check", "stacked_post", *LEARNED]

# Paired comparisons (A, B): A - B on the same test problems, with a
# bootstrap interval over problems (evaluation.paired).
# 1) at each router's own alpha threshold: problems solved and share to the 7B
ALPHA_PAIRS = [
    ("example_cascade", "always_large"),
    ("example_cascade", "probe_then_check"),
    ("example_cascade", "stacked_post"),
    ("example_cascade", "probe"),
    ("example_cascade", "hybrid_det"),
    ("example_cascade", "routellm_sw"),
    ("probe", "always_large"),
    ("hybrid_det", "always_large"),
]
# 2) at a fixed share sent to the 7B (--budget): each scored router's top
#    share by score vs the same share chosen at random ("random")
BUDGET_PAIRS = [
    ("stacked_post", "random"),
    ("probe", "random"),
    ("hybrid_det", "random"),
    ("hybrid_fail", "random"),
    ("routellm_sw", "random"),
    ("probe", "hybrid_det"),
    ("stacked_post", "probe"),
]
BUDGET_ROUTERS = ["probe", "stacked_post", *LEARNED]


def accumulate_split(acc: OutcomeAccumulator, acc_budget: OutcomeAccumulator, pool: dict,
                     decisions: dict, budget: float) -> None:
    """Record one split's per-problem outcomes for the paired comparisons."""
    te = decisions["always_large"]["test"]
    S, L = pool["s_ok"][te], pool["l_ok"][te]
    for name, d in decisions.items():
        acc.add(name, te, correct=np.where(d["to_large"], L, S), to_large=d["to_large"])
    for name in BUDGET_ROUTERS:
        if name in decisions:
            c, t = at_budget(decisions[name]["score"], S, L, budget)
            acc_budget.add(name, te, correct=c, to_large=t)
    c, t = random_at_budget(S, L, budget)
    acc_budget.add("random", te, correct=c, to_large=t)


def paired_report(acc: OutcomeAccumulator, acc_budget: OutcomeAccumulator, budget: float) -> dict:
    out = {"budget": budget, "at_alpha": [], "at_budget": []}
    for a, b in ALPHA_PAIRS:
        if a in acc.names() and b in acc.names():
            out["at_alpha"].append({
                "a": a, "b": b,
                "pass": paired_bootstrap(acc.per_problem(a, "correct"), acc.per_problem(b, "correct")),
                "to_large": paired_bootstrap(acc.per_problem(a, "to_large"), acc.per_problem(b, "to_large")),
            })
    for a, b in BUDGET_PAIRS:
        if a in acc_budget.names() and b in acc_budget.names():
            out["at_budget"].append({
                "a": a, "b": b,
                "pass": paired_bootstrap(acc_budget.per_problem(a, "correct"),
                                         acc_budget.per_problem(b, "correct")),
            })
    return out


def _print_paired(paired: dict) -> None:
    ci = lambda r: f"{r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"
    real = lambda r: "yes" if r["excludes_zero"] else "no"
    print("\n== paired differences A - B on the same test problems, 95% bootstrap interval over problems ==")
    print("   real? = the interval excludes 0")
    print("  at each router's alpha threshold:")
    print(f"  {'A':16s} {'B':16s} {'solved A-B':>26s} {'real?':>5s} {'to 7B A-B':>26s} {'real?':>5s}")
    for r in paired["at_alpha"]:
        print(f"  {r['a']:16s} {r['b']:16s} {ci(r['pass']):>26s} {real(r['pass']):>5s} "
              f"{ci(r['to_large']):>26s} {real(r['to_large']):>5s}")
    print(f"  at a fixed {paired['budget']:.0%} of problems sent to the 7B:")
    print(f"  {'A':16s} {'B':16s} {'solved A-B':>26s} {'real?':>5s}")
    for r in paired["at_budget"]:
        print(f"  {r['a']:16s} {r['b']:16s} {ci(r['pass']):>26s} {real(r['pass']):>5s}")


def share_curve(score, S, L, flag=None, n_points: int = 51) -> tuple[np.ndarray, np.ndarray]:
    """(share sent to the 7B, pass rate) as the top-q share by `score` is
    escalated, q = 0..1. With `flag`, problems the example check flags are
    escalated too (probe_then_check: q = 0 is the example check alone)."""
    rank = np.argsort(-np.asarray(score), kind="stable")
    n = len(S)
    shares, passes = [], []
    for q in np.linspace(0, 1, n_points):
        esc = np.zeros(n, bool)
        esc[rank[: int(round(q * n))]] = True
        if flag is not None:
            esc |= flag
        shares.append(esc.mean())
        passes.append(float(np.where(esc, L, S).mean()))
    return np.array(shares), np.array(passes)


def curve_stats(shares, passes, large_pass: float) -> dict:
    """Area under pass vs share, pass at 30% to the 7B, and the smallest share
    reaching always-7B quality minus 1 point (None if never).

    The area is only comparable over the full range 0..1 of shares, so it is
    None for a curve that cannot reach share 0 (probe_then_check: the example
    check escalates its flagged problems at every threshold)."""
    order = np.argsort(shares, kind="stable")
    x, p = shares[order], passes[order]
    ok = np.where(p >= large_pass - 0.01)[0]
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return {"area": float(trapz(p, x)) if x[0] == 0 else None,
            "pass_at_30pct": float(np.interp(0.3, x, p)),
            "share_for_large_minus_1pt": float(x[ok[0]]) if len(ok) else None}


def add_pool_args(ap: argparse.ArgumentParser) -> None:
    """The inputs that define the pool; shared with cli.analyze_cost."""
    ap.add_argument("--he-records", default="data/results/zaratan_t0_he_mbpp_baseline.jsonl",
                    help="HumanEval + original MBPP records (Zaratan, t=0)")
    ap.add_argument("--he-signals", default="data/results/signals_8659356.npz",
                    help="signals for those records (HumanEval + original MBPP)")
    ap.add_argument("--mbpp-plus-records", default="data/results/zaratan/zaratan_mbpp_plus_baseline.jsonl")
    ap.add_argument("--mbpp-plus-signals", default="data/results/signals_8661426.npz")
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--encoder", default=DEFAULT_ENCODER,
                    help="Hugging Face text encoder for the learned-router baselines' prompt embeddings")
    ap.add_argument("--no-learned", action="store_true", help="skip the learned-router baselines")


def load_pool(args, check_cache: Path) -> dict:
    """Everything one_split needs, plus the raw small/large records per key."""
    mp_problems = load_problems("mbpp_plus", cache_dir=args.cache_dir)
    mp_nums = {p.task_id.split("/")[1] for p in mp_problems}
    is_he = lambda t: t.startswith("HumanEval/")
    same = lambda t: t
    to_mp = lambda t: "MbppPlus/" + t.split("/")[1]   # MBPP+ reuses "Mbpp/<n>" ids: keep them apart
    is_mbpp_disjoint = lambda t: t.startswith("Mbpp/") and t.split("/")[1] not in mp_nums

    problems = {p.task_id: p for p in load_problems("humaneval", cache_dir=args.cache_dir)}
    problems.update({to_mp(p.task_id): p for p in mp_problems})

    he = _records(args.he_records, same, is_he)
    mp = _records(args.mbpp_plus_records, to_mp, lambda t: t.startswith("Mbpp/"))
    small = {**he["small"], **mp["small"]}
    large = {**he["large"], **mp["large"]}

    sig_he = _signals(args.he_signals, same, lambda t: is_he(t) or is_mbpp_disjoint(t))
    sig_mp = _signals(args.mbpp_plus_signals, to_mp, lambda t: t.startswith("Mbpp/"))
    assert sig_he["layers"] == sig_mp["layers"], "signals files use different layers"
    layers = sig_he["layers"]
    sig = {**sig_he["by_key"], **sig_mp["by_key"]}

    keys = sorted(k for k in small if k in large and k in sig and k in problems)
    dropped = len(small) - len(keys)
    print(f"pool: {len(keys)} problems "
          f"({sum(is_he(k) for k in keys)} HumanEval, {sum(k.startswith('MbppPlus/') for k in keys)} MBPP+); "
          f"{dropped} small answers without a large answer / signals / problem")
    mism = sum(sig[k]["passed"] != bool(small[k]["passed"]) for k in keys)
    assert mism == 0, f"{mism} label mismatches between signals and records"

    checks = example_checks(problems, {k: small[k] for k in keys}, check_cache)

    s_ok = np.array([bool(small[k]["passed"]) for k in keys])
    n_ex = np.array([checks[k]["n_examples"] for k in keys])
    post = np.array([[sig[k]["scalars"][n] for n in POST_SCALARS] for k in keys])
    extra_keys = sorted(k for k in sig_he["by_key"] if is_mbpp_disjoint(k))
    print(f"extra probe training data: {len(extra_keys)} original-MBPP problems not in MBPP+")

    learned = None
    if not getattr(args, "no_learned", False):
        # Learned routers train on the same extra problems; they also need the 7B's label.
        ex = _records(args.he_records, same, is_mbpp_disjoint)
        lr_extra = [k for k in extra_keys if k in ex["small"] and k in ex["large"]]
        texts = [small[k]["prompt_text"] for k in keys] + [ex["small"][k]["prompt_text"] for k in lr_extra]
        emb = embed_prompts(texts, args.cache_dir, getattr(args, "encoder", DEFAULT_ENCODER))
        learned = {
            "E": emb[: len(keys)],
            "extra_E": emb[len(keys):],
            "extra_s_ok": np.array([bool(ex["small"][k]["passed"]) for k in lr_extra]),
            "extra_l_ok": np.array([bool(ex["large"][k]["passed"]) for k in lr_extra]),
        }
        print(f"learned routers: {len(lr_extra)} extra original-MBPP problems with both models' labels "
              f"({int((~learned['extra_s_ok'] & learned['extra_l_ok']).sum())} large-only)")
    return {
        "keys": keys,
        "problems": {k: problems[k] for k in keys},
        "extra_keys": extra_keys,   # task ids behind extra_H / extra_y, same order
        "small": {k: small[k] for k in keys},
        "large": {k: large[k] for k in keys},
        "bench": np.array(["he" if is_he(k) else "mp" for k in keys]),
        "s_ok": s_ok,
        "l_ok": np.array([bool(large[k]["passed"]) for k in keys]),
        "y": ~s_ok,
        "H": np.stack([sig[k]["hidden"] for k in keys]),
        "flag": np.array([checks[k]["flagged"] for k in keys]),
        "n_ex": n_ex,
        "frac_failed": np.array([checks[k]["n_failed"] / max(1, checks[k]["n_examples"]) for k in keys]),
        "has_ex": (n_ex > 0).astype(float),
        "post": np.where(np.isnan(post), np.nanmean(post, 0), post),
        "extra_H": np.stack([sig[k]["hidden"] for k in extra_keys]),
        "extra_y": np.array([not sig[k]["passed"] for k in extra_keys]),
        "layers": layers,
        "learned": learned,
    }


def run_split(pool: dict, seed: int, alpha: float, decisions: dict | None = None,
              scores: dict | None = None) -> dict:
    p = pool
    return one_split(seed, p["keys"], p["bench"], p["y"], p["s_ok"], p["l_ok"], p["H"], p["flag"],
                     p["frac_failed"], p["has_ex"], p["post"], p["extra_H"], p["extra_y"],
                     p["layers"], alpha, decisions, p.get("learned"), scores)


def split_curves(pool: dict, decisions: dict, n_points: int = 51) -> dict:
    """{router: (shares, passes)} on one split's test problems."""
    te = decisions["always_large"]["test"]
    S, L = pool["s_ok"][te], pool["l_ok"][te]
    # oracle: large-only first, then both-fail, then both-pass, small-only last
    prio = np.where(~S & L, 3, np.where(~S, 2, np.where(L, 1, 0))).astype(float)
    out = {"oracle": share_curve(prio, S, L, n_points=n_points)}
    for name in CURVE_ROUTERS:
        if name in decisions:
            flag = pool["flag"][te] if name == "probe_then_check" else None
            out[name] = share_curve(decisions[name]["score"], S, L, flag, n_points)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_pool_args(ap)
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--n-points", type=int, default=51, help="points per quality vs large-share curve")
    ap.add_argument("--budget", type=float, default=0.3,
                    help="share sent to the 7B for the fixed-budget paired comparisons")
    ap.add_argument("--out-dir", default="data/results/analysis_combined")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    pool = load_pool(args, out / "example_checks.jsonl")
    keys, bench, y, s_ok, l_ok = pool["keys"], pool["bench"], pool["y"], pool["s_ok"], pool["l_ok"]
    flag, n_ex = pool["flag"], pool["n_ex"]

    # whole-pool facts (no split needed)
    facts = {"n": len(keys), "n_extra_train": len(pool["extra_y"]), "alpha": args.alpha}
    for b, name in (("he", "HumanEval"), ("mp", "MBPP+"), (None, "all")):
        m = np.ones(len(keys), bool) if b is None else bench == b
        f = y[m]
        facts[name] = {
            "n": int(m.sum()), "small_pass": float(s_ok[m].mean()), "large_pass": float(l_ok[m].mean()),
            "large_only": int((~s_ok[m] & l_ok[m]).sum()),
            "with_examples": int((n_ex[m] > 0).sum()),
            "check_catches_failures": f"{int((flag[m] & f).sum())}/{int(f.sum())}",
            "check_false_alarms": f"{int((flag[m] & ~f).sum())}/{int((~f).sum())}",
            "check_catches_large_only": f"{int((flag[m] & ~s_ok[m] & l_ok[m]).sum())}/{int((~s_ok[m] & l_ok[m]).sum())}",
        }

    runs, curves_per_split = [], []
    acc, acc_budget = OutcomeAccumulator(len(keys)), OutcomeAccumulator(len(keys))
    for seed in range(args.seeds):
        dec: dict = {}
        runs.append(run_split(pool, seed, args.alpha, dec))
        curves_per_split.append(split_curves(pool, dec, args.n_points))
        accumulate_split(acc, acc_budget, pool, dec, args.budget)
        r = runs[-1]
        learned_msg = "".join(f" | {n} auc {r[n]['auc']:.3f}" for n in LEARNED if n in r)
        print(f"  seed {seed:2d}: probe auc {r['probe']['auc']:.3f} to_large {r['probe']['to_large']:.2f} | "
              f"probe_then_check pass {r['probe_then_check']['pass']:.3f} to_large "
              f"{r['probe_then_check']['to_large']:.2f} | large {r['always_large']['pass']:.3f}"
              f"{learned_msg}", flush=True)

    routers = [n for n in ROUTERS if n in runs[0]]
    # mean curve over splits, point by point (every split has the same test size)
    curves = {name: {"share": np.mean([c[name][0] for c in curves_per_split], axis=0),
                     "pass": np.mean([c[name][1] for c in curves_per_split], axis=0)}
              for name in curves_per_split[0]}
    large_pass = float(np.mean([r["always_large"]["pass"] for r in runs]))
    curve_summary = {name: curve_stats(c["share"], c["pass"], large_pass) for name, c in curves.items()}

    summary = {}
    for name in routers:
        summary[name] = {}
        for m in METRICS:
            v = [r[name].get(m) for r in runs]
            v = np.array([x for x in v if x is not None], float)
            if len(v):
                summary[name][m] = {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}
        if name not in ("always_small", "always_large", "oracle"):
            d = np.array([r[name]["pass"] - r["always_large"]["pass"] for r in runs])
            summary[name]["pass_minus_always_large"] = {"mean": float(d.mean()), "min": float(d.min()),
                                                        "max": float(d.max())}
            rf = [r[name]["retained_failure"] for r in runs if r[name]["retained_failure"] is not None]
            summary[name]["share_of_splits_over_alpha"] = float(np.mean(np.array(rf) > args.alpha)) if rf else None

    paired = paired_report(acc, acc_budget, args.budget)
    report = {"facts": facts, "summary": summary, "curve_summary": curve_summary, "paired": paired,
              "curves_mean_over_splits": {n: {k: v.tolist() for k, v in c.items()} for n, c in curves.items()},
              "per_split": runs}
    (out / "combined_report.json").write_text(json.dumps(report, indent=2, default=float))
    plot_quality_curves(out / "quality_vs_large_share.png", summary, curves, args.seeds, runs[0]["n_test"])

    print("\n== pool ==")
    for name in ("HumanEval", "MBPP+", "all"):
        print(f"  {name}: {facts[name]}")
    print(f"\n== {args.seeds} splits, alpha={args.alpha}, test n={runs[0]['n_test']} (mean [min, max]) ==")
    print(f"  {'router':18s} {'pass':>20s} {'vs large':>9s} {'to 7B':>18s} {'1.5B ran':>9s} {'both ran':>9s} "
          f"{'retained fail':>20s} {'>alpha':>7s} {'AUC':>6s}")
    fmt = lambda d: f"{d['mean']:.3f} [{d['min']:.2f},{d['max']:.2f}]"
    for name in routers:
        s = summary[name]
        vs = f"{s['pass_minus_always_large']['mean']:+.3f}" if "pass_minus_always_large" in s else ""
        over = s.get("share_of_splits_over_alpha")
        print(f"  {name:18s} {fmt(s['pass']):>20s} {vs:>9s} {fmt(s['to_large']):>18s} "
              f"{s['small_runs']['mean']:9.2f} {s['both_ran']['mean']:9.2f} "
              f"{fmt(s['retained_failure']) if 'retained_failure' in s else '':>20s} "
              f"{'' if over is None else f'{over:.0%}':>7s} "
              f"{s['auc']['mean'] if 'auc' in s else float('nan'):6.3f}")
    print("\n== quality vs share sent to the 7B (threshold swept on test, mean curve over splits) ==")
    print(f"  {'router':18s} {'area':>6s} {'pass @30% to 7B':>16s} {'share for 7B-1pt':>17s}")
    for name, c in curve_summary.items():
        sh = c["share_for_large_minus_1pt"]
        area = "   n/a" if c["area"] is None else f"{c['area']:6.3f}"
        print(f"  {name:18s} {area} {c['pass_at_30pct']:16.3f} {'never' if sh is None else f'{sh:.0%}':>17s}")
    _print_paired(paired)
    print(f"\nwrote {out}/combined_report.json, quality_vs_large_share.png")


CURVE_STYLE = {  # router: (label, colour)
    "oracle": ("Perfect router", "#898781"),
    "probe": ("Hidden-state probe (pre-gen)", "#2a78d6"),
    "hybrid_det": ("Hybrid LLM-style: prompt emb., label large-only (pre-gen)", "#9b4dca"),
    "hybrid_fail": ("Prompt emb., label small-fails (pre-gen)", "#c78ae6"),
    "routellm_sw": ("RouteLLM SW ranking (pre-gen)", "#d4a017"),
    "probe_then_check": ("Probe, then example check", "#eb6834"),
    "stacked_post": ("Example check + confidence (post-gen)", "#1baf7a"),
}
POINT_STYLE = {  # router: (label, text offset in points, ha)
    "always_small": ("Always 1.5B", (8, -4), "left"),
    "always_large": ("Always 7B", (-8, -14), "right"),
    "example_cascade": ("Example check", (8, -14), "left"),
}


def plot_quality_curves(path: Path, summary: dict, curves: dict, seeds: int, n_test: int) -> None:
    """Pass rate vs share sent to the 7B: curves for scored routers (dots =
    their CRC point at alpha), single points for fixed rules."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    ink, ink2, muted, grid, axis, surface = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
    with plt.rc_context({"font.family": ["Arial", "DejaVu Sans"], "font.size": 10}):
        fig, ax = plt.subplots(figsize=(8.5, 5.6), facecolor=surface)
        ax.set_facecolor(surface)
        for name, (label, color) in CURVE_STYLE.items():
            if name not in curves:
                continue
            c = curves[name]
            ls = "--" if name == "oracle" else "-"
            ax.plot(c["share"], c["pass"], ls, color=color, lw=2 if name != "oracle" else 1.3,
                    label=label, zorder=3)
            if name in summary and name != "oracle":   # the alpha operating point
                ax.plot(summary[name]["to_large"]["mean"], summary[name]["pass"]["mean"], "o", ms=6,
                        color=color, mec=surface, mew=1.5, zorder=4)
        for name, (label, offset, ha) in POINT_STYLE.items():
            x, y = summary[name]["to_large"]["mean"], summary[name]["pass"]["mean"]
            ax.plot(x, y, "D" if name == "example_cascade" else "s", ms=8, color=ink, mec=surface,
                    mew=1.5, zorder=5)
            ax.annotate(label, (x, y), xytext=offset, textcoords="offset points", ha=ha,
                        fontsize=9, color=ink2)
        ax.axhline(summary["always_large"]["pass"]["mean"], color=axis, lw=0.8, ls=":", zorder=1)
        ax.grid(color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(axis)
        ax.tick_params(colors=axis, labelcolor=muted)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_xlabel("Share of problems answered by the 7B", color=ink2)
        ax.set_ylabel("Problems solved (test split)", color=ink2)
        ax.set_title(f"Problems solved vs. large-model share (HumanEval + MBPP+, mean over {seeds} splits "
                     f"of {n_test} test problems)\ncurves: threshold swept; dots: threshold set at alpha",
                     color=ink, loc="left", fontsize=10.5)
        ax.legend(frameon=False, loc="lower right", fontsize=8.5, labelcolor=ink2)
        fig.tight_layout()
        fig.savefig(path, dpi=150, facecolor=surface)
        plt.close(fig)


if __name__ == "__main__":
    main()
