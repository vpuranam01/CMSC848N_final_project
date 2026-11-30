"""Analyses added after the midterm feedback, all on existing results (CPU only):

1. Quality vs large-model-share curves for every router score, instead of
   single operating points (feedback point 4). Each curve sweeps the share of
   test problems sent to the large model, escalating the highest-scored first.
2. Baselines (feedback point 4):
     * tfidf_risk      -- our risk predictor (TF-IDF + group, predicts "small fails")
     * learned_router  -- RouteLLM / Hybrid-LLM style: same features, but trained
                          to predict "the large model is NEEDED" (small fails AND
                          large passes) instead of "small fails"
     * random, oracle
   and, if --signals is given (router.cli.extract_model_signals), routers built
   on the small model's own signals: pre-generation (prompt likelihood/entropy,
   hidden-state probe), partial generation (first 32 answer tokens), and a
   post-generation cascade (confidence over the whole answer).
3. Feasibility of alpha=0.2 under our (F+1)/(k+1) threshold rule: for a given
   AUC and calibration size, how much traffic can stay on the small model?
   (feedback point 3). Uses a binormal score model at our base failure rate.
4. Taxonomy of the "large-only" problems (small fails, large passes), the ones
   a router exists to catch (feedback's closing suggestion). Re-scores the
   small model's failures to get the exception type; run on the Mac this uses
   the Mac's Python, so a handful may differ from the cluster score (shown as
   "PASSES NOW").

All train/calib/test partitions are the pipeline's (seed 0, 0.3/0.3), and the
split is checked against the risk predictor report. Models are fit on train,
thresholds on calib, everything reported on test.

Usage:
  PYTHONPATH=src .venv/bin/python -m router.cli.analyze_routing \
      --records data/results/zaratan_t0_he_mbpp_baseline.jsonl \
      --split-from data/cache/zaratan_t0_he_mbpp_risk_predictor_report.json \
      [--signals data/results/signals_<job>.npz] --out-dir data/results/analysis
"""

from __future__ import annotations

import argparse
import ast
import collections
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from router.calibration.thresholds import _search_threshold
from router.classification.group_classifier import GroupClassifier
from router.data.benchmarks import load_problems
from router.evaluation.dataset import (
    build_eval_items,
    resolve_groups,
    split_eval_items_3way,
    split_fingerprint,
    validate_split_fingerprint,
)
from router.risk.risk_predictor import RiskPredictor
from router.storage.records import read_records

SEED = 0


# ---------------------------------------------------------------- curves

def quality_curve(score: np.ndarray, small_ok: np.ndarray, large_ok: np.ndarray, n_points: int = 101):
    """Pass rate when the top-q fraction (by score) goes to the large model."""
    order = np.argsort(-score, kind="stable")
    n = len(score)
    shares, passes = [], []
    for q in np.linspace(0, 1, n_points):
        k = int(round(q * n))
        esc = np.zeros(n, bool)
        esc[order[:k]] = True
        shares.append(k / n)
        passes.append(float(np.where(esc, large_ok, small_ok).mean()))
    return np.array(shares), np.array(passes)


def oracle_curve(small_ok, large_ok, n_points: int = 101):
    # escalate large-only problems first, then both-fail, then the rest
    prio = np.where(~small_ok & large_ok, 3, np.where(~small_ok, 2, np.where(~large_ok, 0, 1)))
    return quality_curve(prio.astype(float), small_ok, large_ok, n_points)


def curve_summary(shares, passes, p_large: float) -> dict:
    """Area under the pass-rate curve, pass at 50% share, and the smallest
    share that reaches always-large quality minus 1 point."""
    area = float(np.trapezoid(passes, shares)) if hasattr(np, "trapezoid") else float(np.trapz(passes, shares))
    ok = np.where(passes >= p_large - 0.01)[0]
    return {
        "area": area,
        "pass_at_50pct_large": float(np.interp(0.5, shares, passes)),
        "share_for_large_minus_1pt": float(shares[ok[0]]) if len(ok) else None,
    }


def bootstrap_auc(y, s, reps: int = 1000) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    vals = []
    n = len(y)
    for _ in range(reps):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        vals.append(roc_auc_score(y[idx], s[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def crc_point(score_cal, fail_cal, score_test, small_ok, large_ok, alpha: float) -> dict:
    """Global threshold chosen by the pipeline's (F+1)/(k+1) rule on calib,
    applied to test."""
    tau, achieved = _search_threshold(list(map(float, score_cal)), list(map(bool, fail_cal)), alpha)
    esc = score_test > tau
    kept = ~esc
    return {
        "tau": tau if math.isfinite(tau) else None,
        "calib_corrected_risk": achieved,
        "test_pct_to_large": float(esc.mean()),
        "test_pass_rate": float(np.where(esc, large_ok, small_ok).mean()),
        "test_small_retained_failure_rate": float((~small_ok[kept]).mean()) if kept.any() else None,
        "test_n_kept_small": int(kept.sum()),
    }


# ---------------------------------------------------------------- feasibility

def _binormal_d(auc: float) -> float:
    return math.sqrt(2) * float(ndtri(auc))


def population_keep(auc: float, p: float, alpha: float) -> float:
    """Largest share kept on the small model with true retained failure <= alpha
    (infinite calibration data), binormal scores: fail ~ N(d,1), pass ~ N(0,1)."""
    d = _binormal_d(auc)
    best = 0.0
    for t in np.linspace(-6, 6, 4001):
        kf, kp = p * ndtr(t - d), (1 - p) * ndtr(t)
        if kf + kp > 0 and kf / (kf + kp) <= alpha:
            best = max(best, kf + kp)
    return float(best)


def finite_keep(auc: float, n: int, p: float, alpha: float, reps: int = 400) -> dict:
    """Expected share kept on the small model (and true retained failure) when
    tau is picked with the (F+1)/(k+1) rule on n calibration points."""
    d = _binormal_d(auc)
    rng = np.random.default_rng(SEED)
    keeps, risks, infeasible = [], [], 0
    for _ in range(reps):
        fail = rng.random(n) < p
        s = rng.normal(0, 1, n) + d * fail
        tau, _ = _search_threshold(list(s), list(fail), alpha)
        if not math.isfinite(tau):
            infeasible += 1
            keeps.append(0.0)
            continue
        kf, kp = p * ndtr(tau - d), (1 - p) * ndtr(tau)
        keeps.append(kf + kp)
        risks.append(kf / (kf + kp))
    return {
        "mean_keep": float(np.mean(keeps)),
        "p_infeasible": infeasible / reps,
        "mean_true_retained_risk": float(np.mean(risks)) if risks else None,
        "p_violates_alpha": float(np.mean(np.array(risks) > alpha)) if risks else None,
    }


def feasibility(p: float, alpha: float, aucs, ns) -> dict:
    table = {}
    for auc in aucs:
        row = {"population": population_keep(auc, p, alpha)}
        for n in ns:
            row[str(n)] = finite_keep(auc, n, p, alpha)
        table[f"{auc:.2f}"] = row
    # smallest calibration set that can certify anything: F=0 kept gives 1/(k+1)
    k_min = math.ceil(1 / alpha - 1)
    return {"base_fail_rate": p, "alpha": alpha, "min_kept_with_zero_failures": k_min, "table": table}


# ---------------------------------------------------------------- taxonomy

def _error_kind(stderr: str) -> str:
    lines = [l for l in stderr.strip().splitlines() if l.strip()]
    if not lines:
        return "<no stderr>"
    m = re.match(r"^(\w+(?:\.\w+)*(?:Error|Exception|Exit|Interrupt))\b", lines[-1])
    return m.group(1) if m else lines[-1][:60]


def taxonomy(items, problems, small_recs, large_recs, examples: int = 8) -> dict:
    from router.execution.scorer import score_candidate

    def kind_of(rec) -> str:
        if not rec["extracted_code"].strip():
            return "empty answer"
        res = score_candidate(rec["extracted_code"], problems[rec["task_id"]])
        if res.passed:
            return "PASSES NOW"
        if res.reason == "timeout":
            return "timeout"
        k = _error_kind(res.sandbox.stderr)
        if k == "NameError" and problems[rec["task_id"]].entry_point in res.sandbox.stderr:
            return "NameError (wrong/missing function name)"
        return k

    cats = {"large_only": [], "both_pass": [], "both_fail": [], "small_only": []}
    for it in items:
        key = ("both_pass" if it.small_passed and it.large_passed else
               "large_only" if it.large_passed else
               "small_only" if it.small_passed else "both_fail")
        cats[key].append(it)

    def describe(group_items, score_kinds: bool):
        out = {"n": len(group_items)}
        out["benchmark"] = dict(collections.Counter(i.task_id.split("/")[0] for i in group_items))
        out["group"] = dict(collections.Counter(i.true_group for i in group_items).most_common())
        out["median_prompt_chars"] = float(np.median([len(i.text) for i in group_items])) if group_items else None
        toks = [int(small_recs[i.task_id]["completion_tokens"] or 0) for i in group_items]
        out["median_small_answer_tokens"] = float(np.median(toks)) if toks else None
        out["small_answer_truncated_1024"] = int(sum(t >= 1024 for t in toks))
        if score_kinds:
            kinds = collections.Counter()
            ex = collections.defaultdict(list)
            for i in group_items:
                k = kind_of(small_recs[i.task_id])
                kinds[k] += 1
                if len(ex[k]) < examples:
                    first_line = i.text.strip().splitlines()
                    ex[k].append(f"{i.task_id} [{i.true_group}] " + (first_line[0][:110] if first_line else ""))
            out["small_error_kind"] = dict(kinds.most_common())
            out["examples"] = dict(ex)
        return out

    return {name: describe(g, score_kinds=name in ("large_only", "both_fail")) for name, g in cats.items()}


def defines_function(code: str, name: str) -> bool:
    """Post-generation check that needs no test execution: does the answer
    define the function the prompt asks for (the name the tests call)?"""
    try:
        tree = ast.parse(code)
        return any(
            (isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == name)
            or (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))
            or (isinstance(n, (ast.Import, ast.ImportFrom)) and any((a.asname or a.name) == name for a in n.names))
            for n in ast.walk(tree)
        )
    except SyntaxError:
        return re.search(rf"^\s*def\s+{re.escape(name)}\s*\(", code, re.MULTILINE) is not None


# ---------------------------------------------------------------- signal routers

PRE_SCALARS = ["prompt_tokens", "prompt_nll_mean", "prompt_entropy_mean", "first_answer_entropy"]
PARTIAL_SCALARS = ["partial_logprob_mean", "partial_logprob_min", "partial_entropy_mean"]
POST_SCALARS = ["answer_tokens", "answer_logprob_mean", "answer_logprob_min", "answer_entropy_mean"]


def _lr(C: float = 1.0):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced"))


def _oof_and_fit(X_tr, y_tr, X_other: list, C: float = 1.0):
    """Out-of-fold scores on train (for stacking / model selection) and scores
    for the other splits from a model fit on all of train."""
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(_lr(C), X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    m = _lr(C).fit(X_tr, y_tr)
    return oof, [m.predict_proba(X)[:, 1] for X in X_other]


def signal_scores(sig, idx_tr, idx_cal, idx_te, y_tr, tfidf_oof, tfidf_cal, tfidf_te,
                  name_missing: tuple) -> tuple[dict, dict]:
    """name_missing: (train, calib, test) 0/1 arrays, the post-generation
    "answer doesn't define the requested function" check, used by the
    cascade routers only."""
    names = list(sig["scalar_names"])
    S = sig["scalars"].astype(float)
    S = np.where(np.isnan(S), np.nanmean(S, 0), S)
    col = lambda cols: S[:, [names.index(c) for c in cols]]
    scores, notes = {}, {}

    def add(name, X, C=1.0):
        oof, (cal, te) = _oof_and_fit(X[idx_tr], y_tr, [X[idx_cal], X[idx_te]], C)
        scores[name] = (oof, cal, te)
        return oof

    add("pre_scalars", col(PRE_SCALARS))

    # hidden-state probe: pick layer/pooling and C by train CV AUC only
    best, cv_table = None, {}
    layers = list(sig["layers"])
    for pool in ("hidden_mean", "hidden_last"):
        H = sig[pool].astype(np.float32)
        for j, layer in enumerate(layers):
            for C in (0.001, 0.01, 0.1):
                cv =StratifiedKFold(5, shuffle=True, random_state=SEED)
                oof = cross_val_predict(_lr(C), H[idx_tr, j], y_tr, cv=cv, method="predict_proba")[:, 1]
                auc = roc_auc_score(y_tr, oof)
                cv_table[f"{pool}/L{layer}/C={C}"] = auc
                if best is None or auc > best[0]:
                    best = (auc, pool, j, layer, C)
    _, pool, j, layer, C = best
    notes["probe_selected"] = {"pool": pool, "layer": int(layer), "C": C, "train_cv_auc": best[0]}
    notes["probe_cv_auc"] = cv_table
    probe_oof = add("probe", sig[pool][:, j].astype(np.float32), C)

    # stacked pre-generation router: TF-IDF risk + probe + prompt scalars
    def stack(extra_cols, with_name_check: bool = False):
        nm = name_missing if with_name_check else (np.zeros(len(idx_tr)), np.zeros(len(idx_cal)), np.zeros(len(idx_te)))
        X_tr = np.column_stack([tfidf_oof, probe_oof, col(extra_cols)[idx_tr], nm[0]])
        X_cal = np.column_stack([tfidf_cal, scores["probe"][1], col(extra_cols)[idx_cal], nm[1]])
        X_te = np.column_stack([tfidf_te, scores["probe"][2], col(extra_cols)[idx_te], nm[2]])
        m = _lr().fit(X_tr, y_tr)
        cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
        oof = cross_val_predict(_lr(), X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
        return oof, m.predict_proba(X_cal)[:, 1], m.predict_proba(X_te)[:, 1]

    scores["pre_combined"] = stack(PRE_SCALARS)
    scores["partial_gen"] = stack(PRE_SCALARS + PARTIAL_SCALARS)
    add("cascade_answer_conf", col(POST_SCALARS))
    scores["cascade_combined"] = stack(PRE_SCALARS + PARTIAL_SCALARS + POST_SCALARS, with_name_check=True)
    return scores, notes


# ---------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--records", required=True)
    ap.add_argument("--benchmark", default="humaneval+mbpp")
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--group-classifier", default="data/cache/group_classifier.joblib")
    ap.add_argument("--split-from", default=None, help="risk predictor report whose split must match")
    ap.add_argument("--signals", default=None, help=".npz from router.cli.extract_model_signals")
    ap.add_argument("--target-risk", type=float, default=0.2)
    ap.add_argument("--skip-taxonomy", action="store_true")
    ap.add_argument("--seed", type=int, default=SEED, help="split seed (the pipeline's split is 0)")
    ap.add_argument("--out-dir", default="data/results/analysis")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    problems = load_problems(args.benchmark, cache_dir=args.cache_dir, with_groups=True)
    records = read_records(args.records)
    items = build_eval_items(problems, records)
    tr, cal, te = split_eval_items_3way(items, 0.3, 0.3, args.seed)
    if args.split_from and args.seed == SEED:
        validate_split_fingerprint(
            json.loads(Path(args.split_from).read_text())["split"],
            split_fingerprint(tr, cal, te), ("train_task_ids", "calib_task_ids", "test_task_ids"),
        )
        print(f"split matches {args.split_from}")
    print(f"items {len(items)}: train {len(tr)}, calib {len(cal)}, test {len(te)}")

    gc = GroupClassifier.load(args.group_classifier)
    g_tr, g_cal, g_te = (resolve_groups(x, gc) for x in (tr, cal, te))
    fail = lambda xs: np.array([not i.small_passed for i in xs])
    need = lambda xs: np.array([(not i.small_passed) and i.large_passed for i in xs])
    y_tr, y_cal, y_te = fail(tr), fail(cal), fail(te)
    s_ok = np.array([i.small_passed for i in te])
    l_ok = np.array([i.large_passed for i in te])
    p_small, p_large = float(s_ok.mean()), float(l_ok.mean())

    scores: dict[str, tuple] = {}

    # tfidf risk predictor (the pipeline's model) with out-of-fold train scores for stacking
    texts = lambda xs: [i.text for i in xs]
    rp = RiskPredictor().fit(texts(tr), g_tr, list(y_tr))
    tfidf_oof = np.zeros(len(tr))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.zeros(len(tr)), y_tr):
        m = RiskPredictor().fit([tr[i].text for i in a], [g_tr[i] for i in a], list(y_tr[a]))
        tfidf_oof[b] = m.predict_proba([tr[i].text for i in b], [g_tr[i] for i in b])
    scores["tfidf_risk"] = (tfidf_oof, np.array(rp.predict_proba(texts(cal), g_cal)),
                            np.array(rp.predict_proba(texts(te), g_te)))

    # learned router: same features, label = "large model needed"
    lr_router = RiskPredictor().fit(texts(tr), g_tr, list(need(tr)))
    scores["learned_router"] = (None, np.array(lr_router.predict_proba(texts(cal), g_cal)),
                                np.array(lr_router.predict_proba(texts(te), g_te)))

    # post-generation name check + cascade-lite router (no GPU needed)
    by_id = {p.task_id: p for p in problems}
    raw = [json.loads(l) for l in open(args.records) if l.strip()]
    small_recs = {r["task_id"]: r for r in raw if r["model_name"] == "small"}
    large_recs = {r["task_id"]: r for r in raw if r["model_name"] == "large"}
    nm = lambda xs: np.array([0.0 if defines_function(small_recs[i.task_id]["extracted_code"],
                                                       by_id[i.task_id].entry_point) else 1.0 for i in xs])
    name_missing = (nm(tr), nm(cal), nm(te))
    all_nm = np.concatenate(name_missing).astype(bool)
    all_fail = np.concatenate([y_tr, y_cal, y_te])
    name_check = {"n_flagged": int(all_nm.sum()), "n_flagged_and_small_failed": int((all_nm & all_fail).sum()),
                  "n_small_failures": int(all_fail.sum())}
    print(f"name check: flags {name_check['n_flagged']} answers, "
          f"{name_check['n_flagged_and_small_failed']} of them failed")
    scores["tfidf+name_check"] = (None, np.where(name_missing[1] > 0, 2.0, scores["tfidf_risk"][1]),
                                  np.where(name_missing[2] > 0, 2.0, scores["tfidf_risk"][2]))

    notes = {"name_check": name_check}
    if args.signals:
        sig = np.load(args.signals, allow_pickle=False)
        pos = {t: k for k, t in enumerate(sig["task_ids"])}
        missing = [i.task_id for i in items if i.task_id not in pos]
        if missing:
            raise SystemExit(f"{len(missing)} items missing from signals file, e.g. {missing[:3]}")
        sig_passed = sig["passed"]
        mismatch = sum(bool(sig_passed[pos[i.task_id]]) != i.small_passed for i in items)
        print(f"signals: {args.signals} ({sig['model']}), label mismatches vs records: {mismatch}")
        idx = lambda xs: np.array([pos[i.task_id] for i in xs])
        s2, notes2 = signal_scores(sig, idx(tr), idx(cal), idx(te), y_tr,
                                  tfidf_oof, scores["tfidf_risk"][1], scores["tfidf_risk"][2],
                                  name_missing)
        scores.update(s2)
        notes.update(notes2)

    rng = np.random.default_rng(SEED)
    results = {}
    curves = {}
    for name, (oof, s_cal, s_te) in scores.items():
        lo, hi = bootstrap_auc(y_te, s_te)
        sh, ps = quality_curve(s_te, s_ok, l_ok)
        curves[name] = (sh, ps)
        results[name] = {
            "test_auc_small_fails": float(roc_auc_score(y_te, s_te)),
            "test_auc_95ci": [lo, hi],
            "test_auc_large_needed": float(roc_auc_score(need(te), s_te)),
            "train_oof_auc": float(roc_auc_score(y_tr, oof)) if oof is not None else None,
            "curve": curve_summary(sh, ps, p_large),
            "crc_alpha": crc_point(s_cal, y_cal, s_te, s_ok, l_ok, args.target_risk),
        }
    curves["random"] = quality_curve(rng.random(len(te)), s_ok, l_ok)
    curves["oracle"] = oracle_curve(s_ok, l_ok)
    for name in ("random", "oracle"):
        results[name] = {"curve": curve_summary(*curves[name], p_large)}

    feas = feasibility(float(y_cal.mean()), args.target_risk,
                       aucs=[0.6, 0.62, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95],
                       ns=[50, 111, 211, 337, 1000])
    # what the real calibration set achieves for the actual scores
    for name, r in results.items():
        if "test_auc_small_fails" in r:
            r["feasibility_model_keep_at_auc_n337"] = finite_keep(
                r["test_auc_small_fails"], len(cal), float(y_cal.mean()), args.target_risk)["mean_keep"]

    report = {
        "split_seed": args.seed,
        "n": {"train": len(tr), "calib": len(cal), "test": len(te)},
        "test_always_small_pass": p_small, "test_always_large_pass": p_large,
        "test_large_only": int(need(te).sum()),
        "target_risk": args.target_risk,
        "routers": results, "signal_notes": notes, "feasibility": feas,
    }
    if not args.skip_taxonomy:
        report["taxonomy"] = taxonomy(items, by_id, small_recs, large_recs)

    (out / "analysis_report.json").write_text(json.dumps(report, indent=2, default=float))
    _plots(out, curves, p_small, p_large, feas, results)
    _print_summary(report)
    print(f"\nwrote {out}/analysis_report.json, quality_vs_large_share.png, feasibility.png")


def _plots(out, curves, p_small, p_large, feas, results) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    style = {"oracle": dict(color="k", ls="--"), "random": dict(color="grey", ls=":")}
    for name, (sh, ps) in curves.items():
        auc = results[name].get("test_auc_small_fails")
        label = f"{name} (AUC {auc:.2f})" if auc is not None else name
        ax.plot(sh, ps, label=label, **style.get(name, {}))
    ax.axhline(p_large, color="grey", lw=0.7)
    ax.set_xlabel("share of test problems sent to the 7B")
    ax.set_ylabel("pass rate (test, 338 problems)")
    ax.set_title("Quality vs large-model share")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "quality_vs_large_share.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    tab = feas["table"]
    aucs = [float(a) for a in tab]
    ax.plot(aucs, [tab[a]["population"] for a in tab], "k--", label="infinite calibration data")
    for n in [k for k in next(iter(tab.values())) if k != "population"]:
        ax.plot(aucs, [tab[a][n]["mean_keep"] for a in tab], marker="o", label=f"n_calib = {n}")
    ax.set_xlabel("risk predictor AUC")
    ax.set_ylabel(f"share kept on the 1.5B at alpha = {feas['alpha']}")
    ax.set_title(f"What alpha={feas['alpha']} needs (base failure rate {feas['base_fail_rate']:.2f})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "feasibility.png", dpi=150)
    plt.close(fig)


def _print_summary(rep) -> None:
    print(f"\ntest: always_small {rep['test_always_small_pass']:.3f}, always_large "
          f"{rep['test_always_large_pass']:.3f}, large-only problems {rep['test_large_only']}")
    print(f"\n{'router':22s} {'AUC':>5s} {'95% CI':>13s} {'area':>6s} {'pass@50%':>8s} "
          f"{'share->L-1pt':>12s} | CRC a={rep['target_risk']}: {'%large':>6s} {'pass':>5s} {'retained':>8s}")
    for name, r in rep["routers"].items():
        c = r["curve"]
        auc = r.get("test_auc_small_fails")
        ci = r.get("test_auc_95ci")
        crc = r.get("crc_alpha")
        f = lambda v, fmt: (fmt % v) if v is not None else "-"
        print(f"{name:22s} {f(auc, '%.3f'):>5s} {(f'[{ci[0]:.2f},{ci[1]:.2f}]' if ci else '-'):>13s} "
              f"{c['area']:6.3f} {c['pass_at_50pct_large']:8.3f} {f(c['share_for_large_minus_1pt'], '%.2f'):>12s} | "
              + (f"{crc['test_pct_to_large']:6.3f} {crc['test_pass_rate']:.3f} "
                 f"{f(crc['test_small_retained_failure_rate'], '%.3f'):>8s}" if crc else ""))
    if rep.get("signal_notes", {}).get("name_check"):
        print(f"\nname check (post-generation): {rep['signal_notes']['name_check']}")
    if rep.get("signal_notes", {}).get("probe_selected"):
        print(f"\nprobe selected on train CV: {rep['signal_notes']['probe_selected']}")
    feas = rep["feasibility"]
    print(f"\nfeasibility (base fail {feas['base_fail_rate']:.2f}, alpha {feas['alpha']}): "
          "share kept on small [P(no threshold)]")
    ns = [k for k in next(iter(feas["table"].values())) if k != "population"]
    print("  AUC   inf-data " + " ".join(f"n={n:>5s}" for n in ns))
    for a, row in feas["table"].items():
        print(f"  {a}  {row['population']:.3f}   " + " ".join(
            f"{row[n]['mean_keep']:.3f}[{row[n]['p_infeasible']:.2f}]" for n in ns))
    if "taxonomy" in rep:
        print("\ntaxonomy:")
        for name, t in rep["taxonomy"].items():
            print(f"  {name}: n={t['n']} bench={t['benchmark']} prompt_chars~{t['median_prompt_chars']} "
                  f"small_tokens~{t['median_small_answer_tokens']} truncated={t['small_answer_truncated_1024']}")
            print(f"    groups={t['group']}")
            if "small_error_kind" in t:
                print(f"    small error kind={t['small_error_kind']}")


if __name__ == "__main__":
    main()
