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


def one_split(seed, keys, bench, y, s_ok, l_ok, H, flag, frac_failed, has_ex, post, extra_H, extra_y,
              layers, alpha, decisions: dict | None = None) -> dict:
    """If `decisions` is given, it is filled with {router: {"test", "to_large",
    "small_ran", "score"}} (test indices, the two masks over them, and the
    router's score on them, or None for fixed rules), so other analyses
    (cli.analyze_cost) can score exactly the same routing decisions."""
    strat = np.array([f"{b}:{int(v)}" for b, v in zip(bench, y)])
    idx = np.arange(len(keys))
    tr, rest = train_test_split(idx, train_size=0.4, random_state=seed, stratify=strat)
    cal, te = train_test_split(rest, train_size=0.5, random_state=seed, stratify=strat[rest])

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
    return res


ROUTERS = ["always_small", "always_large", "oracle", "probe", "probe_transfer",
           "example_cascade", "probe_then_check", "stacked_post"]
METRICS = ["pass", "to_large", "small_runs", "both_ran", "retained_failure", "auc"]


def add_pool_args(ap: argparse.ArgumentParser) -> None:
    """The inputs that define the pool; shared with cli.analyze_cost."""
    ap.add_argument("--he-records", default="data/results/zaratan_t0_he_mbpp_baseline.jsonl",
                    help="HumanEval + original MBPP records (Zaratan, t=0)")
    ap.add_argument("--he-signals", default="data/results/signals_8659356.npz",
                    help="signals for those records (HumanEval + original MBPP)")
    ap.add_argument("--mbpp-plus-records", default="data/results/zaratan/zaratan_mbpp_plus_baseline.jsonl")
    ap.add_argument("--mbpp-plus-signals", default="data/results/signals_8661426.npz")
    ap.add_argument("--cache-dir", default="data/cache")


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
    return {
        "keys": keys,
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
    }


def run_split(pool: dict, seed: int, alpha: float, decisions: dict | None = None) -> dict:
    p = pool
    return one_split(seed, p["keys"], p["bench"], p["y"], p["s_ok"], p["l_ok"], p["H"], p["flag"],
                     p["frac_failed"], p["has_ex"], p["post"], p["extra_H"], p["extra_y"],
                     p["layers"], alpha, decisions)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_pool_args(ap)
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--seeds", type=int, default=20)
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

    runs = []
    for seed in range(args.seeds):
        runs.append(run_split(pool, seed, args.alpha))
        r = runs[-1]
        print(f"  seed {seed:2d}: probe auc {r['probe']['auc']:.3f} to_large {r['probe']['to_large']:.2f} | "
              f"probe_then_check pass {r['probe_then_check']['pass']:.3f} to_large "
              f"{r['probe_then_check']['to_large']:.2f} | large {r['always_large']['pass']:.3f}", flush=True)

    summary = {}
    for name in ROUTERS:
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

    report = {"facts": facts, "summary": summary, "per_split": runs}
    (out / "combined_report.json").write_text(json.dumps(report, indent=2, default=float))

    print("\n== pool ==")
    for name in ("HumanEval", "MBPP+", "all"):
        print(f"  {name}: {facts[name]}")
    print(f"\n== {args.seeds} splits, alpha={args.alpha}, test n={runs[0]['n_test']} (mean [min, max]) ==")
    print(f"  {'router':18s} {'pass':>20s} {'vs large':>9s} {'to 7B':>18s} {'1.5B ran':>9s} {'both ran':>9s} "
          f"{'retained fail':>20s} {'>alpha':>7s} {'AUC':>6s}")
    fmt = lambda d: f"{d['mean']:.3f} [{d['min']:.2f},{d['max']:.2f}]"
    for name in ROUTERS:
        s = summary[name]
        vs = f"{s['pass_minus_always_large']['mean']:+.3f}" if "pass_minus_always_large" in s else ""
        over = s.get("share_of_splits_over_alpha")
        print(f"  {name:18s} {fmt(s['pass']):>20s} {vs:>9s} {fmt(s['to_large']):>18s} "
              f"{s['small_runs']['mean']:9.2f} {s['both_ran']['mean']:9.2f} "
              f"{fmt(s['retained_failure']) if 'retained_failure' in s else '':>20s} "
              f"{'' if over is None else f'{over:.0%}':>7s} "
              f"{s['auc']['mean'] if 'auc' in s else float('nan'):6.3f}")
    print(f"\nwrote {out}/combined_report.json")


if __name__ == "__main__":
    main()
