"""Two follow-ups to cli.analyze_combined and cli.analyze_apps, added for the
final report.

1. Example check WITHOUT the reference filter ("unfiltered").
   The example check normally keeps only the examples the reference solution
   passes (evaluation.example_check.validate_examples). A deployed router has
   no reference solution, so here the small model's answer is checked against
   EVERY example parsed from the prompt. Mis-parsed examples and benchmark
   typos now stay in, and can flag correct answers (false alarms). Reported as
   a fixed rule on the whole pool / all of APPS, next to the filtered check.

2. Missed-rescue risk, calibrated with conformal risk control.
   The usual risk -- failure rate among problems kept on the small model --
   counts problems neither model solves, and is a ratio whose value need not
   move monotonically with the threshold, so CRC's guarantee does not apply
   to it. The missed-rescue loss of one problem is
       l_i(tau) = 1[problem i is kept at tau] * 1[small fails AND large passes],
   i.e. the problem was kept although escalating would have fixed it. It lies
   in [0, 1] and can only grow as tau grows (keeping more problems never
   un-keeps one), so CRC (Angelopoulos et al.) applies exactly: pick the
   largest tau with
       (sum_cal l_i(tau) + 1) / (n_cal + 1) <= alpha,
   and E[missed-rescue rate on new problems] <= alpha under exchangeability.
   The rate is per problem (missed rescues / all problems), not among kept.
   Routers: each scored router of cli.analyze_combined, on the same 20 splits,
   plus "check + probe": escalate if the example check flags OR the probe
   score exceeds tau, with tau calibrated on the same loss (flagged problems
   are escalated, so they never count as missed).
   Also reported per benchmark (HumanEval / MBPP+), because the guarantee is
   over the whole pool, not within each group ("by_benchmark").

3. Answer-confidence cascade (a standalone post-generation baseline).
   Escalate when the small model's mean token log-probability on its own
   answer is low; no execution. Scored like Table 1 of the report -- same
   splits, same (F+1)/(k+1) rule at alpha = 0.2, and measured GPU time /
   compute from cli.analyze_cost (it pays for the 1.5B on every problem and
   for both models on escalated ones) -- and, under the name "confidence",
   on the missed-rescue risk of part 2.

Usage:
    PYTHONPATH=src python -m router.cli.analyze_extensions [--skip-apps]
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from router.cli.analyze_combined import (LEARNED, _crc, add_pool_args, learned_scores, load_pool, run_split,
                                         split_indices)
from router.evaluation.example_check import extract_examples, run_examples

ALPHAS_MR = (0.02, 0.05, 0.10)
BENCHMARKS = (("humaneval", "he"), ("mbpp_plus", "mp"))
BY_BENCHMARK = ("always_small", "always_large", "example_check", "check_plus_probe")


def confidence_score(pool: dict) -> np.ndarray:
    """Higher = less confident: minus the mean token log-probability of the
    small model's answer (pool["post"][:, 0] is answer_logprob_mean)."""
    return -pool["post"][:, 0]


# ------------------------------------------------------------ 1. unfiltered
def unfiltered_checks(problems: dict, small: dict[str, dict], cache: Path, workers: int = 8) -> dict[str, dict]:
    """{key: {n_examples, n_failed, flagged, crashed}} using every parsed example."""
    done = {}
    if cache.exists():
        for line in open(cache, encoding="utf-8"):
            r = json.loads(line)
            done[r["key"]] = r
    todo = [k for k in small if k not in done]
    if todo:
        print(f"unfiltered example check: running {len(todo)} answers ({len(done)} cached)", flush=True)

        def one(k):
            p = problems[k]
            ex = extract_examples(p)
            c = run_examples(small[k].get("extracted_code") or "", p, ex)
            return {"key": k, "n_examples": c.n_examples, "n_failed": c.n_failed,
                    "crashed": c.crashed, "flagged": c.flagged}

        with ThreadPoolExecutor(workers) as pool:
            new = list(pool.map(one, todo))
        with open(cache, "a", encoding="utf-8") as f:
            for r in new:
                f.write(json.dumps(r) + "\n")
                done[r["key"]] = r
    return done


def fixed_rule_stats(flag: np.ndarray, s_ok: np.ndarray, l_ok: np.ndarray, n_ex: np.ndarray) -> dict:
    """Whole-dataset numbers for a fixed escalation rule (no splits needed)."""
    gain = ~s_ok & l_ok
    kept = ~flag
    return {
        "n": int(len(flag)),
        "with_examples": int((n_ex > 0).sum()),
        "examples_total": int(n_ex.sum()),
        "solved": float(np.where(flag, l_ok, s_ok).mean()),
        "to_large": float(flag.mean()),
        "catches_small_failures": f"{int((flag & ~s_ok).sum())}/{int((~s_ok).sum())}",
        "false_alarms": f"{int((flag & s_ok).sum())}/{int(s_ok.sum())}",
        "catches_large_only": f"{int((flag & gain).sum())}/{int(gain.sum())}",
        "kept_failure": float((~s_ok[kept]).mean()) if kept.any() else None,
        "missed_rescue": float((kept & gain).mean()),
    }


# ------------------------------------------------------------ 2. missed rescue
def crc_missed_rescue(score: np.ndarray, gain: np.ndarray, alpha: float, forced: np.ndarray | None = None) -> float:
    """Largest tau (among the scores) with (sum loss + 1) / (n + 1) <= alpha, where
    loss_i = 1[kept_i] * gain_i and kept_i = score_i <= tau and not forced_i.
    -inf if no tau qualifies (keep nothing that is not forced... i.e. escalate all)."""
    n = len(score)
    forced = np.zeros(n, bool) if forced is None else forced
    cand = np.unique(score[~forced]) if (~forced).any() else np.array([])
    best = -np.inf
    for t in cand:  # ascending; the loss only grows with t
        loss = ((score <= t) & ~forced & gain).sum()
        if (loss + 1) / (n + 1) <= alpha:
            best = t
        else:
            break
    return float(best)


def _eval(to_large: np.ndarray, S: np.ndarray, L: np.ndarray) -> dict:
    kept = ~to_large
    return {
        "pass": float(np.where(to_large, L, S).mean()),
        "to_large": float(to_large.mean()),
        "missed_rescue": float((kept & ~S & L).mean()),
        "kept_failure": float((~S[kept]).mean()) if kept.any() else None,
    }


def missed_rescue_pool(pool: dict, seeds: int) -> dict:
    s_ok, l_ok, flag = pool["s_ok"], pool["l_ok"], pool["flag"]
    gain = ~s_ok & l_ok
    runs = []
    for seed in range(seeds):
        sc: dict = {}
        run_split(pool, seed, 0.2, scores=sc)
        tr, cal, te = sc["split"]
        lr = pool.get("learned")
        if lr is not None:   # text-only routers' scores, same split and seed as run_split
            sc.update(learned_scores(tr, lr["E"], s_ok, l_ok, lr["extra_E"],
                                     lr["extra_s_ok"], lr["extra_l_ok"], seed)[0])
        sc["confidence"] = confidence_score(pool)
        S, L = s_ok[te], l_ok[te]
        dec = {"always_small": np.zeros(len(te), bool), "always_large": np.ones(len(te), bool),
               "oracle": ~S & L, "example_check": flag[te]}   # escalate masks over test problems
        for a in ALPHAS_MR:
            tag = f"@{a:.2f}"
            for name in ["probe", "stacked_post", "confidence", *[n for n in LEARNED if n in sc]]:
                tau = crc_missed_rescue(sc[name][cal], gain[cal], a)
                dec[name + tag] = sc[name][te] > tau
            tau = crc_missed_rescue(sc["probe"][cal], gain[cal], a, forced=flag[cal])
            dec["check_plus_probe" + tag] = flag[te] | (sc["probe"][te] > tau)
        out = {name: _eval(d, S, L) for name, d in dec.items()}
        # the same decisions, restricted to each benchmark's test problems
        for bname, b in BENCHMARKS:
            m = pool["bench"][te] == b
            for name, d in dec.items():
                if name.split("@")[0] in BY_BENCHMARK:
                    out[f"{bname}/{name}"] = _eval(d[m], S[m], L[m])
        runs.append(out)
        print(f"  seed {seed:2d}: check+probe@0.05 to_7B {out['check_plus_probe@0.05']['to_large']:.2f} "
              f"pass {out['check_plus_probe@0.05']['pass']:.3f}", flush=True)

    summary, by_benchmark = {}, {b: {} for b, _ in BENCHMARKS}
    for name in runs[0]:
        s = {}
        for m in ("pass", "to_large", "missed_rescue", "kept_failure"):
            v = [r[name][m] for r in runs if r[name][m] is not None]
            s[m] = float(np.mean(v)) if v else None
        if "@" in name:
            a = float(name.split("@")[1])
            s["splits_over_alpha"] = int(sum(r[name]["missed_rescue"] > a for r in runs))
        if "/" in name:
            b, router = name.split("/", 1)
            by_benchmark[b][router] = s
        else:
            summary[name] = s
    return {"seeds": seeds, "alphas": ALPHAS_MR, "large_only_rate": float(gain.mean()),
            "summary": summary, "by_benchmark": by_benchmark}


# ------------------------------------------------------------ 3. confidence cascade
def confidence_cascade(pool: dict, seeds: int, alpha: float = 0.2) -> dict:
    """The answer-confidence cascade scored like Table 1: (F+1)/(k+1) rule at
    `alpha` on the calibration split, measured GPU time and compute relative
    to always-7B (cli.analyze_cost), mean over the same splits. The example
    check is scored alongside as a check on the cost accounting."""
    from router.cli.analyze_cost import COST_MODELS, call_costs, charge, wait_times
    from sklearn.metrics import roc_auc_score

    calls = call_costs(pool)
    y, s_ok, l_ok, bench, flag = pool["y"], pool["s_ok"], pool["l_ok"], pool["bench"], pool["flag"]
    score = confidence_score(pool)

    def ev(to_large, te):
        S, L = s_ok[te], l_ok[te]
        c_s, c_l = ({cm: calls[m][cm][te] for cm in COST_MODELS} for m in ("small", "large"))
        ran = np.ones(len(te), bool)   # post-generation: the 1.5B always answers first
        kept = ~to_large
        r = {"pass": float(np.where(to_large, L, S).mean()), "to_large": float(to_large.mean()),
             "kept_failure": float((~S[kept]).mean()) if kept.any() else None,
             "wait_p95_s": float(np.percentile(
                 wait_times(to_large, ran, np.zeros(len(te), bool), c_s["gpu_time"], c_l["gpu_time"], 0.0), 95))}
        for cm in COST_MODELS:
            r[f"{cm}_vs_large"] = charge(to_large, ran, c_s[cm], c_l[cm]) / float(c_l[cm].sum())
        return r

    runs = []
    for seed in range(seeds):
        tr, cal, te = split_indices(seed, bench, y)
        tau = _crc(score[cal], y[cal], alpha)
        runs.append({"confidence": {**ev(score[te] > tau, te), "auc": float(roc_auc_score(y[te], score[te]))},
                     "example_check": ev(flag[te], te)})
    out = {}
    for name in runs[0]:
        out[name] = {}
        for m in runs[0][name]:
            v = [r[name][m] for r in runs if r[name][m] is not None]
            out[name][m] = float(np.mean(v)) if v else None
        out[name]["splits_kept_failure_over_alpha"] = int(sum(
            (r[name]["kept_failure"] or 0) > alpha for r in runs))
    return {"alpha": alpha, "seeds": seeds, "summary": out}


# ------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_pool_args(ap)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-apps", action="store_true")
    ap.add_argument("--apps-records", default="data/results/zaratan/zaratan_apps_baseline.jsonl")
    ap.add_argument("--out-dir", default="data/results/analysis_extensions")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {}

    # ---- pool
    pool = load_pool(args, Path("data/results/analysis_combined/example_checks.jsonl"))
    from router.data.benchmarks import load_problems
    problems = {p.task_id: p for p in load_problems("humaneval", cache_dir=args.cache_dir)}
    problems.update({"MbppPlus/" + p.task_id.split("/")[1]: p
                     for p in load_problems("mbpp_plus", cache_dir=args.cache_dir)})
    keys = pool["keys"]
    unf = unfiltered_checks(problems, pool["small"], out / "example_checks_unfiltered_pool.jsonl", args.workers)
    flag_u = np.array([bool(unf[k]["flagged"]) for k in keys])
    n_ex_u = np.array([unf[k]["n_examples"] for k in keys])
    bench = pool["bench"]
    report["unfiltered_pool"] = {}
    for name, m in (("all", np.ones(len(keys), bool)), ("humaneval", bench == "he"), ("mbpp_plus", bench == "mp")):
        report["unfiltered_pool"][name] = {
            "filtered": fixed_rule_stats(pool["flag"][m], pool["s_ok"][m], pool["l_ok"][m], pool["n_ex"][m]),
            "unfiltered": fixed_rule_stats(flag_u[m], pool["s_ok"][m], pool["l_ok"][m], n_ex_u[m]),
        }
    print(json.dumps(report["unfiltered_pool"], indent=1))

    print("missed-rescue calibration on the pool ...", flush=True)
    report["missed_rescue_pool"] = missed_rescue_pool(pool, args.seeds)
    print("answer-confidence cascade ...", flush=True)
    report["confidence_cascade"] = confidence_cascade(pool, args.seeds)

    # ---- APPS (fixed rules only: the probe's APPS signals are not stored locally)
    if not args.skip_apps:
        from router.cli.analyze_apps import load_data
        from router.data.apps import load_apps
        a_args = SimpleNamespace(records=args.apps_records, labels="no-samples", signals=None, learned=False,
                                 cache_dir=args.cache_dir, workers=args.workers, limit=None,
                                 encoder="BAAI/bge-small-en-v1.5")
        data, _ = load_data(a_args, Path("data/results/analysis_apps_no_samples"))
        a_problems = {p.task_id: p for p in load_apps(args.cache_dir)}
        recs_small = {}
        for line in open(args.apps_records, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r["model_name"] == "small" and not r.get("call_error"):
                    recs_small.setdefault(r["task_id"], r)
        akeys = data["keys"]
        unf_a = unfiltered_checks(a_problems, {k: recs_small[k] for k in akeys},
                                  out / "example_checks_unfiltered_apps.jsonl", args.workers)
        flag_ua = np.array([bool(unf_a[k]["flagged"]) for k in akeys])
        n_ex_ua = np.array([unf_a[k]["n_examples"] for k in akeys])
        report["apps"] = {}
        for lv in ("all", "introductory", "interview"):
            m = np.ones(len(akeys), bool) if lv == "all" else data["level"] == lv
            report["apps"][lv] = {
                "filtered": fixed_rule_stats(data["flag"][m], data["s_ok"][m], data["l_ok"][m], data["n_ex"][m]),
                "unfiltered": fixed_rule_stats(flag_ua[m], data["s_ok"][m], data["l_ok"][m], n_ex_ua[m]),
                "large_only_rate": float((~data["s_ok"][m] & data["l_ok"][m]).mean()),
            }

    (out / "extensions_report.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps({k: v for k, v in report.items() if k != "missed_rescue_pool"}, indent=1))
    print(json.dumps(report["missed_rescue_pool"]["summary"], indent=1))
    print(f"\nwrote {out}/extensions_report.json")


if __name__ == "__main__":
    main()
