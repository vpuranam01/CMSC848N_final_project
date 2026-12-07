"""Routing analysis on APPS (stdin/stdout problems, introductory + interview).

The same routers and calibration rule as cli.analyze_combined, on APPS, with
results per difficulty level. Difficulty is APPS's own label, so it is the
natural group for group-conditional thresholds: every scored router is
calibrated once with a single global threshold and once with one threshold
per level (falling back to the global one when a level has fewer than
--min-calib calibration problems).

Labels (--labels):
  full        the record's own pass/fail on all kept hidden tests.
  no-samples  pass/fail on the hidden tests MINUS those whose input equals
              one of the statement's sample inputs. About 9% of APPS hidden
              tests are the samples the example check runs, so with `full`
              labels the check partly sees what it is scored on. An answer
              that passed every test still passes the subset; only failed
              answers are run again (cached in <out-dir>/rescore_no_samples.jsonl).
              Problems with no test left are dropped.

Routers (test split; threshold at alpha on the calibration split with the
(F+1)/(k+1) rule, CRC-inspired, not a proven guarantee):
  always_small / always_large / oracle
  example_check     escalate when the 1.5B's program fails a sample I/O pair
                    (pairs kept only if the reference solution passes them)
  probe             logistic regression on the 1.5B's hidden state (needs --signals)
  probe_then_check  probe threshold on problems the check does not flag, then the check
  hybrid_det / hybrid_fail / routellm_sw   prompt-text routers (needs --learned;
                    embeds the prompts with a small text encoder)
Scored routers also get a *_by_level version with per-level thresholds.

Usage (after the Zaratan APPS run, and its signals job for the probe):
    PYTHONPATH=src python -m router.cli.analyze_apps \\
        --records data/results/zaratan/zaratan_apps_baseline.jsonl \\
        [--signals data/results/signals_<job>.npz] [--labels no-samples] [--learned]
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from router.cli.analyze_combined import (
    _crc, _fit_probe, _lr, _outcome, _records, _signals, example_checks, learned_scores, split_indices,
)
from router.data.apps import LEVELS, load_apps, parse_samples
from router.data.types import Problem
from router.execution.stdio import run_io_tests

SCORED = ["probe", "probe_then_check", "hybrid_det", "hybrid_fail", "routellm_sw"]
METRICS = ["pass", "to_large", "small_runs", "both_ran", "retained_failure", "n_kept", "auc"]


# ---------------------------------------------------------------- labels

def _norm(text: str) -> str:
    return " ".join(text.split())


def hidden_tests_without_samples(problem: Problem) -> tuple[list[str], list[str]]:
    """The problem's hidden tests minus any whose input equals (up to
    whitespace) the input of a sample pair parsed from the statement."""
    tests = json.loads(problem.test)
    samples = {_norm(i) for i, _ in parse_samples(problem.prompt)}
    keep = [(i, o) for i, o in zip(tests["inputs"], tests["outputs"]) if _norm(i) not in samples]
    return [i for i, _ in keep], [o for _, o in keep]


def rescore_no_samples(problems: dict[str, Problem], recs: dict[str, dict[str, dict]], keys: list[str],
                       cache: Path, workers: int = 8) -> dict[tuple[str, str], bool | None]:
    """{(model, key): passed on the non-sample tests, or None if none are left}."""
    done: dict[tuple[str, str], bool | None] = {}
    if cache.exists():
        for line in open(cache, encoding="utf-8"):
            r = json.loads(line)
            done[(r["model"], r["key"])] = r["passed"]

    todo = []
    for m in ("small", "large"):
        for k in keys:
            if (m, k) in done:
                continue
            ins, _ = hidden_tests_without_samples(problems[k])
            if not ins:
                done[(m, k)] = None
            elif recs[m][k]["passed"]:
                done[(m, k)] = True          # passed all tests -> passes the subset
            else:
                todo.append((m, k))
    if todo:
        print(f"no-samples labels: re-running {len(todo)} failed answers ({len(done)} known)", flush=True)

        def one(mk):
            m, k = mk
            ins, outs = hidden_tests_without_samples(problems[k])
            res = run_io_tests(recs[m][k]["extracted_code"] or "", ins, outs)
            return {"model": m, "key": k, "passed": res.passed}

        cache.parent.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(workers) as pool, open(cache, "a", encoding="utf-8") as f:
            for i, r in enumerate(pool.map(one, todo), 1):
                f.write(json.dumps(r) + "\n")
                f.flush()
                done[(r["model"], r["key"])] = r["passed"]
                if i % 200 == 0:
                    print(f"  {i}/{len(todo)} re-run", flush=True)
    return done


# ---------------------------------------------------------------- routing

def _threshold_by_level(score_cal, y_cal, level_cal, alpha, min_calib, global_tau) -> tuple[dict, dict]:
    """{level: tau} with fallback to the global tau for small levels; plus
    {level: "own" | "fallback"}."""
    taus, how = {}, {}
    for lv in LEVELS:
        m = level_cal == lv
        if m.sum() >= min_calib:
            taus[lv], how[lv] = _crc(score_cal[m], y_cal[m], alpha), "own"
        else:
            taus[lv], how[lv] = global_tau, "fallback"
    return taus, how


def _tau_for(level_te, taus: dict) -> np.ndarray:
    return np.array([taus[lv] for lv in level_te])


def one_split(seed: int, data: dict, alpha: float, min_calib: int) -> dict:
    """Every router's decisions on this split's test problems, scored overall
    and per level."""
    level, y, s_ok, l_ok, flag = data["level"], data["y"], data["s_ok"], data["l_ok"], data["flag"]
    tr, cal, te = split_indices(seed, level, y)
    S, L, lv_te = s_ok[te], l_ok[te], level[te]
    ones = np.ones(len(te), bool)

    decisions: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]] = {
        "always_small": (~ones, ones, None),
        "always_large": (ones, ~ones, None),
        "oracle": (~S & L, ones, None),
        "example_check": (flag[te], ones, flag[te] + 1e-3 * data["frac_failed"][te]),
    }
    info: dict = {"tau_finite": {}, "level_thresholds": {}}

    scores: dict[str, np.ndarray] = {}
    if data.get("H") is not None:
        H = data["H"]
        j, C, cv_auc = _fit_probe(H[tr], y[tr], data["layers"], seed)
        model = _lr(C).fit(H[tr][:, j], y[tr])
        scores["probe"] = model.predict_proba(H[:, j])[:, 1]
        info["probe"] = {"layer": data["layers"][j], "C": C, "train_cv_auc": cv_auc}
    if data.get("learned") is not None:
        E = data["learned"]
        empty = np.zeros((0, E.shape[1]), E.dtype)
        learned, linfo = learned_scores(tr, E, s_ok, l_ok, empty, np.zeros(0, bool), np.zeros(0, bool), seed)
        scores.update(learned)
        info["learned"] = linfo

    for name, sc in scores.items():
        tau = _crc(sc[cal], y[cal], alpha)
        decisions[name] = (sc[te] > tau, sc[te] <= tau, sc[te])
        info["tau_finite"][name] = bool(np.isfinite(tau))
        taus, how = _threshold_by_level(sc[cal], y[cal], level[cal], alpha, min_calib, tau)
        t_te = _tau_for(lv_te, taus)
        decisions[f"{name}_by_level"] = (sc[te] > t_te, sc[te] <= t_te, sc[te])
        info["level_thresholds"][name] = {lv: {"how": how[lv], "finite": bool(np.isfinite(taus[lv]))}
                                          for lv in LEVELS}

    if "probe" in scores:
        p = scores["probe"]
        ok_cal = cal[~flag[cal]]
        tau = _crc(p[ok_cal], y[ok_cal], alpha)
        pre = p[te] > tau
        decisions["probe_then_check"] = (pre | flag[te], ~pre, p[te])
        info["tau_finite"]["probe_then_check"] = bool(np.isfinite(tau))
        taus, how = _threshold_by_level(p[ok_cal], y[ok_cal], level[ok_cal], alpha, min_calib, tau)
        pre_lv = p[te] > _tau_for(lv_te, taus)
        decisions["probe_then_check_by_level"] = (pre_lv | flag[te], ~pre_lv, p[te])

    res: dict = {"n_test": int(len(te)), "info": info, "routers": {}}
    groups = {"all": np.ones(len(te), bool), **{lv: lv_te == lv for lv in LEVELS}}
    groups = {g: m for g, m in groups.items() if m.any()}
    for name, (to_large, small_ran, score) in decisions.items():
        res["routers"][name] = {}
        for g, m in groups.items():
            out = _outcome(to_large[m], small_ran[m], S[m], L[m])
            yy = ~S[m]
            out["auc"] = (float(roc_auc_score(yy, score[m]))
                          if score is not None and 0 < yy.sum() < len(yy) else None)
            res["routers"][name][g] = out
    return res


# ---------------------------------------------------------------- reporting

def summarize(runs: list[dict], alpha: float) -> dict:
    out: dict = {}
    for name in runs[0]["routers"]:
        out[name] = {}
        for g in runs[0]["routers"][name]:
            d = {}
            runs_g = [r for r in runs if g in r["routers"][name]]
            for m in METRICS:
                v = [r["routers"][name][g].get(m) for r in runs_g]
                v = [x for x in v if x is not None]
                if v:
                    d[m] = {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v)),
                            "n_splits": len(v)}
            rf = [r["routers"][name][g]["retained_failure"] for r in runs_g
                  if r["routers"][name][g]["retained_failure"] is not None]
            d["splits_over_alpha"] = {"share": float(np.mean(np.array(rf) > alpha)) if rf else None,
                                      "n_splits_with_kept": len(rf)}
            out[name][g] = d
    return out


def facts(data: dict) -> dict:
    out = {}
    for g in ("all", *LEVELS):
        m = np.ones(len(data["y"]), bool) if g == "all" else data["level"] == g
        if not m.any():
            continue
        S, L, f = data["s_ok"][m], data["l_ok"][m], data["flag"][m]
        out[g] = {
            "n": int(m.sum()),
            "small_pass": float(S.mean()) if m.any() else None,
            "large_pass": float(L.mean()) if m.any() else None,
            "large_only": int((~S & L).sum()), "small_only": int((S & ~L).sum()),
            "both_pass": int((S & L).sum()), "both_fail": int((~S & ~L).sum()),
            "has_examples": int((data["n_ex"][m] > 0).sum()),
            "check_catches_small_failures": f"{int((f & ~S).sum())}/{int((~S).sum())}",
            "check_false_alarms": f"{int((f & S).sum())}/{int(S.sum())}",
            "check_catches_large_only": f"{int((f & ~S & L).sum())}/{int((~S & L).sum())}",
        }
    return out


def _print(report: dict) -> None:
    print(f"\n== APPS pool (labels: {report['labels']}) ==")
    for g, f in report["facts"].items():
        print(f"  {g:13s} n={f['n']:5d}  1.5B {f['small_pass']:.3f}  7B {f['large_pass']:.3f}  "
              f"large-only {f['large_only']:4d}  check catches {f['check_catches_small_failures']:>10s}  "
              f"false alarms {f['check_false_alarms']:>8s}")
    alpha = report["alpha"]
    for g in report["facts"]:
        print(f"\n== {g}: mean over {report['seeds']} splits, alpha = {alpha} ==")
        print(f"  {'router':26s} {'pass':>7s} {'to 7B':>7s} {'both ran':>9s} {'kept wrong':>11s} "
              f"{'>alpha':>12s} {'AUC':>6s}")
        for name, by_g in report["summary"].items():
            if g not in by_g:
                continue
            s = by_g[g]
            rf = s.get("retained_failure", {}).get("mean")
            ov = s["splits_over_alpha"]
            ov_s = "" if ov["share"] is None else f"{ov['share']:.0%} of {ov['n_splits_with_kept']}"
            auc = s.get("auc", {}).get("mean")
            print(f"  {name:26s} {s['pass']['mean']:7.3f} {s['to_large']['mean']:7.1%} "
                  f"{s['both_ran']['mean']:9.1%} {'' if rf is None else f'{rf:.3f}':>11s} {ov_s:>12s} "
                  f"{'' if auc is None else f'{auc:.3f}':>6s}")


# ---------------------------------------------------------------- main

def load_data(args, out: Path) -> tuple[dict, dict]:
    problems = {p.task_id: p for p in load_apps(args.cache_dir)}
    recs = _records(args.records, lambda t: t, lambda t: t.startswith("APPS/"))
    keys = sorted(k for k in problems if k in recs["small"] and k in recs["large"])
    if args.limit and args.limit < len(keys):
        # evenly spaced, so a dry run covers both levels (APPS ids are grouped by level)
        keys = [keys[i] for i in np.linspace(0, len(keys) - 1, args.limit).round().astype(int)]
    meta = {"n_records_small": len(recs["small"]), "n_records_large": len(recs["large"]),
            "n_both": len(keys), "n_problems": len(problems)}

    s_ok = np.array([bool(recs["small"][k]["passed"]) for k in keys])
    l_ok = np.array([bool(recs["large"][k]["passed"]) for k in keys])
    if args.labels == "no-samples":
        ns = rescore_no_samples(problems, recs, keys, out / "rescore_no_samples.jsonl", args.workers)
        keep = np.array([ns[("small", k)] is not None for k in keys])
        meta["dropped_no_tests_left"] = int((~keep).sum())
        meta["flipped_to_pass"] = {m: int(sum(ns[(m, k)] is True and not recs[m][k]["passed"]
                                              for k in keys if ns[(m, k)] is not None))
                                   for m in ("small", "large")}
        keys = [k for k, kp in zip(keys, keep) if kp]
        s_ok = np.array([bool(ns[("small", k)]) for k in keys])
        l_ok = np.array([bool(ns[("large", k)]) for k in keys])

    checks = example_checks(problems, {k: recs["small"][k] for k in keys}, out / "example_checks.jsonl",
                            args.workers)
    n_ex = np.array([checks[k]["n_examples"] for k in keys])
    data = {
        "keys": keys,
        "level": np.array([problems[k].tags[0] for k in keys]),
        "s_ok": s_ok, "l_ok": l_ok, "y": ~s_ok,
        "flag": np.array([bool(checks[k]["flagged"]) for k in keys]),
        "n_ex": n_ex,
        "frac_failed": np.array([checks[k]["n_failed"] / max(1, checks[k]["n_examples"]) for k in keys]),
        "H": None, "layers": None, "learned": None,
    }

    if args.signals:
        sig = _signals(args.signals, lambda t: t, lambda t: t.startswith("APPS/"))
        missing = [k for k in keys if k not in sig["by_key"]]
        if missing:
            raise SystemExit(f"{len(missing)} problems have no signals, e.g. {missing[:3]}")
        if args.labels == "full":
            mism = sum(sig["by_key"][k]["passed"] != bool(recs["small"][k]["passed"]) for k in keys)
            assert mism == 0, f"{mism} label mismatches between signals and records"
        data["H"] = np.stack([sig["by_key"][k]["hidden"] for k in keys])
        data["layers"] = sig["layers"]

    if args.learned:
        from router.risk.prompt_embeddings import embed_prompts
        data["learned"] = embed_prompts([recs["small"][k]["prompt_text"] for k in keys], args.cache_dir,
                                        args.encoder)
    return data, meta


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--records", default="data/results/zaratan/zaratan_apps_baseline.jsonl")
    ap.add_argument("--signals", default=None, help="signals .npz for the 1.5B's APPS answers (enables the probe)")
    ap.add_argument("--labels", choices=("full", "no-samples"), default="no-samples")
    ap.add_argument("--learned", action="store_true", help="add the prompt-text routers (runs a text encoder)")
    ap.add_argument("--encoder", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--cache-dir", default="data/cache")
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--min-calib", type=int, default=20, help="per-level thresholds need this many calib problems")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="first N problems only (a dry run)")
    ap.add_argument("--out-dir", default=None, help="default data/results/analysis_apps_<labels>")
    args = ap.parse_args(argv)
    out = Path(args.out_dir or f"data/results/analysis_apps_{args.labels.replace('-', '_')}")
    out.mkdir(parents=True, exist_ok=True)

    data, meta = load_data(args, out)
    print(f"{len(data['keys'])} problems ({meta})", flush=True)
    runs = []
    for seed in range(args.seeds):
        runs.append(one_split(seed, data, args.alpha, args.min_calib))
        r = runs[-1]["routers"]
        print(f"  seed {seed:2d}: check pass {r['example_check']['all']['pass']:.3f} "
              f"to_7B {r['example_check']['all']['to_large']:.2f} | 7B {r['always_large']['all']['pass']:.3f}",
              flush=True)

    report = {"labels": args.labels, "alpha": args.alpha, "seeds": args.seeds, "min_calib": args.min_calib,
              "records": args.records, "signals": args.signals, "meta": meta, "facts": facts(data),
              "summary": summarize(runs, args.alpha), "per_split": runs}
    (out / "apps_report.json").write_text(json.dumps(report, indent=2, default=float))
    _print(report)
    print(f"\nwrote {out}/apps_report.json")


if __name__ == "__main__":
    main()
