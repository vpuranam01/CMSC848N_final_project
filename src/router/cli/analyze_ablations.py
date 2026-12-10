"""Ablation table: does each piece of the router earn its place?

The router grew one piece at a time (midterm: TF-IDF risk predictor,
per-group thresholds, load-aware escalation; since then: hidden-state
probe, example check, confidence features). Each row here compares the
system WITHOUT one component (B) with the same system WITH it (A): same
pool, same 20 splits, same alpha, same thresholding rule and the same cost
accounting as cli.analyze_combined and cli.analyze_cost (whose routers and
numbers are reused, not recomputed differently).

  1  pre-generation signal   B: TF-IDF text predictor (midterm)  A: hidden-state probe
     (also at a fixed share sent to the 7B, --budget, which takes the
      threshold rule out of the comparison)
  2  example check           B: probe alone                      A: probe, then example check
  3  probe before the check  B: example check alone              A: probe, then example check
  4  confidence features     B: example check alone              A: check + confidence (stacked_post)
  5  per-group thresholds    B: one global threshold             A: one per task group, for the
                                                                    probe and for stacked_post
  6  +1 correction           B: plain F/k on calib               A: (F+1)/(k+1), for the probe
                                                                    and for stacked_post
  7  load-aware escalation   read from the live 2-GPU run (cli.run_live_routing): a different
                             pool (HumanEval + original MBPP), one split, no interval

TF-IDF row: risk.RiskPredictor (TF-IDF over the problem statement + one-hot
task group, logistic regression), refit per split on the same training
problems as the probe (pool train + the original-MBPP problems not in
MBPP+), threshold by the same (F+1)/(k+1) rule on calib. The report also
has it trained on pool train only (`tfidf_pool_train`), so the extra
training data is not what decides the row.

Task groups (TF-IDF feature, per-group thresholds): HumanEval's reference
labels, and for MBPP+ the original MBPP label of the same task number
(data/labels/mbpp_groups.json). A problem without a label is "other".
Per-group thresholds use calibration.calibrate_group_thresholds: a group
with fewer than --min-calib-size calib problems, or none, uses the global
threshold.

Costs: analyze_cost.call_costs / charge (measured GPU time, both models
charged when a post-generation router escalates; the probe's prompt pass
charged where the 1.5B did not go on to answer). The TF-IDF predictor's own
cost is ~0 and not charged.

Intervals: evaluation.paired (per-problem outcomes averaged over the splits
where the problem was tested, then a bootstrap over problems). The GPU-time
interval is for the difference in GPU-seconds per problem, as a share of
always-7B's GPU-seconds per problem.

Usage:
    PYTHONPATH=src python -m router.cli.analyze_ablations
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from router.calibration.thresholds import calibrate_group_thresholds
from router.cli.analyze_combined import _crc, _outcome, add_pool_args, load_pool, run_split
from router.cli.analyze_cost import COST_MODELS, USES_PROBE, _spread, call_costs, charge
from router.data.benchmarks import load_problems
from router.data.groups import OTHER
from router.data.humaneval import load_humaneval_group_labels
from router.data.mbpp import load_mbpp_group_labels
from router.evaluation.paired import OutcomeAccumulator, at_budget, paired_bootstrap
from router.risk.risk_predictor import RiskPredictor

# Routers from cli.analyze_combined that the rows use as they are.
EXISTING = ["always_large", "probe", "example_cascade", "probe_then_check", "stacked_post"]
# New variant -> the analyze_combined router it changes (decides what it pays: analyze_cost.USES_PROBE).
BASE = {"probe_group": "probe", "probe_uncorrected": "probe", "probe_at_budget": "probe",
        "stacked_post_group": "stacked_post", "stacked_post_uncorrected": "stacked_post"}

# (row, component tested, B = without, A = with)
ROWS = [
    ("1", "Pre-generation signal: TF-IDF text predictor → hidden-state probe", "tfidf", "probe"),
    ("1b", "Same, at a fixed {budget:.0%} sent to the 7B (no threshold)", "tfidf_at_budget", "probe_at_budget"),
    ("2", "Example check after the probe: probe alone → probe, then check", "probe", "probe_then_check"),
    ("3", "Probe in front of the check: check alone → probe, then check", "example_cascade", "probe_then_check"),
    ("4", "Confidence features: check alone → check + confidence", "example_cascade", "stacked_post"),
    ("5a", "Per-group thresholds (probe): global → per group", "probe", "probe_group"),
    ("5b", "Per-group thresholds (check + confidence): global → per group", "stacked_post", "stacked_post_group"),
    ("6a", "+1 correction (probe): F/k → (F+1)/(k+1)", "probe_uncorrected", "probe"),
    ("6b", "+1 correction (check + confidence): F/k → (F+1)/(k+1)", "stacked_post_uncorrected", "stacked_post"),
]


def kept_risk_threshold(risks, failed, target: float, correction: int = 0) -> float:
    """Largest tau whose kept calib set (risk <= tau, tie groups kept or
    dropped whole) has (F + correction) / (k + correction) <= target; -inf
    if none. correction=1 is calibration.thresholds._search_threshold's rule;
    0 is the plain empirical failure rate."""
    r = np.asarray(risks, float)
    if not len(r):
        return -math.inf
    order = np.argsort(r, kind="stable")
    r, f = r[order], np.asarray(failed, bool)[order]
    ends = np.r_[np.flatnonzero(np.diff(r)), len(r) - 1]   # last index of each tie group
    ok = (np.cumsum(f)[ends] + correction) / (ends + 1 + correction) <= target
    return float(r[ends][ok].max()) if ok.any() else -math.inf


def group_thresholds(score_cal, fail_cal, groups_cal, target: float,
                     min_calib_size: int) -> tuple[dict[str, float], float, list[str]]:
    """({group: tau}, global tau, groups with their own threshold) from
    calibrate_group_thresholds on the calib problems."""
    risks: dict[str, list[float]] = {}
    failed: dict[str, list[bool]] = {}
    for g, s, f in zip(groups_cal, score_cal, fail_cal, strict=True):
        risks.setdefault(str(g), []).append(float(s))
        failed.setdefault(str(g), []).append(bool(f))
    res = calibrate_group_thresholds(risks, failed, float(target), min_calib_size=min_calib_size)
    own = sorted(g for g, r in res.items() if not r.fallback_to_global)
    return {g: r.threshold for g, r in res.items()}, _crc(score_cal, fail_cal, target), own


def escalate_by_group(score, groups, taus: dict[str, float], default: float) -> np.ndarray:
    """Escalate iff score > the problem's group threshold (`default` for a
    group calib never saw)."""
    return np.array([s > taus.get(str(g), default) for s, g in zip(score, groups, strict=True)], bool)


def retained_by_group(to_large, s_ok, groups, names) -> dict[str, float | None]:
    """1.5B failure rate among each group's kept problems (None if it keeps none)."""
    out = {}
    for g in names:
        kept = (groups == g) & ~to_large
        out[g] = float((~s_ok[kept]).mean()) if kept.any() else None
    return out


def cost_per_problem(to_large, small_ran, c_small, c_large, probed, c_probe) -> np.ndarray:
    """analyze_cost.charge problem by problem (the same calls; sums to charge)."""
    return c_small * small_ran + c_large * to_large + c_probe * (probed & ~small_ran)


def pool_groups(keys: list[str]) -> np.ndarray:
    """Reference group per key ("HumanEval/<n>", "MbppPlus/<n>" or "Mbpp/<n>");
    MBPP+ tasks take the original MBPP label of the same task number."""
    he, mb = load_humaneval_group_labels(), load_mbpp_group_labels()
    return np.array([he.get(k, OTHER) if k.startswith("HumanEval/") else mb.get("Mbpp/" + k.split("/")[1], OTHER)
                     for k in keys])


def tfidf_inputs(pool: dict, cache_dir: str) -> dict:
    """Problem statements and groups for the pool and the extra probe-training problems."""
    extra_problems = {p.task_id: p for p in load_problems("mbpp", cache_dir=cache_dir)}
    missing = [k for k in pool["extra_keys"] if k not in extra_problems]
    assert not missing, f"{len(missing)} extra training problems not in MBPP, e.g. {missing[:3]}"
    return {
        "texts": [pool["problems"][k].prompt for k in pool["keys"]],
        "groups": pool_groups(pool["keys"]),
        "extra_texts": [extra_problems[k].prompt for k in pool["extra_keys"]],
        "extra_groups": pool_groups(pool["extra_keys"]),
    }


def tfidf_scores(tf: dict, y: np.ndarray, extra_y: np.ndarray, tr: np.ndarray, with_extra: bool) -> np.ndarray:
    """P(1.5B fails) on every pool problem from the midterm predictor fit on pool train (+ extra)."""
    texts = [tf["texts"][i] for i in tr] + (tf["extra_texts"] if with_extra else [])
    groups = list(tf["groups"][tr]) + (list(tf["extra_groups"]) if with_extra else [])
    fail = list(map(bool, y[tr])) + (list(map(bool, extra_y)) if with_extra else [])
    return np.array(RiskPredictor().fit(texts, groups, fail).predict_proba(tf["texts"], list(tf["groups"])))


def ablation_split(pool: dict, tf: dict, calls: dict, seed: int, alpha: float, budget: float,
                   min_calib_size: int, acc: OutcomeAccumulator) -> dict:
    """Metrics per router variant on one split's test problems; per-problem
    outcomes go into `acc` for the paired intervals."""
    dec, sc = {}, {}
    res = run_split(pool, seed, alpha, dec, sc)
    tr, cal, te = sc["split"]
    y, groups = pool["y"], tf["groups"]
    S, L, ones = pool["s_ok"][te], pool["l_ok"][te], np.ones(len(te), bool)
    routes = {n: (dec[n]["to_large"], dec[n]["small_ran"]) for n in EXISTING}
    info = {"probe_auc": res["probe"]["auc"]}

    def pre(score_te, tau):   # pre-generation: escalated problems skip the 1.5B
        return score_te > tau, score_te <= tau

    sc["tfidf"] = tfidf_scores(tf, y, pool["extra_y"], tr, with_extra=True)
    sc["tfidf_pool_train"] = tfidf_scores(tf, y, pool["extra_y"], tr, with_extra=False)
    for name in ("tfidf", "tfidf_pool_train"):
        routes[name] = pre(sc[name][te], _crc(sc[name][cal], y[cal], alpha))
        info[f"{name}_auc"] = float(roc_auc_score(y[te], sc[name][te]))

    for name in ("probe", "tfidf"):
        to_large = at_budget(sc[name][te], S, L, budget)[1]
        routes[f"{name}_at_budget"] = (to_large, ~to_large)
        # same share, different problems: what one escalated 7B call costs
        info[f"{name}_at_budget_large_s"] = float(calls["large"]["gpu_time"][te][to_large].mean())

    finite = lambda t: float(t) if np.isfinite(t) else None   # None = escalate everything
    for name in ("probe", "stacked_post"):
        s = sc[name]
        taus, tau_global, own = group_thresholds(s[cal], y[cal], groups[cal], alpha, min_calib_size)
        esc = escalate_by_group(s[te], groups[te], taus, tau_global)
        routes[f"{name}_group"] = (esc, ~esc) if name == "probe" else (esc, ones)
        # what per-group thresholds are for: each group's own retained failure
        info[f"{name}_group"] = {
            "own_threshold": own, "global_tau": finite(tau_global), "taus": {g: finite(taus[g]) for g in own},
            "retained_by_group": {"global": retained_by_group(routes[name][0], S, groups[te], own),
                                  "per_group": retained_by_group(esc, S, groups[te], own)}}
        tau = kept_risk_threshold(s[cal], y[cal], alpha, correction=0)
        routes[f"{name}_uncorrected"] = pre(s[te], tau) if name == "probe" else (s[te] > tau, ones)

    c_s, c_l, c_p = ({cm: calls[m][cm][te] for cm in COST_MODELS} for m in ("small", "large", "probe"))
    full = {cm: float(c_l[cm].sum()) for cm in COST_MODELS}
    metrics = {}
    for name, (to_large, small_ran) in routes.items():
        probed = np.full(len(te), BASE.get(name, name) in USES_PROBE)
        m = _outcome(to_large, small_ran, S, L)
        for cm in COST_MODELS:
            m[f"{cm}_vs_large"] = charge(to_large, small_ran, c_s[cm], c_l[cm], probed, c_p[cm]) / full[cm]
        gpu = cost_per_problem(to_large, small_ran, c_s["gpu_time"], c_l["gpu_time"], probed, c_p["gpu_time"])
        assert np.isclose(gpu.sum() / full["gpu_time"], m["gpu_time_vs_large"])
        acc.add(name, te, correct=np.where(to_large, L, S), to_large=to_large, gpu=gpu)
        metrics[name] = m
    return {"n_test": len(te), "routers": metrics, "info": info}


def summarize(runs: list[dict], alpha: float) -> dict:
    out = {}
    for name in runs[0]["routers"]:
        ms = [r["routers"][name] for r in runs]
        s = {k: _spread([m[k] for m in ms]) for k in ("pass", "to_large", "both_ran", "gpu_time_vs_large",
                                                         "compute_vs_large")}
        rf = [m["retained_failure"] for m in ms if m["retained_failure"] is not None]
        s["retained_failure"] = _spread(rf) if rf else None
        s["share_of_splits_over_alpha"] = float(np.mean(np.array(rf) > alpha)) if rf else None
        s["splits_keeping_nothing"] = len(ms) - len(rf)
        out[name] = s
    return out


def paired_rows(acc: OutcomeAccumulator, budget: float) -> list[dict]:
    gpu_large = float(np.nanmean(acc.per_problem("always_large", "gpu")))
    out = []
    for row, label, b, a in ROWS:
        gpu = paired_bootstrap(acc.per_problem(a, "gpu"), acc.per_problem(b, "gpu"))
        gpu.update({k: gpu[k] / gpu_large for k in ("diff", "lo", "hi")})   # as a share of always-7B
        out.append({"row": row, "component": label.format(budget=budget), "b": b, "a": a,
                    "pass": paired_bootstrap(acc.per_problem(a, "correct"), acc.per_problem(b, "correct")),
                    "to_large": paired_bootstrap(acc.per_problem(a, "to_large"), acc.per_problem(b, "to_large")),
                    "gpu_time_vs_large": gpu})
    return out


def load_aware(live_path: Path, sim_path: Path) -> dict:
    """group_threshold (B) vs group_threshold_load_aware (A) per traffic
    pattern, from the live run and (secondary) the simulator report."""
    pick = lambda d: {"pass": d["overall_pass_rate"], "to_large": d["pct_to_large"],
                      "latency_p95_s": d["latency_p95_s"]}
    live = json.loads(live_path.read_text())
    out = {"source": str(live_path), "n_test_items": live["n_test_items"],
           "benchmark": live["config"]["benchmark"], "group_source": live["group_source"], "live": {}}
    for pat, res in live["results"].items():
        out["live"][pat] = {"B": pick(res["group_threshold"]), "A": pick(res["group_threshold_load_aware"]),
                            "n_requests": res["group_threshold"]["live"]["n_sent"]}
    # Both policies replayed the same request stream; count requests whose outcome differs.
    req_path = live_path.parent / "live_requests.jsonl"
    if req_path.exists():
        by = {}
        for line in open(req_path, encoding="utf-8"):
            r = json.loads(line)
            by.setdefault((r["pattern"], r["policy"]), {})[r["slot"]] = r
        for pat, row in out["live"].items():
            b, a = by[(pat, "group_threshold")], by[(pat, "group_threshold_load_aware")]
            row["same_request_stream"] = b.keys() == a.keys() and all(b[s]["task_id"] == a[s]["task_id"] for s in b)
            row["optional_escalations_A"] = sum(r["kind"] == "optional" for r in a.values())
            row["only_A_passed"] = sum(a[s]["passed"] and not b[s]["passed"] for s in b)
            row["only_B_passed"] = sum(b[s]["passed"] and not a[s]["passed"] for s in b)
            # answers are regenerated live, so an outcome can flip without a routing change
            row["discordant_same_model"] = sum(a[s]["passed"] != b[s]["passed"]
                                               and a[s]["routed_to"] == b[s]["routed_to"] for s in b)
    if sim_path.exists():
        sim = json.loads(sim_path.read_text())["reference_labels"]
        out["simulator"] = {"source": str(sim_path),
                            **{pat: {"B": pick(r["group_threshold"]), "A": pick(r["group_threshold_load_aware"])}
                               for pat, r in sim.items()}}
    return out


def _pct(x) -> str:
    return f"{x:.1%}"


def _pts(r: dict) -> str:
    # two decimals: a bound of +0.01 must not print as +0.0 next to "excludes 0: yes"
    return f"{100 * r['diff']:+.2f} [{100 * r['lo']:+.2f}, {100 * r['hi']:+.2f}]"


def _real(r: dict) -> str:
    return "no" if not r["excludes_zero"] else ("yes, A higher" if r["diff"] > 0 else "yes, A lower")


def _retained(s: dict, seeds: int) -> str:
    none = s["splits_keeping_nothing"]
    if s["retained_failure"] is None:
        return f"keeps none in {none}/{seeds} splits"
    out = f"{s['retained_failure']['mean']:.3f} ({s['share_of_splits_over_alpha']:.0%})"
    return out + (f"; keeps none in {none}/{seeds}" if none else "")


def table(summary: dict, paired: list[dict], live: dict, facts: dict, seeds: int, alpha: float, n_test: int) -> str:
    lines = [
        f"Ablations on {facts['n']} problems ({facts['n_humaneval']} HumanEval + {facts['n_mbpp_plus']} MBPP+), "
        f"{seeds} random 40/30/30 train/calib/test splits ({n_test} test problems each), alpha = {alpha}; "
        "each cell is B (without the component) → A (with it), mean over splits, and intervals are 95% paired "
        "bootstrap intervals over problems.",
        "",
        "| Row | Component tested (B → A) | Problems solved | A − B solved, pts [95% CI] | CI excludes 0? "
        "| Sent to 7B | GPU time vs always-7B | A − B GPU time, pts [95% CI] | Retained failure (splits > α) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in paired:
        b, a = summary[r["b"]], summary[r["a"]]
        lines.append(
            f"| {r['row']} | {r['component']} | {_pct(b['pass']['mean'])} → {_pct(a['pass']['mean'])} "
            f"| {_pts(r['pass'])} | {_real(r['pass'])} "
            f"| {_pct(b['to_large']['mean'])} → {_pct(a['to_large']['mean'])} "
            f"| {_pct(b['gpu_time_vs_large']['mean'])} → {_pct(a['gpu_time_vs_large']['mean'])} "
            f"| {_pts(r['gpu_time_vs_large'])} | {_retained(b, seeds)} → {_retained(a, seeds)} |")
    lines += [
        "",
        f"Row 7, load-aware escalation (read from the live 2-GPU run, not recomputed). Different pool: "
        f"{live['benchmark'].replace('+', ' + ')}, {live['n_test_items']} test problems from one split, TF-IDF "
        "predictor with per-group thresholds; one run per traffic pattern, so no interval. "
        "B = group_threshold, A = group_threshold_load_aware; both replay the same request stream.",
        "",
        "| Traffic | Requests | Problems solved | Sent to 7B | p95 latency | Optional escalations in A "
        "| Requests only A solved / only B solved |",
        "|---|---|---|---|---|---|---|",
    ]
    for pat, r in live["live"].items():
        b, a = r["B"], r["A"]
        opt = r.get("optional_escalations_A", "n/a")
        disc = f"{r['only_A_passed']} / {r['only_B_passed']}" if "only_A_passed" in r else "n/a"
        lines.append(f"| {pat} | {r['n_requests']} | {_pct(b['pass'])} → {_pct(a['pass'])} "
                     f"| {_pct(b['to_large'])} → {_pct(a['to_large'])} "
                     f"| {b['latency_p95_s']:.2f} s → {a['latency_p95_s']:.2f} s | {opt} | {disc} |")
    return "\n".join(lines) + "\n"


def group_retained_summary(runs: list[dict], name: str, alpha: float) -> dict:
    """Per group with its own threshold: mean retained failure over splits
    and share of splits over alpha, under the global vs per-group threshold."""
    out = {}
    for arm in ("global", "per_group"):
        per = {}
        for r in runs:
            for g, v in r["info"][name]["retained_by_group"][arm].items():
                if v is not None:
                    per.setdefault(g, []).append(v)
        out[arm] = {g: {"mean": float(np.mean(v)), "share_over_alpha": float(np.mean(np.array(v) > alpha)),
                        "n_splits": len(v)} for g, v in sorted(per.items())}
    return out


def notes(summary: dict, runs: list[dict], facts: dict, live: dict, budget: float, alpha: float,
          by_group: dict) -> str:
    own = [len(r["info"]["probe_group"]["own_threshold"]) for r in runs]
    own += [len(r["info"]["stacked_post_group"]["own_threshold"]) for r in runs]
    sets = sorted({g for r in runs for n in ("probe_group", "stacked_post_group") for g in r["info"][n]["own_threshold"]})
    n_own = f"{min(own)}" if min(own) == max(own) else f"{min(own)} to {max(own)}"
    grp = lambda name, arm: ", ".join(f"{g} {d['mean']:.3f} ({d['share_over_alpha']:.0%})"
                                      for g, d in by_group[name][arm].items())
    tp = summary["tfidf_pool_train"]
    auc = {n: np.mean([r["info"][f"{n}_auc"] for r in runs]) for n in ("probe", "tfidf", "tfidf_pool_train")}
    large_s = {n: np.mean([r["info"][f"{n}_at_budget_large_s"] for r in runs]) for n in ("probe", "tfidf")}
    sim = live.get("simulator", {})
    lines = [
        "Notes:",
        f"- Groups: HumanEval reference labels; MBPP+ tasks take the original-MBPP label of the same task "
        f"number. {facts['unlabeled_pool']} pool problems have no label ({', '.join(facts['unlabeled_keys'])}; "
        f"MBPP task numbers 1-10 are the paper's few-shot examples and were never labeled) and use \"other\". "
        f"Pool groups: {', '.join(f'{g} {n}' for g, n in facts['group_counts'].items())}.",
        f"- Per-group thresholds (min {facts['min_calib_size']} calib problems per group, else the global one): "
        f"{n_own} groups got their own threshold in each split ({', '.join(sets)}); every other group uses the "
        f"global threshold. Retained failure within those groups, mean over splits (share of splits > alpha), "
        f"global → per group: probe {grp('probe_group', 'global')} → {grp('probe_group', 'per_group')}; "
        f"check + confidence {grp('stacked_post_group', 'global')} → {grp('stacked_post_group', 'per_group')}.",
        f"- TF-IDF row: midterm RiskPredictor refit per split on the probe's training problems (pool train + "
        f"{facts['n_extra_train']} original-MBPP problems not in MBPP+). Test AUC: TF-IDF {auc['tfidf']:.3f}, "
        f"probe {auc['probe']:.3f}. Where no TF-IDF threshold passes the rule on calib it escalates everything "
        f"(keeps none); its retained failure and share over alpha are over the other splits. Trained on pool "
        f"train only, TF-IDF solves {_pct(tp['pass']['mean'])} and sends {_pct(tp['to_large']['mean'])} to the "
        f"7B (AUC {auc['tfidf_pool_train']:.3f}).",
        f"- Row 1b sends the top {budget:.0%} by score to the 7B on every split, so retained failure there is "
        f"not calibrated to alpha. Its GPU-time gap is not about the share: the problems the probe escalates "
        f"get longer 7B answers ({large_s['probe']:.2f} s per 7B call vs {large_s['tfidf']:.2f} s for TF-IDF's), "
        "and the probe pays its prompt pass.",
        "- GPU time: measured per-request latency on one A100 per model (cli.analyze_cost): a post-generation "
        "router pays for both models when it escalates; a router using the probe pays a 1.5B prompt pass on "
        "problems sent straight to the 7B. Retained failure = share of the problems kept on the 1.5B that it "
        f"fails; in brackets the share of splits where that exceeds alpha = {alpha}.",
    ]
    rows7 = live["live"].values()
    if all("discordant_same_model" in r for r in rows7):
        disc = sum(r["only_A_passed"] + r["only_B_passed"] for r in rows7)
        lines.append(f"- Row 7: answers were generated live, so an outcome can differ between the two policies "
                     f"without a routing change: {sum(r['discordant_same_model'] for r in rows7)} of the {disc} "
                     "requests one policy solved and the other did not went to the same model under both.")
    if sim:
        lines.append(
            f"- Row 7 in the simulator ({Path(sim['source']).name}, simulated queueing): solved "
            + "; ".join(f"{pat} {_pct(sim[pat]['B']['pass'])} → {_pct(sim[pat]['A']['pass'])}, to 7B "
                        f"{_pct(sim[pat]['B']['to_large'])} → {_pct(sim[pat]['A']['to_large'])}"
                        for pat in ("low", "normal", "bursty") if pat in sim) + ".")
    return "\n".join(lines) + "\n"


def plot(path: Path, paired: list[dict], seeds: int) -> None:
    """A - B with 95% intervals per ablation row: problems solved and GPU time."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, muted, grid, axis, surface = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
    accent = "#2a78d6"
    labels = [f"{r['row']}  {r['component']}" for r in paired]
    y = np.arange(len(paired))[::-1]
    panels = (("pass", "A − B problems solved (points)"),
              ("gpu_time_vs_large", "A − B GPU time (points of always-7B)"))
    with plt.rc_context({"font.family": ["Arial", "DejaVu Sans"], "font.size": 9}):
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True, facecolor=surface)
        for ax, (key, title) in zip(axes, panels):
            ax.set_facecolor(surface)
            ax.axvline(0, color=axis, lw=1, zorder=1)
            for yi, r in zip(y, paired):
                d = r[key]
                color = accent if d["excludes_zero"] else muted   # intervals that exclude 0 in the accent
                ax.plot([100 * d["lo"], 100 * d["hi"]], [yi, yi], color=color, lw=2, solid_capstyle="round", zorder=2)
                ax.plot(100 * d["diff"], yi, "o", ms=8, color=color, mec=surface, mew=2, zorder=3)
            ax.grid(axis="x", color=grid, lw=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(axis)
            ax.tick_params(colors=axis, labelcolor=muted, left=False)
            ax.set_title(title, color=ink, loc="left", fontsize=10)
        axes[0].set_yticks(y)
        axes[0].set_yticklabels(labels, color=ink2)
        fig.suptitle(f"Each component's effect, A (with) − B (without), mean and 95% paired bootstrap interval "
                     f"over problems ({seeds} splits); blue = interval excludes 0",
                     color=ink, x=0.01, ha="left", fontsize=10.5)
        fig.tight_layout()
        fig.savefig(path, dpi=150, facecolor=surface)
        plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_pool_args(ap)
    ap.set_defaults(no_learned=True)   # no row uses the learned routers: skip the text encoder
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--budget", type=float, default=0.3, help="share sent to the 7B in row 1b")
    ap.add_argument("--min-calib-size", type=int, default=20,
                    help="per-group thresholds: smaller calib groups use the global threshold")
    ap.add_argument("--checks-cache", default="data/results/analysis_combined/example_checks.jsonl",
                    help="example-check results, shared with cli.analyze_combined")
    ap.add_argument("--live-report", default="data/results/zaratan/live_24214246/live_report.json")
    ap.add_argument("--sim-report", default="data/results/zaratan_t0_he_mbpp_experiment_report.json")
    ap.add_argument("--out-dir", default="data/results/analysis_ablations")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # sklearn >= 1.10 warns on every LogisticRegression(C=...); the fits are unchanged.
    warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)

    pool = load_pool(args, Path(args.checks_cache))
    calls = call_costs(pool)
    tf = tfidf_inputs(pool, args.cache_dir)
    unlabeled = [k for k, g in zip(pool["keys"], tf["groups"]) if g == OTHER]
    gs, gn = np.unique(tf["groups"], return_counts=True)
    facts = {"n": len(pool["keys"]), "n_humaneval": int((pool["bench"] == "he").sum()),
             "n_mbpp_plus": int((pool["bench"] == "mp").sum()), "n_extra_train": len(pool["extra_keys"]),
             "group_counts": {str(g): int(n) for g, n in sorted(zip(gs, gn), key=lambda t: -t[1])},
             "unlabeled_pool": len(unlabeled), "unlabeled_keys": unlabeled,
             "unlabeled_extra": int((tf["extra_groups"] == OTHER).sum()), "min_calib_size": args.min_calib_size}
    print(f"groups: {facts['group_counts']}; {len(unlabeled)} pool problems without a label -> {OTHER}")

    acc = OutcomeAccumulator(len(pool["keys"]))
    runs = []
    for seed in range(args.seeds):
        runs.append(ablation_split(pool, tf, calls, seed, args.alpha, args.budget, args.min_calib_size, acc))
        r, i = runs[-1]["routers"], runs[-1]["info"]
        print(f"  seed {seed:2d}: tfidf auc {i['tfidf_auc']:.3f} pass {r['tfidf']['pass']:.3f} | "
              f"probe auc {i['probe_auc']:.3f} pass {r['probe']['pass']:.3f} | "
              f"own group thresholds {i['probe_group']['own_threshold']}", flush=True)

    summary = summarize(runs, args.alpha)
    paired = paired_rows(acc, args.budget)
    by_group = {n: group_retained_summary(runs, n, args.alpha) for n in ("probe_group", "stacked_post_group")}
    live = load_aware(Path(args.live_report), Path(args.sim_report))
    n_test = runs[0]["n_test"]
    report = {"seeds": args.seeds, "alpha": args.alpha, "budget": args.budget, "n_test": n_test, "facts": facts,
              "rows": paired, "summary": summary, "retained_failure_by_group": by_group, "load_aware": live,
              "per_split": runs}
    (out / "ablation_report.json").write_text(json.dumps(report, indent=2))
    md = table(summary, paired, live, facts, args.seeds, args.alpha, n_test) + "\n" + \
        notes(summary, runs, facts, live, args.budget, args.alpha, by_group)
    (out / "ablation_table.md").write_text(md)
    plot(out / "ablation_effects.png", paired, args.seeds)
    print("\n" + md)
    print(f"wrote {out}/ablation_report.json, ablation_table.md, ablation_effects.png")


if __name__ == "__main__":
    main()
