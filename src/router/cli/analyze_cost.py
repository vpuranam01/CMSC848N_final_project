"""What each router actually COSTS, not just how often it calls the 7B.

cli.analyze_combined reports `to_large`, the share of problems answered by
the 7B. For a post-generation cascade (the example check) that undercounts:
the 1.5B runs on EVERY problem, and the escalated ones then pay for the 7B
as well. Here every routing decision from cli.analyze_combined (same pool,
same splits, same thresholds) is charged for every model call it makes,
under two cost models:

  gpu_time  measured: each record's `latency_s`, the wall-clock time of that
            one request on an A100 serving one model, one request at a time
            (scripts/zaratan/run_baseline.slurm). Both models ran on the
            same GPU type, so their GPU-seconds compare directly.
  compute   estimated: 2 x non-embedding parameters x tokens processed
            (prompt + answer), the usual forward-pass FLOPs estimate. Closer
            to the cost under batched serving, where many requests share
            the GPU and one request's wall-clock time stops being its cost.

Measured time makes a 7B answer token about 2.5x a 1.5B one; the compute
estimate makes it 5x. Reporting both shows whether a conclusion depends on
the cost model. Costs are relative to always-7B on the same test split.

The probe reads the 1.5B's hidden state at the end of the prompt, so a
router that uses it pays for one 1.5B pass over the prompt (no answer
written) on every problem. On problems the probe keeps, that pass is the
start of the 1.5B's own generation and costs nothing extra; on problems it
sends straight to the 7B it is charged separately. The learned-router
baselines' text encoder (BGE-small, ~33M parameters) is not charged: it is
under 3% of a 1.5B prompt pass. Its compute is exact
under the estimate above; its GPU time is estimated from a per-model
linear fit of latency on (prompt tokens, answer tokens), taking the
intercept plus the prompt term (~0.01 s, vs ~0.35 s for a full 1.5B call).

Also reported: `wait_p95_s`, the 95th-percentile time one request takes end
to end (1.5B, then the example check, then the 7B if escalated), since a
cascade makes every escalated request wait for both models. Measured with
no queueing, so it is a lower bound under load.

The `oracle` here is the cheapest perfect router: it sends exactly the
large-only problems to the 7B and never runs the 1.5B on them.
(cli.analyze_combined's oracle charges a 1.5B run on every problem; the
pass rate is the same.)

Usage:
    PYTHONPATH=src python -m router.cli.analyze_cost
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from router.cli.analyze_combined import ROUTERS, add_pool_args, load_pool, run_split

MODELS = ("small", "large")
COST_MODELS = ("gpu_time", "compute")

# Non-embedding parameter counts from the model cards
# (huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct and -7B-Instruct).
PARAMS = {"small": 1.31e9, "large": 6.53e9}

# Routers that run the example check (one CPU sandbox run) on every answer the 1.5B writes.
USES_CHECK = {"example_cascade", "probe_then_check", "stacked_post"}
# Routers that need the probe score, i.e. a 1.5B pass over every prompt.
USES_PROBE = {"probe", "probe_transfer", "probe_then_check", "stacked_post"}

NAMES = {
    "always_small": "Always 1.5B",
    "always_large": "Always 7B",
    "oracle": "Perfect router",
    "probe": "Probe only (decides before generating)",
    "probe_transfer": "Probe trained on other data",
    "example_cascade": "Example check",
    "probe_then_check": "Probe, then example check",
    "stacked_post": "Example check + confidence score",
    "hybrid_det": "Learned router, Hybrid LLM style (prompt embedding)",
    "hybrid_fail": "Learned router, prompt embedding, small-fails label",
    "routellm_sw": "Learned router, RouteLLM SW ranking",
}


def call_costs(pool: dict) -> dict[str, dict[str, np.ndarray]]:
    """{"small" / "large" / "probe": {cost model: per-problem cost}}, aligned
    with pool["keys"]. "probe" is the 1.5B's pass over the prompt alone."""
    out = {}
    for m in MODELS:
        recs = [pool[m][k] for k in pool["keys"]]
        missing = [k for k, r in zip(pool["keys"], recs)
                   if r["prompt_tokens"] is None or r["completion_tokens"] is None]
        if missing:
            raise SystemExit(f"{len(missing)} {m} records have no token counts, e.g. {missing[:3]}")
        prompt = np.array([r["prompt_tokens"] for r in recs], float)
        answer = np.array([r["completion_tokens"] for r in recs], float)
        out[m] = {
            "gpu_time": np.array([float(r["latency_s"]) for r in recs]),
            "compute": 2 * PARAMS[m] * (prompt + answer),
        }
        if m == "small":
            X = np.column_stack([np.ones(len(recs)), prompt, answer])
            (a, b_prompt, _), *_ = np.linalg.lstsq(X, out[m]["gpu_time"], rcond=None)
            out["probe"] = {"gpu_time": np.clip(a + b_prompt * prompt, 0, None),
                            "compute": 2 * PARAMS[m] * prompt}
    return out


def charge(to_large: np.ndarray, small_ran: np.ndarray, c_small: np.ndarray, c_large: np.ndarray,
           probed: np.ndarray | None = None, c_probe: np.ndarray | None = None) -> float:
    """Total cost of a set of routing decisions: every 1.5B call that ran,
    every 7B call that ran, and the probe's prompt pass on `probed`
    problems where the 1.5B did not go on to answer."""
    total = c_small[small_ran].sum() + c_large[to_large].sum()
    if probed is not None:
        total += c_probe[probed & ~small_ran].sum()
    return float(total)


def wait_times(to_large, small_ran, checked, lat_small, lat_large, check_s: float,
               probed=None, lat_probe=None) -> np.ndarray:
    """End-to-end seconds per request: the calls that ran, one after another."""
    wait = lat_small * small_ran + check_s * checked + lat_large * to_large
    if probed is not None:
        wait = wait + lat_probe * (probed & ~small_ran)
    return wait


def curve(order, S, L, c_small: dict, c_large: dict, pre: bool, flag=None,
          c_probe: dict | None = None, n_points: int = 51) -> dict:
    """Pass rate and relative cost as the share escalated (highest `order`
    first) goes from 0 to 1.

    pre=True:  a pre-generation router; escalated problems skip the 1.5B
               (paying only `c_probe`, if given). The rest run the 1.5B
               and, if `flag` is given, go to the 7B when flagged (so share
               0 is the example check alone).
    pre=False: a post-generation router; the 1.5B runs on everything first.
    """
    rank = np.argsort(-np.asarray(order), kind="stable")
    n = len(S)
    probed = np.ones(n, bool) if c_probe is not None else None
    out = {"share": [], "pass": [], **{cm: [] for cm in c_small}}
    for q in np.linspace(0, 1, n_points):
        top = np.zeros(n, bool)
        top[rank[: int(round(q * n))]] = True
        if pre:
            small_ran = ~top
            to_large = top | (small_ran & flag) if flag is not None else top
        else:
            small_ran = np.ones(n, bool)
            to_large = top
        out["share"].append(float(q))
        out["pass"].append(float(np.where(to_large, L, S).mean()))
        for cm in c_small:
            cost = charge(to_large, small_ran, c_small[cm], c_large[cm],
                          probed, c_probe[cm] if c_probe is not None else None)
            out[cm].append(cost / float(c_large[cm].sum()))
    return {k: np.array(v) for k, v in out.items()}


def cost_split(pool: dict, calls: dict, seed: int, alpha: float, check_s: float,
               n_points: int) -> tuple[dict, dict, int]:
    """(metrics per router, curves, test size) for one train/calib/test split.
    Metrics are fractions (pass, to_large, both_ran, costs vs always-7B)
    except gpu_s_per_problem and wait_p95_s, which are seconds."""
    dec: dict = {}
    run_split(pool, seed, alpha, dec)
    te = dec["always_large"]["test"]
    S, L = pool["s_ok"][te], pool["l_ok"][te]
    c_s, c_l, c_p = ({cm: calls[m][cm][te] for cm in COST_MODELS} for m in ("small", "large", "probe"))
    full = {cm: float(c_l[cm].sum()) for cm in COST_MODELS}
    oracle_large = ~S & L
    dec["oracle"] = {"test": te, "to_large": oracle_large, "small_ran": ~oracle_large, "score": None}

    metrics = {}
    for name in ROUTERS:
        if name not in dec:   # learned routers skipped with --no-learned
            continue
        d = dec[name]
        to_large, small_ran = d["to_large"], d["small_ran"]
        checked = small_ran if name in USES_CHECK else np.zeros(len(te), bool)
        probed = np.full(len(te), name in USES_PROBE)
        cost = {cm: charge(to_large, small_ran, c_s[cm], c_l[cm], probed, c_p[cm]) for cm in COST_MODELS}
        wait = wait_times(to_large, small_ran, checked, c_s["gpu_time"], c_l["gpu_time"], check_s,
                          probed, c_p["gpu_time"])
        metrics[name] = {
            "pass": float(np.where(to_large, L, S).mean()),
            "to_large": float(to_large.mean()),
            "both_ran": float((small_ran & to_large).mean()),
            **{f"{cm}_vs_large": cost[cm] / full[cm] for cm in COST_MODELS},
            "gpu_s_per_problem": cost["gpu_time"] / len(te),
            "wait_p95_s": float(np.percentile(wait, 95)),
        }

    curves = {
        "probe": curve(dec["probe"]["score"], S, L, c_s, c_l, pre=True, c_probe=c_p, n_points=n_points),
        "probe_then_check": curve(dec["probe_then_check"]["score"], S, L, c_s, c_l, pre=True,
                                  flag=pool["flag"][te], c_probe=c_p, n_points=n_points),
        "stacked_post": curve(dec["stacked_post"]["score"], S, L, c_s, c_l, pre=False, n_points=n_points),
    }
    return metrics, curves, len(te)


def _spread(values) -> dict:
    v = np.asarray(values, float)
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}


TABLE_ORDER = ["always_small", "always_large", "oracle", "example_cascade", "probe_then_check",
               "stacked_post", "probe", "probe_transfer", "hybrid_det", "hybrid_fail", "routellm_sw"]


def _table(summary: dict, seeds: int, alpha: float, n_test: int) -> str:
    pct = lambda d: f"{d['mean']:.1%}"

    def rng(d):
        lo, hi = f"{d['min']:.0%}", f"{d['max']:.0%}"
        return pct(d) if lo == hi else f"{pct(d)} ({lo} to {hi})"

    lines = [
        f"Mean over {seeds} random splits ({n_test} test problems each, HumanEval + MBPP+, "
        f"thresholds at alpha = {alpha}); ranges are min to max over splits.",
        "",
        "| Router | Problems solved | Sent to 7B | Paid for both models | GPU time vs always-7B "
        "| Compute vs always-7B | 95% of requests finish within |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in TABLE_ORDER:
        if name not in summary:
            continue
        s = summary[name]
        lines.append(
            f"| {NAMES[name]} | {rng(s['pass'])} | {pct(s['to_large'])} | {pct(s['both_ran'])} "
            f"| {rng(s['gpu_time_vs_large'])} | {pct(s['compute_vs_large'])} | {s['wait_p95_s']['mean']:.1f} s |"
        )
    return "\n".join(lines) + "\n"


def _plot(path: Path, summary: dict, curves: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    ink, ink2, muted = "#0b0b0b", "#52514e", "#898781"
    grid, axis, surface = "#e1e0d9", "#c3c2b7", "#fcfcfb"
    series = {"probe": "#2a78d6", "probe_then_check": "#eb6834", "stacked_post": "#1baf7a"}
    points = {  # label offset in points, horizontal alignment
        "always_small": ((10, -4), "left"),
        "always_large": ((0, -18), "center"),
        "oracle": ((10, 2), "left"),
        "example_cascade": ((-10, 6), "right"),
    }
    titles = {"gpu_time": "Measured GPU time", "compute": "Estimated compute"}
    rc = {"font.family": ["Arial", "DejaVu Sans"], "font.size": 10}
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True, facecolor=surface)
        for ax, cm in zip(axes, COST_MODELS):
            ax.set_facecolor(surface)
            for name, color in series.items():
                c = curves[name]
                ax.plot(c[cm], c["pass"], color=color, lw=2, label=NAMES[name], zorder=3)
            for name, (offset, ha) in points.items():
                x, y = summary[name][f"{cm}_vs_large"]["mean"], summary[name]["pass"]["mean"]
                ax.plot(x, y, "o", ms=8, color=ink, mec=surface, mew=2, zorder=5)
                ax.annotate(NAMES[name], (x, y), xytext=offset, textcoords="offset points",
                            ha=ha, fontsize=9, color=ink2)
            ax.grid(color=grid, lw=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(axis)
            ax.tick_params(colors=axis, labelcolor=muted)
            ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
            ax.set_xlabel("Cost, as a share of always using the 7B", color=ink2)
            ax.set_title(titles[cm], color=ink, loc="left", fontsize=11)
        axes[0].set_ylim(bottom=0.58)
        axes[0].yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        axes[0].set_ylabel("Problems solved (test split)", color=ink2)
        axes[1].legend(frameon=False, loc="lower right", fontsize=9, labelcolor=ink2)
        fig.suptitle("Problems solved vs. what the router costs (mean over splits)",
                     color=ink, x=0.01, ha="left", fontsize=12)
        fig.tight_layout()
        fig.savefig(path, dpi=150, facecolor=surface)
        plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_pool_args(ap)
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--check-s", type=float, default=0.05,
                    help="seconds for one example check (CPU sandbox run; ~0.05 s measured on a laptop)")
    ap.add_argument("--checks-cache", default="data/results/analysis_combined/example_checks.jsonl",
                    help="example-check results, shared with cli.analyze_combined")
    ap.add_argument("--n-points", type=int, default=51)
    ap.add_argument("--out-dir", default="data/results/analysis_cost")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    pool = load_pool(args, Path(args.checks_cache))
    calls = call_costs(pool)
    per_call = {m: {"gpu_s_mean": float(calls[m]["gpu_time"].mean()),
                    "gpu_s_median": float(np.median(calls[m]["gpu_time"])),
                    "tflops_mean": float(calls[m]["compute"].mean() / 1e12)} for m in calls}
    print(f"one 1.5B call: {per_call['small']['gpu_s_mean']:.2f} GPU-s on average; "
          f"one 7B call: {per_call['large']['gpu_s_mean']:.2f} GPU-s")

    runs, split_curves = [], []
    for seed in range(args.seeds):
        m, c, n_test = cost_split(pool, calls, seed, args.alpha, args.check_s, args.n_points)
        runs.append(m)
        split_curves.append(c)
        print(f"  seed {seed:2d}: example check pass {m['example_cascade']['pass']:.3f} at "
              f"{m['example_cascade']['gpu_time_vs_large']:.0%} of always-7B GPU time", flush=True)

    metrics = list(runs[0][ROUTERS[0]])
    summary = {name: {k: _spread([r[name][k] for r in runs]) for k in metrics} for name in ROUTERS if name in runs[0]}
    curves = {name: {k: np.mean([c[name][k] for c in split_curves], axis=0).tolist()
                     for k in split_curves[0][name]} for name in split_curves[0]}

    report = {
        "seeds": args.seeds, "alpha": args.alpha, "n_test": n_test,
        "per_call": per_call, "check_s": args.check_s, "params_non_embedding": PARAMS,
        "summary": summary, "curves_mean_over_splits": curves, "per_split": runs,
    }
    (out / "cost_report.json").write_text(json.dumps(report, indent=2))
    table = _table(summary, args.seeds, args.alpha, n_test)
    (out / "cost_table.md").write_text(table)
    _plot(out / "quality_vs_cost.png", summary, curves)
    print("\n" + table)
    print(f"wrote {out}/cost_report.json, cost_table.md, quality_vs_cost.png")


if __name__ == "__main__":
    main()
