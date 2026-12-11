"""Figures for the final report: problems solved against (a) the share of
problems sent to the 7B and (b) measured GPU time, for every scored router,
including the answer-confidence cascade of cli.analyze_extensions.

Same pool, same 20 splits and the same alpha = 0.2 operating points as
cli.analyze_combined (Table 1); the GPU-time accounting is cli.analyze_cost's
(post-generation routers pay for the 1.5B on every problem and for both
models on escalated ones; routers using the probe pay its prompt pass on
problems sent straight to the 7B). Curves sweep each router's threshold on
the test problems and are averaged over splits.

Writes, under --out-dir:
    figure1_quality_vs_share.png   report Figure 1 (sized for one column)
    figure_quality_vs_gpu_time.png the same curves against GPU time
    figure_curves.json             the averaged curves and operating points

Usage:
    PYTHONPATH=src python -m router.cli.plot_report_figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from router.cli.analyze_combined import _crc, add_pool_args, load_pool, run_split, share_curve, split_indices
from router.cli.analyze_cost import USES_PROBE, call_costs, charge, curve
from router.cli.analyze_extensions import confidence_score

# router: (label, colour, decides before generation?)
CURVES = {
    "hybrid_det": ("Hybrid-LLM-style (text)", "#9b4dca", True),
    "hybrid_fail": ("Same, small-fails label (text)", "#c78ae6", True),
    "routellm_sw": ("RouteLLM-style (text)", "#d4a017", True),
    "probe": ("Hidden-state probe", "#2a78d6", True),
    "confidence": ("Answer confidence", "#d6336c", False),
    "probe_then_check": ("Probe, then check", "#eb6834", True),
    "stacked_post": ("Check with confidence", "#1baf7a", False),
}
POINTS = {  # fixed rules: label, then text offset (points) and alignment on the share / GPU-time plot
    "always_small": ("Always 1.5B", ((4, -2), "left"), ((4, -2), "left")),
    "always_large": ("Always 7B", ((-2, 5), "right"), ((0, 5), "center")),
    "example_check": ("Example check", ((-5, 4), "right"), ((-5, 3), "right")),
}


def collect(pool: dict, seeds: int, alpha: float, n_points: int) -> dict:
    calls = call_costs(pool)
    s_ok, l_ok, flag, y = pool["s_ok"], pool["l_ok"], pool["flag"], pool["y"]
    conf = confidence_score(pool)
    acc: dict = {"share": {}, "gpu": {}, "points": {}}

    def add(store, key, value):
        store.setdefault(key, []).append(value)

    for seed in range(seeds):
        dec: dict = {}
        run_split(pool, seed, alpha, dec)
        te = dec["always_large"]["test"]
        S, L, F = s_ok[te], l_ok[te], flag[te]
        c_s, c_l, c_p = ({"gpu_time": calls[m]["gpu_time"][te]} for m in ("small", "large", "probe"))
        full = float(c_l["gpu_time"].sum())

        # the answer-confidence cascade, calibrated like every other router
        _, cal, te2 = split_indices(seed, pool["bench"], y)   # the split run_split used
        assert np.array_equal(te, te2)
        tau = _crc(conf[cal], y[cal], alpha)
        dec["confidence"] = {"test": te, "to_large": conf[te] > tau,
                             "small_ran": np.ones(len(te), bool), "score": conf[te]}
        dec["example_check"] = {"test": te, "to_large": F, "small_ran": np.ones(len(te), bool),
                                "score": None}
        dec["oracle"] = {"test": te, "to_large": ~S & L, "small_ran": ~(~S & L), "score": None}

        for name, (_, _, pre) in CURVES.items():
            score = dec[name]["score"]
            fl = F if name == "probe_then_check" else None
            sh, ps = share_curve(score, S, L, fl, n_points)
            add(acc["share"], name, np.vstack([sh, ps]))
            cp = c_p if name in USES_PROBE else None
            cv = curve(score, S, L, c_s, c_l, pre=pre, flag=fl, c_probe=cp, n_points=n_points)
            add(acc["gpu"], name, np.vstack([cv["gpu_time"], cv["pass"]]))
        prio = np.where(~S & L, 3, np.where(~S, 2, np.where(L, 1, 0))).astype(float)
        sh, ps = share_curve(prio, S, L, None, n_points)
        add(acc["share"], "oracle", np.vstack([sh, ps]))

        for name in [*CURVES, *POINTS, "oracle"]:
            d = dec[name]
            probed = np.full(len(te), name in USES_PROBE)
            gpu = charge(d["to_large"], d["small_ran"], c_s["gpu_time"], c_l["gpu_time"],
                         probed, c_p["gpu_time"]) / full
            add(acc["points"], name, [float(d["to_large"].mean()), gpu,
                                      float(np.where(d["to_large"], L, S).mean())])
        print(f"  seed {seed:2d} done", flush=True)

    mean = lambda v: np.mean(np.stack(v), axis=0)
    return {"seeds": seeds, "alpha": alpha,
            "share": {k: mean(v).tolist() for k, v in acc["share"].items()},
            "gpu": {k: mean(v).tolist() for k, v in acc["gpu"].items()},
            "points": {k: dict(zip(("to_large", "gpu_time", "pass"), mean(v).tolist()))
                       for k, v in acc["points"].items()}}


def plot(path: Path, data: dict, axis: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    ink, ink2, muted, grid, ax_c, surface = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
    key = "share" if axis == "share" else "gpu"
    px = "to_large" if axis == "share" else "gpu_time"
    with plt.rc_context({"font.family": ["Arial", "DejaVu Sans"], "font.size": 6.5}):
        # one ICML column (3.25 in) at about 0.9 scale, so 6.5 pt text prints near 6 pt;
        # the 8.5 : 5.6 aspect of the original Figure 1 keeps its height in the paper unchanged
        fig, ax = plt.subplots(figsize=(3.6, 2.37), facecolor=surface)
        ax.set_facecolor(surface)
        if axis == "share":
            x, yv = data["share"]["oracle"]
            ax.plot(x, yv, "--", color=muted, lw=0.8, label="Perfect router", zorder=2)
        else:
            p = data["points"]["oracle"]
            ax.plot(p[px], p["pass"], "s", ms=3.5, color=muted, mec=surface, mew=0.6, zorder=5)
            ax.annotate("Perfect router", (p[px], p["pass"]), xytext=(4, -2), textcoords="offset points",
                        fontsize=5.8, color=ink2)
        for name, (label, color, _) in CURVES.items():
            x, yv = data[key][name]
            ax.plot(x, yv, color=color, lw=1.0, label=label, zorder=3)
            p = data["points"][name]
            ax.plot(p[px], p["pass"], "o", ms=3, color=color, mec=surface, mew=0.5, zorder=4)
        for name, (label, *pos) in POINTS.items():
            p = data["points"][name]
            offset, ha = pos[0 if axis == "share" else 1]
            ax.plot(p[px], p["pass"], "D" if name == "example_check" else "s", ms=3.5, color=ink,
                    mec=surface, mew=0.6, zorder=5)
            ax.annotate(label, (p[px], p["pass"]), xytext=offset, textcoords="offset points", ha=ha,
                        fontsize=5.8, color=ink2, zorder=6,
                        bbox=dict(boxstyle="square,pad=0.1", fc=surface, ec="none", alpha=0.85))
        ax.axhline(data["points"]["always_large"]["pass"], color=ax_c, lw=0.6, ls=":", zorder=1)
        ax.grid(color=grid, lw=0.4)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(ax_c)
        ax.tick_params(colors=ax_c, labelcolor=muted, labelsize=6, length=2, width=0.5)
        for side in ("left", "bottom"):
            ax.spines[side].set_linewidth(0.5)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_ylim(0.59, 0.84)
        ax.set_xlabel("Problems sent to the 7B" if axis == "share"
                      else "GPU time, relative to always using the 7B", color=ink2)
        ax.set_ylabel("Problems solved", color=ink2)
        ax.legend(frameon=False, loc="lower right", fontsize=5.6, labelcolor=ink2, handlelength=1.4,
                  labelspacing=0.25, borderaxespad=0.2)
        fig.tight_layout(pad=0.2)
        fig.savefig(path, dpi=300, facecolor=surface)
        plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_pool_args(ap)
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--n-points", type=int, default=51)
    ap.add_argument("--out-dir", default="data/results/analysis_extensions")
    ap.add_argument("--replot", action="store_true",
                    help="redraw from the saved figure_curves.json instead of recomputing the splits")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.replot:
        data = json.loads((out / "figure_curves.json").read_text())
    else:
        pool = load_pool(args, Path("data/results/analysis_combined/example_checks.jsonl"))
        data = collect(pool, args.seeds, args.alpha, args.n_points)
        (out / "figure_curves.json").write_text(json.dumps(data, indent=1))
    plot(out / "figure1_quality_vs_share.png", data, "share")
    plot(out / "figure_quality_vs_gpu_time.png", data, "gpu")
    for name, p in data["points"].items():
        print(f"{name:18s} to7B {100*p['to_large']:5.1f}  GPU {100*p['gpu_time']:5.1f}  solved {100*p['pass']:5.1f}")
    print(f"wrote {out}/figure1_quality_vs_share.png, figure_quality_vs_gpu_time.png, figure_curves.json")


if __name__ == "__main__":
    main()
