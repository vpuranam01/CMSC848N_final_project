"""Learning curve: would the learned routers work with more training data?

The prompt-only learned routers (Hybrid LLM / RouteLLM style) route about as
well as chance with the ~805 training problems we have. This trains them on
growing subsets of that training set (10% .. 100%) and measures test AUC, on
exactly the train/test splits of cli.analyze_combined. If AUC climbs with
training size, more data (e.g. APPS) should help; if it is flat, the problem
text just does not say whether the 1.5B will fail.

The hidden-state probe is trained on the same subsets for reference. To keep
the run short its layer and C are chosen once per split, on the FULL training
set, and reused for the smaller subsets (a small advantage to the probe at
small sizes; the learned routers pick their C on each subset).

Subsets are nested (each one contains the smaller ones) and drawn at random
from pool-train + the extra original-MBPP problems, separately per split.

Reported per router and size: mean test AUC over splits and the 10th-90th
percentile across splits; plus the AUC gained per DOUBLING of training data
(slope of AUC on log2 n, fitted per split) with its 2.5-97.5 percentile range
over splits.

Usage:
    PYTHONPATH=src python -m router.cli.learning_curve
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from router.cli.analyze_combined import _fit_probe, _lr, add_pool_args, load_pool, split_indices
from router.risk.learned_router import fit_lr_router, sw_ranking

ROUTERS = ["probe", "hybrid_det", "hybrid_fail", "routellm_sw"]
LABELS = {
    "probe": "Hidden-state probe",
    "hybrid_det": "Hybrid LLM-style (label large-only)",
    "hybrid_fail": "Prompt emb., label small-fails",
    "routellm_sw": "RouteLLM SW ranking",
}


def _auc(y, s) -> float:
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def doubling_slope(n: np.ndarray, auc: np.ndarray) -> float:
    """AUC gained per doubling of training data: least-squares slope of AUC on log2(n)."""
    x = np.log2(np.asarray(n, float))
    a = np.asarray(auc, float)
    ok = ~np.isnan(a)
    return float(np.polyfit(x[ok], a[ok], 1)[0])


def one_split(pool: dict, seed: int, fractions) -> dict:
    """{router: {"n": [...], "auc": [...], "auc_large_only": [...]}} on this split's test set."""
    L = pool["learned"]
    tr, _, te = split_indices(seed, pool["bench"], pool["y"])
    s_ok, l_ok = pool["s_ok"], pool["l_ok"]
    y_te, gain_te = pool["y"][te], (~s_ok & l_ok)[te]

    # training rows: pool-train first, then the extra problems (same order in every array)
    E_all = np.concatenate([L["E"][tr], L["extra_E"]])
    H_all = np.concatenate([pool["H"][tr], pool["extra_H"]])
    s_all = np.concatenate([s_ok[tr], L["extra_s_ok"]])
    l_all = np.concatenate([l_ok[tr], L["extra_l_ok"]])
    assert np.array_equal(~s_all, np.concatenate([pool["y"][tr], pool["extra_y"]])), \
        "probe and learned-router extra problems are not the same set"

    j, C_probe, _ = _fit_probe(H_all, ~s_all, pool["layers"], seed)
    order = np.random.default_rng(1000 + seed).permutation(len(s_all))

    out = {r: {"n": [], "auc": [], "auc_large_only": []} for r in ROUTERS}
    for f in fractions:
        sub = order[: max(20, int(round(f * len(order))))]
        E, H, s, l = E_all[sub], H_all[sub], s_all[sub], l_all[sub]
        scores = {
            "probe": _lr(C_probe).fit(H[:, j], ~s).predict_proba(pool["H"][te, j])[:, 1],
            "hybrid_det": fit_lr_router(E, ~s & l, seed)[0].predict_proba(L["E"][te])[:, 1],
            "hybrid_fail": fit_lr_router(E, ~s, seed)[0].predict_proba(L["E"][te])[:, 1],
            "routellm_sw": sw_ranking(E, s, l, L["E"][te]),
        }
        for r, sc in scores.items():
            out[r]["n"].append(len(sub))
            out[r]["auc"].append(_auc(y_te, sc))
            out[r]["auc_large_only"].append(_auc(gain_te, sc))
    return out


def summarize(runs: list[dict], fractions) -> dict:
    summ = {}
    for r in ROUTERS:
        auc = np.array([run[r]["auc"] for run in runs])            # [splits, sizes]
        n = np.array([run[r]["n"] for run in runs]).mean(axis=0)
        slopes = np.array([doubling_slope(run[r]["n"], run[r]["auc"]) for run in runs])
        summ[r] = {
            "fractions": list(fractions),
            "n_train": n.tolist(),
            "auc_mean": np.nanmean(auc, axis=0).tolist(),
            "auc_p10": np.nanpercentile(auc, 10, axis=0).tolist(),
            "auc_p90": np.nanpercentile(auc, 90, axis=0).tolist(),
            "auc_large_only_mean": np.nanmean(
                np.array([run[r]["auc_large_only"] for run in runs]), axis=0).tolist(),
            "gain_per_doubling": {"mean": float(slopes.mean()),
                                  "lo": float(np.percentile(slopes, 2.5)),
                                  "hi": float(np.percentile(slopes, 97.5))},
        }
    return summ


def plot(path: Path, summ: dict, seeds: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"probe": "#2a78d6", "hybrid_det": "#9b4dca", "hybrid_fail": "#c78ae6", "routellm_sw": "#d4a017"}
    ink, ink2, muted, grid, axis, surface = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
    with plt.rc_context({"font.family": ["Arial", "DejaVu Sans"], "font.size": 10}):
        fig, ax = plt.subplots(figsize=(7.5, 5), facecolor=surface)
        ax.set_facecolor(surface)
        for r in ROUTERS:
            s = summ[r]
            ax.fill_between(s["n_train"], s["auc_p10"], s["auc_p90"], color=colors[r], alpha=0.12, lw=0)
            g = s["gain_per_doubling"]
            ax.plot(s["n_train"], s["auc_mean"], "o-", color=colors[r], lw=2, ms=4,
                    label=f"{LABELS[r]}  ({g['mean']:+.3f} per doubling)")
        ax.axhline(0.5, color=muted, lw=1, ls="--")
        ax.annotate("chance", (ax.get_xlim()[0], 0.5), xytext=(4, 3), textcoords="offset points",
                    fontsize=8.5, color=muted)
        ax.set_xscale("log", base=2)
        ax.set_xticks(summ["probe"]["n_train"])
        ax.set_xticklabels([f"{n:.0f}" for n in summ["probe"]["n_train"]])
        ax.grid(color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(axis)
        ax.tick_params(colors=axis, labelcolor=muted)
        ax.set_xlabel("Training problems (log scale)", color=ink2)
        ax.set_ylabel("Test AUC (predicting a 1.5B failure)", color=ink2)
        ax.set_title(f"Does more training data help? Mean over {seeds} splits; band = 10th-90th percentile",
                     color=ink, loc="left", fontsize=10.5)
        ax.legend(frameon=False, loc="upper left", fontsize=8.5, labelcolor=ink2)
        fig.tight_layout()
        fig.savefig(path, dpi=150, facecolor=surface)
        plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_pool_args(ap)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--fractions", default="0.1,0.25,0.5,0.75,1.0",
                    help="comma-separated shares of the training set")
    ap.add_argument("--checks-cache", default="data/results/analysis_combined/example_checks.jsonl",
                    help="example-check results, shared with cli.analyze_combined")
    ap.add_argument("--out-dir", default="data/results/analysis_learning_curve")
    args = ap.parse_args(argv)
    fractions = [float(f) for f in args.fractions.split(",")]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    pool = load_pool(args, Path(args.checks_cache))
    if pool["learned"] is None:
        raise SystemExit("learning curve needs the learned routers' embeddings (do not pass --no-learned)")

    runs = []
    for seed in range(args.seeds):
        runs.append(one_split(pool, seed, fractions))
        msg = " | ".join(f"{r} {runs[-1][r]['auc'][0]:.3f}->{runs[-1][r]['auc'][-1]:.3f}" for r in ROUTERS)
        print(f"  seed {seed:2d}: test AUC smallest->full subset: {msg}", flush=True)

    summ = summarize(runs, fractions)
    (out / "learning_curve.json").write_text(json.dumps({"seeds": args.seeds, "summary": summ,
                                                         "per_split": runs}, indent=2))
    plot(out / "learning_curve.png", summ, args.seeds)

    print(f"\n== test AUC by training size (mean over {args.seeds} splits) ==")
    sizes = summ["probe"]["n_train"]
    print(f"  {'router':14s} " + " ".join(f"{f'n={n:.0f}':>8s}" for n in sizes)
          + f" {'AUC per doubling [95% range]':>32s}")
    for r in ROUTERS:
        g = summ[r]["gain_per_doubling"]
        print(f"  {r:14s} " + " ".join(f"{a:8.3f}" for a in summ[r]["auc_mean"])
              + f"     {g['mean']:+.3f} [{g['lo']:+.3f}, {g['hi']:+.3f}]")
    print(f"\nwrote {out}/learning_curve.json, learning_curve.png")


if __name__ == "__main__":
    main()
