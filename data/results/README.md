# Results index

What each file and directory here is, and which command produced it. The main results
(top-level `README.md` §1–§4) all come from the Zaratan runs: vLLM, bf16 weights,
temperature 0.

## Analysis outputs

| Path | Contents | Produced by |
|---|---|---|
| `analysis_combined/` | Headline results on the 542-problem HumanEval + MBPP+ pool: every router, curves, paired CIs; `example_checks.jsonl` is the example-check cache | `router.cli.analyze_combined` |
| `analysis_cost/` | GPU time and compute of each router's decisions | `router.cli.analyze_cost` |
| `analysis_ablations/` | With-vs-without table for each component | `router.cli.analyze_ablations` |
| `analysis_learning_curve/` | Router AUC vs training-set size | `router.cli.learning_curve` |
| `analysis_apps_no_samples/` | APPS routing with the statement samples removed from the hidden tests; the two JSONL files are caches | `router.cli.analyze_apps` |
| `analysis_extensions/` | Missed-rescue calibration, the answer-confidence cascade, and the example check with all parsed examples instead of reference-validated ones (pool and APPS); the two JSONL files are caches of the unvalidated checks; the report's figures and their averaged curves (`figure*.png`, `figure_curves.json`) | `router.cli.analyze_extensions`, `router.cli.plot_report_figures` |
| `analysis/` | Earlier analysis on HumanEval + original MBPP (1,124 problems, split seed 0): TF-IDF and learned routers, α-feasibility simulation, error kinds | `router.cli.analyze_routing` |
| `analysis_signals/` | The same, with the 1.5B's hidden-state and confidence signals | `router.cli.analyze_routing --signals` |
| `analysis_seeds/` | The same, over split seeds 1–10, with one log per seed; `summary.json` gathers the per-seed numbers | `router.cli.analyze_routing --signals --seed N` |
| `zaratan_t0_he_mbpp_experiment_report.json`, `zaratan_t0_1.5b_7b_experiment_report.json` | Midterm pipeline on the Zaratan answers: six policies × three traffic patterns in the simulator | `scripts/run_pipeline.sh` |
| `zaratan/live_24214246/` | Live routing with both models served at once on 2 A100s | `scripts/zaratan/serve_both_models.slurm` |
| `example_check_local_full.jsonl`, `example_check_mbpp_plus_t0.jsonl` | Per-answer example-check results on the local Ollama runs | `router.cli.eval_example_cascade` |

## Model answers (records) and signals

| Path | Contents |
|---|---|
| `zaratan/zaratan_baseline{,_small,_large}.jsonl` | HumanEval, both models (and each model alone) |
| `zaratan/zaratan_mbpp_baseline{,_small,_large}.jsonl` | Original MBPP (960 problems) |
| `zaratan/zaratan_mbpp_plus_baseline.jsonl` | MBPP+ (378 problems) |
| `zaratan/zaratan_apps_baseline.jsonl` | APPS (2,581 problems) |
| `zaratan_t0_he_mbpp_baseline.jsonl` | HumanEval + original MBPP merged, the input to the analyses above |
| `zaratan_t0_1.5b_7b_baseline.jsonl` | Copy of `zaratan/zaratan_baseline.jsonl` under the pipeline's tag |
| `zaratan/router-baseline-24178457.{out,err}` | Slurm log of the original-MBPP generation job |
| `signals_8659356.npz` | 1.5B hidden states and token statistics, HumanEval + original MBPP |
| `signals_8661426.npz` | The same for MBPP+ |
| `local_full.jsonl` | Local Ollama (4-bit) runs, HumanEval, two runs per model at temperature 0.2 |
| `mbpp_plus_t0.jsonl`, `apps_ollama_t0.jsonl` | Local Ollama runs, MBPP+ and APPS, temperature 0 |

The local Ollama and Zaratan answers disagree on many pass/fail labels, so their numbers
should not be mixed.

## Legacy and smoke-test files

These are kept as a record and are not used by any current result.

| Path | Status |
|---|---|
| `local_experiment_report.json`, `local_experiment_log.txt` | Midterm pipeline on an earlier single-run local HumanEval file that is no longer in the repository; cannot be regenerated with the current code. The log is UTF-16 encoded. |
| `analysis_combined_log.txt` | Console log of an `analyze_combined` run from before the learned-router baselines were added; the current numbers are in `analysis_combined/combined_report.json`. |
| `smoke_test.jsonl`, `apps_smoke_local.jsonl` | Mock-backend and five-problem APPS smoke runs. |
| `analysis/large_only_sample_labels.json` | Hand labels for a 30-problem sample of large-only problems on HumanEval + original MBPP, from before the failure taxonomy. |

## Not committed

`signals_8789484.npz`, the 1.5B signals for APPS, is not in the repository, so the APPS
probe results in `analysis_apps_no_samples/` cannot be regenerated from it.
