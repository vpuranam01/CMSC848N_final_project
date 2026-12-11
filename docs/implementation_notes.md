# Implementation notes

Module-by-module reference for `src/router/`. The research question, results and
reproduction steps are in the top-level `README.md`; this file covers how each piece
works, including the midterm pipeline (group classifier, per-group routing, load-aware
escalation, traffic simulator) that was tested and is no longer part of the main results.

## 1. Data flow

```
data (benchmark loaders)
  │
  ├─► generation (prompt templates, code extraction)
  │      ▼
  │   models (OpenAICompatibleClient for vLLM/Ollama, MockModelClient for tests)
  │      ▼
  │   execution (sandboxed subprocess; scorers)
  │      ▼
  │   storage (RunRecord JSONL: one row per problem × model × sample)
  │
  ├─► evaluation (example check, paired bootstrap, dataset joins, metrics)
  ├─► risk (TF-IDF risk predictor, learned-router baselines, prompt embeddings)
  ├─► calibration (the (F+1)/(k+1) threshold rule, global and per group)
  └─► midterm components: classification, routing, simulation, live
```

Every offline analysis reads saved `RunRecord` files, so routers are compared on identical
model answers and differ only in their routing decisions. The live run (`cli/run_live_routing`)
is the exception: it generates answers live, so two policies can get different outcomes on
the same request even when they route it the same way.

## 2. Modules

### `data/`
- `types.py`: `Problem` dataclass (task_id, prompt, canonical_solution, test, entry_point,
  tags, benchmark, timeout_s).
- `humaneval.py`: downloads and caches the 164-problem HumanEval set from
  `github.com/openai/human-eval`. `load_humaneval(with_groups=True)` attaches task-group
  labels from `data/labels/humaneval_groups.json`, a single-rater LLM labelling pass whose
  method is recorded in that file's `_meta`.
- `mbpp.py`: the original MBPP release (960 problems after dropping the few-shot examples
  1–10 and four broken tasks), with group labels in `data/labels/mbpp_groups.json`. Its
  prompts show the asserts that score them, so the example check is not used on it.
- `mbpp_plus.py`, `mbpp_plus_inputs.py`: EvalPlus MBPP+ v0.2.0 (378 problems). The prompt
  shows one example assert; scoring runs the reference and the candidate on every base and
  plus input (~41,000 in total) and compares outputs, following EvalPlus. Data quirks are
  handled explicitly: tuples, sets and complex numbers stored as JSON are converted back per
  task; inputs that violate a task's own contract are skipped; EvalPlus's set-comparison and
  regex special cases are copied; Mbpp/599 gets a 300 s limit. All 378 references pass.
- `apps.py`: APPS (Hendrycks et al., 2021). `cli.prepare_apps` keeps introductory/interview
  stdin/stdout problems with at least 5 tests whose reference solution passes them, and
  writes `apps_prepared.jsonl` (2,581 problems). `parse_samples` extracts the statement's
  sample input/output pairs for the example check.
- `benchmarks.py`: one entry point for every CLI. A benchmark name is `humaneval`, `mbpp`,
  `mbpp_plus`, `apps`, or several joined with `+`.
- `code_contests.py`, `groups.py`: DeepMind CodeContests (test + valid splits, 282 rows),
  used only to train the midterm group classifier. `groups.py` maps Codeforces tags to five
  groups (dynamic programming > graphs/trees > math/greedy > arrays/strings > other).

### `generation/`
- `prompting.py`: one template per benchmark (HumanEval, MBPP, MBPP+, APPS), each asking an
  instruct model for complete code in a fenced block.
- `extraction.py`: takes the fenced Python block (or any fenced block, or the raw text),
  handles an unclosed fence from a truncated answer, and strips the model's own module-level
  test code. `extract_code_for` keeps `if __name__ == "__main__"` blocks for APPS programs.

### `models/`
- `base.py`: `ModelClient` and `GenerationResult` (text, latency, token counts, and an
  `error` field so one failed request does not stop a run).
- `openai_compatible.py`: a `requests` client for `{base_url}/chat/completions`. It served
  every vLLM (Zaratan, Nexus) and Ollama run. Optional per-request `priority` for vLLM's
  priority scheduler.
- `mock.py`: deterministic responses for tests and the demo.

### `execution/`
- `sandbox.py`: runs candidate code as its own `python -I` subprocess in a temporary
  directory, with a wall-clock timeout and best-effort POSIX limits (CPU time, address space,
  process count). A research-grade sandbox, at the safety level of the HumanEval and EvalPlus
  harnesses, not a security boundary.
- `scorer.py`: function-call benchmarks concatenate the prompt (for its imports and helpers),
  the candidate code, the test code and `check(entry_point)`. MBPP is scored without the
  prompt prefix, since its prompt is plain text. Reasons: `ok`, `timeout`, `runtime error`
  (including a failed assertion) and `empty candidate`. APPS answers are scored by `stdio.py`,
  which adds `wrong answer` and `no tests`.
- `stdio.py`: APPS scoring. One process per hidden test with that test's input on stdin,
  4 s per test, stopping at the first failure. Outputs are compared after trimming
  whitespace, with a float tolerance and no word-set fallback.

### `storage/`
- `records.py`: the `RunRecord` schema (task, model, prompt, raw response, extracted code,
  passed, reason, latency, token counts, timestamp, call_error, extra) and JSONL I/O.

### `evaluation/`
- `example_check.py`: parses examples from a prompt (doctests; `f(x) == y`, `->`, `==>` and
  similar inline forms; "For x = ... the output should be ..."; asserts; APPS sample I/O),
  keeps those the reference solution passes, and runs a candidate on them. A problem is
  flagged when any kept example fails or the program crashes.
- `paired.py`: per-problem outcomes averaged over the splits where each problem was tested,
  then a bootstrap over problems (5,000 resamples) for 95% intervals on paired differences.
- `dataset.py`: joins records and problems into evaluation items, makes deterministic
  train/calibration/test splits, and records each split's exact task ids (split
  fingerprints) so separate CLIs can verify they use the same partition.
- `metrics.py`: pass rate, share sent to the large model, missed and unnecessary
  escalations, and, as separate fields, the failure rate among problems kept on the small
  model (the quantity the threshold controls) and the final failure rate including the
  large model's own errors.
- `failure_analysis.py`: example problems for three cases: missed escalations, double
  failures (both models fail) and harmful escalations (the small model would have passed).
- `soft_labels.py`: per-model pass rates from multi-sample runs.

### `risk/`
- `risk_predictor.py`: the midterm TF-IDF predictor. TF-IDF unigrams and bigrams over the
  problem statement plus a one-hot task group, logistic regression with balanced classes,
  predicting whether the small model fails.
- `learned_router.py`: the learned-router baselines. A logistic head on a prompt embedding
  (Hybrid LLM `r_det` style, with either the large-only or the small-fails label), and
  RouteLLM's similarity-weighted ranking (γ = 10).
- `prompt_embeddings.py`: frozen `BAAI/bge-small-en-v1.5` embeddings, cached in
  `data/cache/`. Needs the `ml` extra.

The hidden-state probe is fit in `cli/analyze_combined.py` (`_fit_probe`): a logistic
regression on the 1.5B's last-prompt-token hidden state, with the layer and regularization
chosen by 5-fold cross-validated AUC on the training split.

### `calibration/`
- `thresholds.py`: the threshold rule. Calibration problems are sorted by risk; a candidate
  threshold keeping *k* problems of which *F* fail qualifies if (F+1)/(k+1) ≤ α, and the
  largest qualifying threshold is used. Problems with tied risk are kept or escalated
  together. If none qualifies, the threshold is −∞ (escalate everything); with few
  calibration problems this is expected, because even keeping one failure-free problem
  gives 1/2. `calibrate_group_thresholds` gives each group its own threshold and falls back
  to the global one for groups with fewer than 20 calibration problems. The rule follows
  Conformal Risk Control's finite-sample correction but is not a proven guarantee, because
  the retained failure rate is not monotone in the threshold. It controls only the failure
  rate among problems kept on the small model.

### Midterm components
- `classification/group_classifier.py`: TF-IDF + logistic regression predicting a task
  group from the problem text, trained on CodeContests. In-domain accuracy 63.4% (macro-F1
  0.397); on HumanEval 26.2% (macro-F1 0.167), below the 57.3% majority-class baseline.
- `routing/router.py`: `RiskAwareRouter` combines the group (reference or predicted), the
  TF-IDF risk and the group's threshold into one decision.
- `routing/load_aware.py`: required escalations (risk above threshold) always go to the
  large model; a below-threshold request may be escalated as optional only while the large
  model's queue is shorter than a target depth.
- `simulation/traffic.py`, `simulation/engine.py`: Poisson (low, normal) and bursty arrival
  patterns, and a discrete-event simulation of the large model as a priority queue (required
  before optional; optional ordered by risk; non-preemptive). Queue depth is time-weighted
  over the whole horizon. The replayed latencies were measured one request at a time, and
  with the default concurrency of 1 the simulated tail latencies are far higher than in the
  live run, so simulated system metrics are not realistic.
- `live/`: the live client used by `cli/run_live_routing`. It replays the same arrival
  patterns in wall-clock time against two vLLM servers and records GPU utilization and vLLM's
  queue gauges.
- `evaluation/baselines.py`: the six midterm policies (always small, always large, random,
  global threshold, per-group threshold, per-group threshold + load-aware) on the simulator.

## 3. Command-line tools

All are run as `python -m router.cli.<name>` from the repository root.

| Command | Purpose | Inputs | Outputs |
|---|---|---|---|
| `run_baseline` | Generate and score answers for every configured model | a `configs/*.yaml`; model servers | records JSONL (resumes by default; `--no-resume`) |
| `analyze_combined` | All routers on the HumanEval + MBPP+ pool, 20 splits | committed Zaratan records and signals | `data/results/analysis_combined/` |
| `analyze_cost` | GPU time and compute of every decision from `analyze_combined` | same | `data/results/analysis_cost/` |
| `analyze_ablations` | With-vs-without table for each component | same, plus the live-run report | `data/results/analysis_ablations/` |
| `learning_curve` | AUC vs training-set size | same | `data/results/analysis_learning_curve/` |
| `analyze_apps` | Routers on APPS with per-difficulty thresholds | Zaratan APPS records; `apps_prepared.jsonl`; optional signals | `data/results/analysis_apps_<labels>/` |
| `analyze_extensions` | Missed-rescue calibration (conformal risk control on a monotone loss), answer-confidence cascade, example check without reference validation | same pool as `analyze_combined`; APPS records and `apps_prepared.jsonl` unless `--skip-apps` | `data/results/analysis_extensions/` |
| `eval_example_cascade` | Example check on one records file | records JSONL | stdout, per-answer JSONL |
| `categorize_failures` | Failure taxonomy: `describe`, `propose`, `label` (LLM judge), `summarize` (no LLM) | records, labels | `data/labels/failure_taxonomy*/` |
| `extract_model_signals` | One teacher-forced pass of the 1.5B over prompt + answer: hidden states at layers 7/14/21/28, prompt and answer log-probabilities and entropies | small-model records; GPU | `.npz` |
| `prepare_apps` | Filter APPS and validate reference solutions | `data/cache/apps/test.jsonl` | `data/cache/apps/apps_prepared.jsonl` |
| `rescore_records` | Re-score saved answers with the current harness | records | records (`--in-place` optional) |
| `compute_soft_labels` | Pass rates from multi-sample runs | multi-sample records | stdout / JSON |
| `analyze_routing` | Earlier analysis on HumanEval + original MBPP: TF-IDF and learned routers, signals, α-feasibility simulation | Zaratan records; group classifier | `data/results/analysis*/` |
| `run_live_routing` | Live two-model routing under replayed traffic | two vLLM servers | `data/results/live_<job>/` |
| `run_experiment` | Midterm six-policy comparison in the simulator | records, risk predictor, thresholds | experiment report JSON |
| `train_risk_predictor`, `calibrate_thresholds` | Midterm TF-IDF predictor and per-group thresholds | records | `data/cache/` |
| `train_group_classifier`, `eval_group_classifier_cross_domain` | Midterm group classifier | CodeContests; HumanEval labels | `data/cache/` |
| `generate_demo_data` | Synthetic records for `scripts/run_demo.sh` | — | `data/results/demo_*` |

`scripts/run_pipeline.sh` chains `train_risk_predictor`, `calibrate_thresholds` and
`run_experiment` on real records (it produced `data/results/zaratan_t0_*_experiment_report.json`).
`scripts/run_demo.sh` runs the same pipeline on synthetic data and shows only the mechanics.

## 4. Configurations and scripts

| File | Purpose |
|---|---|
| `configs/zaratan_small.yaml`, `zaratan_large.yaml` | One model each on port 8000, temperature 0, served one after the other on one A100 |
| `configs/zaratan_live.yaml` | Both models at once (ports 8000/8001) for live routing |
| `configs/local_ollama.yaml` | Local Ollama, HumanEval, temperature 0.2 |
| `configs/local_ollama_mbpp_plus.yaml` | Local Ollama, MBPP+ (also used for APPS), temperature 0 |
| `configs/local_ollama_k10.yaml` | 10 samples per problem for soft labels |
| `configs/local_fake_live.yaml` | Live-routing dry run against `scripts/fake_vllm_server.py` |
| `configs/smoke_test.yaml`, `models.example.yaml` | Mock smoke test; template for two vLLM endpoints |
| `scripts/zaratan/setup_login_node.sh` | One-time setup on a login node: venv with `vllm==0.11.2`, model weights, datasets |
| `scripts/zaratan/run_baseline.slurm` | One A100: small model, then large model; `BENCHMARK`, `LIMIT`, `RESUME` |
| `scripts/zaratan/serve_both_models.slurm` | Two A100s: both servers plus `run_live_routing` |
| `scripts/zaratan/lib_vllm.sh`, `check_models.py`, `smoke.slurm`, `import_probe.slurm` | Shared Slurm helpers, offline model check, smoke test, import timing |
| `scripts/nexus/*` | The same jobs on the Nexus cluster; `signals.slurm` runs `extract_model_signals` |
| `scripts/check_benchmark_references.py` | Checks that every reference solution passes its own tests |
| `scripts/taxonomy_agreement.py` | Failure-taxonomy counts, example-check catch rates and human spot-check agreement |
| `scripts/diagnose_failures.py` | Groups failed answers by exception type, to catch harness bugs |

## 5. Engineering checks covered by tests

- Threshold search validates tied risk scores as whole groups.
- Queue depth in the simulator is time-weighted over the full horizon.
- Duplicate records for the same problem and model raise an error unless a policy is given.
- Train, calibration and test splits are recorded by task id and verified across CLIs.
- Missed escalations, double failures and harmful escalations are reported separately.
- The failure rate among kept problems and the final failure rate are separate metrics.

Separately from the test suite, `python scripts/check_benchmark_references.py` checks that
every HumanEval, MBPP and MBPP+ reference solution passes its own tests (1,502 of 1,502), and
`cli.prepare_apps` keeps only APPS problems whose reference solution passes.
