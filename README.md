# Risk-Aware Model Routing — Implementation Notes

This document describes the **code in this repository**, not just the research
proposal. It exists so that someone with no prior context
can understand what has been built, how the pieces fit together, what is real
vs. synthetic, and what remains to be done. It assumes the reader has access
to the research proposal text separately (title: "Risk-Aware Model Routing",
authors Akhilesh Puranam, Aadesh Kabra, Harshil Agarwal) but will summarize the
relevant parts inline so this stands alone.

See `MIDTERM_REPORT.md` for the course-facing deliverable (problem/scope,
related work, preliminary evidence, evaluation plan/milestones, written
against the midterm rubric) -- this document is the deeper implementation
reference it's built on. For a one-command reproduction, run
`bash scripts/run_demo.sh` -- see MIDTERM_REPORT.md §0 for what it does
and why, and §4 below for the CLIs it chains together.

**After the midterm:** see `POST_MIDTERM_PROGRESS.md` for the response to the
midterm feedback -- the failure taxonomy, the docstring-example cascade, MBPP+
support and results, the learned-router baselines and curves, APPS, and next
steps. The taxonomy's groups and categories are summarized in §10 below.

**Benchmarks supported now:** `humaneval`, `mbpp`, `mbpp_plus` (function
calls checked by asserts) and `apps` (whole programs on stdin/stdout, 2,581
validated introductory/interview problems; see §3.1, §3.4 and
`POST_MIDTERM_PROGRESS.md` §7).

## 1. The research idea, in one paragraph

Route each coding request to either a small (cheap) or large (expensive) code
model. Most requests should stay on the small model; only route to the large
model when the small model is predicted to fail. Do this with (a) a predicted
task group (arrays/strings, dynamic programming, graphs/trees, math/greedy,
other), (b) a per-group calibrated risk threshold rather than one global
threshold (because failure modes differ by topic), and (c) awareness of the
large model's current GPU queue, so "optional" escalations (risk below
threshold but still worth it) are allowed when the GPU is idle and suppressed
when it's busy. The research questions are about whether this controls
worst-group failure rate and GPU load better than simpler baselines, while
using less large-model GPU time than always escalating.

## 2. Repository layout

```
CMSC848N/
├── pyproject.toml              # package "risk-aware-router", deps below
├── .venv/                      # local dev venv (Python 3.14, this machine only)
├── configs/                    # YAML configs for cli.run_baseline
│   ├── smoke_test.yaml         # mock backend, 5 problems, zero GPU needed
│   ├── models.example.yaml     # template for real vLLM endpoints
│   ├── zaratan_small.yaml      # one model, localhost:8000 (sequential Slurm run)
│   └── zaratan_large.yaml      # other model, same port, run after small's server stops
├── scripts/zaratan/            # Slurm/HPC deployment scripts (see §7)
│   ├── setup_login_node.sh
│   ├── run_baseline.slurm      # 1 GPU, sequential small→large (baseline labeling)
│   └── serve_both_models.slurm # 2 GPUs concurrent (for LATER live-routing work, not yet wired up)
├── data/
│   ├── raw/                    # downloaded HumanEval.jsonl.gz, CodeContests parquet (gitignored)
│   ├── cache/                  # trained model artifacts (.joblib), reports (gitignored)
│   └── results/                # RunRecord jsonl outputs, experiment reports (gitignored)
├── src/router/                 # the package (see §3 for the module map)
└── tests/                      # 91 tests, all passing, see §6
```

Nothing here is a git repository yet (no `git init` has been run); this is
plain files on disk at `/Users/akhil/CMSC848N`.

## 3. Module map and data flow

The package is `router`, importable as `from router.X import Y` (installed
editable: `pip install -e .`). Rough pipeline order:

```
data (Problem/HumanEval, CodeContests+tags)
   │
   ├─► generation (prompt building, code extraction from model text)
   │        │
   │        ▼
   │     models (ModelClient: OpenAICompatibleClient or MockModelClient)
   │        │
   │        ▼
   │     execution (sandbox: subprocess+rlimits+timeout; scorer: pass/fail)
   │        │
   │        ▼
   │     storage (RunRecord jsonl schema + read/write)
   │
   ├─► classification (GroupClassifier: text -> task group)
   ├─► risk (RiskPredictor: text+group -> P(small model fails))
   ├─► calibration (per-group / global risk thresholds, CRC-style)
   ├─► routing (RiskAwareRouter combines the three above; load_aware.py
   │            layers the GPU-queue-based optional-escalation rule on top)
   ├─► simulation (traffic.py generates arrival times; engine.py is a
   │               discrete-event priority-queue simulation of the large
   │               model's GPU)
   └─► evaluation (dataset.py joins RunRecords into EvalItems; baselines.py
                    defines the 6 comparison policies; metrics.py computes
                    every metric the proposal asks for)

cli/ wires these into 5 runnable scripts (see §5).
```

### 3.1 `data/`
- `types.py`: `Problem` dataclass (task_id, prompt, canonical_solution, test,
  entry_point, tags).
- `humaneval.py`: downloads+caches the official 164-problem HumanEval set from
  `github.com/openai/human-eval` (gzipped jsonl). The benchmark itself has no
  topic tags, but `load_humaneval(with_groups=True)` attaches reference
  group labels from `data/labels/humaneval_groups.json` -- a one-rater LLM
  labeling pass over all 164 problems (see that file's `_meta` for the
  disclosed methodology and its single-rater limitation). These exist
  specifically to give the group classifier a real out-of-domain test set;
  see §3.1's CodeContests note and the MIDTERM_REPORT.md preliminary-evidence
  section for what that revealed (large accuracy drop vs. in-domain).
- `code_contests.py` + `groups.py`: loads DeepMind's **CodeContests** dataset
  from Hugging Face (`deepmind/code_contests`), **test+valid splits only**
  (165+117=282 rows, ~115MB) — not the full 39-shard train split (~7-8GB),
  which was judged too large for this dev machine but is a drop-in extension
  later (see `code_contests.py`'s `_SPLIT_FILES` dict). This dataset is used
  **only** to train the task-group classifier (it has real Codeforces tags,
  `cf_tags`, e.g. `["dp", "graphs", "greedy", ...]`) — it is NOT run through
  the execution harness, because CodeContests problems are stdin/stdout
  competitive-programming tasks, a different test format from HumanEval's
  `check(candidate)` function-call tests.
  - `groups.py` maps raw `cf_tags` onto 5 coarse groups via `GROUP_TAG_MAP`
    and a `PRIORITY` list (dynamic_programming > graphs_trees > math_greedy >
    arrays_strings > other — first matching bucket wins when a problem has
    multiple tags). `merge_rare_groups()` relabels under-populated groups as
    "other".
  - **Why CodeContests and not LiveCodeBench**: LiveCodeBench
    (`livecodebench/code_generation_lite` on HF) was checked first since the
    proposal mentions it, but its schema only has `difficulty` and `platform`
    — no topic tags at all. CodeContests' `cf_tags` field is the real source
    of algorithmic-category labels.
- `apps.py` (post-midterm): **APPS** (Hendrycks et al., 2021). Two steps:
  `cli.prepare_apps` reads the raw Hugging Face files in `data/cache/apps/`,
  keeps introductory/interview stdin/stdout problems with at least 5 tests,
  checks that a reference solution passes all of them (193 problems fail
  this and are dropped), and writes `apps_prepared.jsonl` (2,581 problems);
  `load_apps` reads that file. The difficulty level is the problem's tag.
  `parse_samples` pulls the statement's sample input/output pairs, which the
  example check runs.

### 3.2 `generation/`
- `prompting.py`: wraps a `Problem.prompt` in an instruction asking the model
  to return a **complete** function (not a raw continuation) inside a
  ```python fenced block — this targets instruct/chat models, not
  completion-style models.
- `extraction.py`: regex-based code-block extraction (fenced python block →
  any fenced block → raw text fallback).

### 3.3 `models/`
- `base.py`: `ModelClient` ABC, `GenerationResult` dataclass (text, latency_s,
  token counts, optional `error` so failures don't crash a benchmark run).
- `openai_compatible.py`: `OpenAICompatibleClient` — plain `requests` POST to
  `{base_url}/chat/completions`. This is the client to use against a real
  model, because **vLLM's `vllm serve` exposes exactly this OpenAI-compatible
  API** — pointing at a real GPU server is just a `base_url` change, no code
  changes.
- `mock.py`: `MockModelClient` — no network/GPU needed. Default responder
  always returns a stub that fails every test (exercises the full pipeline
  deterministically); accepts a custom `responder: Callable[[str], str]` for
  tests that need specific pass/fail behavior.

### 3.4 `execution/`
- `sandbox.py`: `run_python_snippet()` runs untrusted candidate code as its
  **own subprocess** (`python -I`, isolated mode) in a temp directory, under
  a wall-clock timeout, with best-effort POSIX rlimits (CPU time, address
  space, process count, no core dumps — each applied independently so an
  unsupported rlimit on some platform, e.g. `RLIMIT_AS` on macOS, doesn't
  crash the run). Explicitly documented as a **research-grade sandbox**, not
  a hard security boundary (no network/filesystem namespace isolation) —
  matches the safety level of the reference HumanEval/EvalPlus harnesses.
- `scorer.py`: `score_candidate()` concatenates the problem's `prompt`
  (for its imports and helper functions -- 23 HumanEval prompts have
  imports and 4 define helpers the solution calls) + candidate code + the
  problem's `test` field + `check(entry_point)` call (official HumanEval
  protocol), runs it through the sandbox, returns pass/fail + a reason string
  (`"ok"`, `"timeout"`, `"runtime error"`, `"empty candidate"`). For APPS
  it instead runs the program once per hidden test with that test's input on
  stdin (`stdio.py`: 4 s per test, stops at the first failure, outputs
  compared after trimming whitespace with a float tolerance) and adds the
  reason `"wrong answer"`.

### 3.5 `storage/`
- `records.py`: `RunRecord` dataclass — one row per (problem, model) with
  everything the proposal's "Collected information" section asks for:
  task_id, tags, model_name/id, prompt text, raw response, extracted code,
  passed, score_reason, latency_s, token counts, timestamp, plus a
  `gpu_util_pct` placeholder field (stays `None` until real GPU telemetry is
  wired in) and an `extra: dict` escape hatch for future fields without a
  schema migration. `append_record`/`read_records` do JSONL I/O.

### 3.6 `classification/`
- `group_classifier.py`: `GroupClassifier` = sklearn `Pipeline(TfidfVectorizer
  (ngram_range=(1,2)), LogisticRegression(class_weight="balanced"))`. Methods:
  `.fit`, `.predict`, `.predict_proba` (returns `dict[group, prob]` per item),
  `.evaluate` (accuracy + macro-F1 + sklearn classification report), `.save`/
  `.load` (joblib).

### 3.7 `risk/`
- `risk_predictor.py`: `RiskPredictor` = sklearn `Pipeline(ColumnTransformer
  ([TfidfVectorizer on text, OneHotEncoder on group]), LogisticRegression
  (class_weight="balanced"))`. Predicts P(small model fails). Target label is
  always `not RunRecord.passed` for `model_name == "small"` — i.e. the
  *executable test* outcome, per the proposal's explicit instruction, never a
  subjective difficulty rating. `.evaluate()` reports AUC (None if the
  evaluation set is single-class), log-loss, Brier score, base fail rate.

### 3.8 `calibration/`
- `thresholds.py`: implements a threshold search **inspired by** Conformal
  Risk Control's finite-sample correction -- **not a proven CRC guarantee**,
  which is a correction from an earlier draft: standard CRC
  ([arxiv.org/abs/2208.02814](https://arxiv.org/abs/2208.02814)) proves its
  bound for a monotone loss in the threshold; "failure rate among whatever's
  currently kept on the small model" is not obviously monotone here, and we
  haven't proven it is. Routing rule is "escalate if risk > tau"; we want the
  **largest** tau (fewest escalations) such that the finite-sample-corrected
  failure rate among calibration points kept on the small model is still ≤
  target. The correction itself is the standard CRC one regardless: sort
  calibration points by risk ascending, and for the prefix of size k with
  `cum_fail` failures, the corrected risk is `(cum_fail + 1) / (k + 1)` (not
  the raw empirical rate -- conservative for small k). **Important documented
  edge case**: for a strict target and/or small calibration set, *no*
  threshold may satisfy the bound (even k=1's best case is risk 0.5) — the
  function correctly returns `-inf` ("escalate everything for this group"),
  not a falsely confident threshold. `calibrate_group_thresholds()` falls
  back to the pooled global threshold for any group with fewer than
  `min_calib_size` examples. `broadcast_threshold()` turns one global tau
  into a `{group: tau}` dict so the router doesn't need to know whether it's
  running the group-specific or global-threshold baseline.
  **Also important**: this threshold only ever bounds the failure rate among
  items *kept on the small model* -- it says nothing about items that get
  escalated (the large model can fail too). An earlier draft's reported
  metrics conflated these two quantities; `evaluation/metrics.py` now keeps
  them as separate fields (`small_retained_failure_rate` vs.
  `final_outcome_failure_rate`) for exactly this reason.

### 3.9 `routing/`
- `router.py`: `RiskAwareRouter.decide(text, ground_truth_group=None)` →
  `RoutingDecision(group, group_source, risk, threshold, escalate)`. If
  `ground_truth_group` is given, the classifier is bypassed (this is the
  "benchmark's actual tag" ablation path from proposal Step 1); otherwise the
  classifier predicts it (the "classifier's predicted tag" path, which is
  what inference time actually looks like — the router only ever sees a
  problem statement for real traffic). `decide_batch()` is the vectorized
  form used internally.
- `load_aware.py`: the Step-4 GPU-queue-based admission rule.
  `decide_with_load_awareness(escalate_required, risk, queue: QueueState,
  target_depth)`: required escalations (`risk > tau`) always go through;
  otherwise an **optional** escalation is allowed only if
  `queue.depth < target_depth` (the q* from the proposal). `QueueState` is a
  thin mutable counter shared with the simulation engine so the policy logic
  and the engine agree on one definition of "queue depth."
  `rank_optional_candidates()` is a standalone sort-by-risk helper (the
  engine implements the same idea directly via its heap key, see below).

### 3.10 `simulation/`
- `traffic.py`: `generate_arrival_times(TrafficConfig)` — Poisson arrivals for
  `"low"`/`"normal"` patterns (configurable rate), and for `"bursty"`, a
  rate that alternates between a base rate and a short high-rate window on a
  fixed period (`bursty_period_s`, `bursty_burst_duration_s`).
- `engine.py`: `run_simulation(requests: list[SimRequest], concurrency,
  target_depth)` — a **discrete-event simulation** of the large model as a
  `concurrency`-server priority queue. Algorithm: a `heapq` of
  (arrival|departure) events; on arrival, the router's required-escalate
  decision + current queue depth decide escalate/no-escalate (via
  `decide_with_load_awareness`); escalated requests join a **priority** wait
  heap keyed `(priority_rank, secondary_key, seq)` where `priority_rank` is 0
  for required / 1 for optional (required always pops first — **non-
  preemptive**: an already-in-service optional request is not interrupted),
  and `secondary_key` is `arrival_time` for required (FCFS) but `-risk` for
  optional (so among waiting optional requests, the **highest risk goes
  first**, per the proposal's explicit instruction — this was a bug I caught
  and fixed mid-build; the first version only did FCFS within the optional
  tier). On departure, the freed server pulls the next waiting request.
  Non-escalated requests resolve instantly using the small model's recorded
  latency/pass-fail (no queueing modeled for the small model — only the large
  model's GPU is the queueing resource of interest here).
  `SimMetrics` reports GPU utilization (busy-time / **last-event time**, not
  last-arrival time — tail latency after the last arrival still counts as
  busy), throughput, avg/p95 queue depth, p50/p95 end-to-end latency.
  This was verified against hand-computed exact wait/latency values for a
  3-request priority-jump scenario and a risk-ordering scenario (see
  `tests/test_engine.py`) before being trusted.
  **All of these are modeled/simulated, not measured hardware telemetry**:
  `concurrency` is a simple server-slot count, not real vLLM batching
  behavior, and the per-request latencies it replays were measured from
  *sequential* generation calls, not under real concurrent GPU load. Report
  these as "simulated GPU utilization," never as measured utilization, until
  validated against an actual concurrent-serving deployment -- spelled out
  at the top of `engine.py` now, since an earlier draft's README didn't say
  this sharply enough.

### 3.11 `evaluation/`
- `dataset.py`: `build_eval_items(problems, records)` joins a `RunRecord`
  jsonl file with the original `Problem` list into `EvalItem`s (one per
  problem with **both** small and large results; problems missing either are
  skipped). `true_group` is `assign_group(problem.tags)` when tags exist,
  else `None`. `split_eval_items_3way()` is a deterministic
  train/calibration/test split (same seed+fractions passed to all three
  CLIs: `train_risk_predictor` fits only on train, `calibrate_thresholds`
  calibrates only on calibration, `run_experiment` evaluates only on test —
  **this was a bug in an earlier version**: it only split train/calibration
  and had `run_experiment` reuse the calibration split for final evaluation,
  making "did we hit the target risk?" circular, since thresholds are
  chosen to make exactly that data look good. `split_eval_items()` (2-way)
  still exists for callers that only need that). Both `split_eval_items_3way`
  and the CLIs now also save/verify exact task_id membership across
  invocations (`split_fingerprint`/`validate_split_fingerprint`) -- matching
  `--seed`/fraction flags alone was a convention enforced by nothing, so a
  mismatch now raises instead of silently producing an inconsistent split.
  `resolve_groups(items, group_classifier, force_predicted=False)` picks
  `true_group` when present and `force_predicted` is False, else asks the
  classifier. **`force_predicted=True` matters**: once every HumanEval item
  has a reference label, the default behavior never exercises the
  classifier-prediction path at all for them -- `cli.run_experiment` runs
  BOTH arms explicitly (reference labels and forced predictions) specifically
  so the "classifier predicted tag" path from proposal Step 1 doesn't get
  silently skipped.
- `failure_analysis.py`: `find_failure_examples()` pulls concrete,
  deduplicated examples of two distinct failure modes: **missed escalations**
  (stayed on the small model, which then failed — the router's fault) and
  **double failures** (escalated, and the large model failed too — not the
  router's fault, no policy fixes these). Kept separate deliberately so
  reported failures aren't misattributed to routing quality when they're
  really the large model's own residual error rate.
- `baselines.py`: `build_baselines(global_tau, group_thresholds, ...)` returns
  the 6 named `BaselineSpec`s from the proposal: `always_small`,
  `always_large`, `random`, `global_threshold`, `group_threshold`,
  `group_threshold_load_aware`. The first five set `target_depth=0` (no
  optional/load-aware slack at all — a pure required-escalation policy); only
  the last uses a real `target_depth`. `align_to_arrivals()` maps simulated
  arrival slots to dataset items (samples with replacement when there are
  more simulated arrivals than distinct problems, which is normal — a traffic
  run is usually much longer than the benchmark is wide). `run_baseline()`
  builds the `SimRequest` list and calls the engine.
- `metrics.py`: `compute_metrics()` returns `ComparisonMetrics`: overall pass
  rate + delta vs. always-large; % routed to large; missed escalations
  (stayed small, would have failed); unnecessary escalations (escalated,
  small would have passed anyway); the system metrics straight from
  `SimMetrics` (GPU utilization, throughput, queue depth, latency
  percentiles); and, **as two deliberately separate fields** (an earlier
  version conflated these, which is wrong -- see below):
  `small_retained_failure_rate` per group (failure rate ONLY among items
  this policy kept on the small model -- the quantity the calibrated
  threshold actually bounds; `None` for a group with zero retained items,
  e.g. `always_large` everywhere) and `final_outcome_failure_rate` per group
  (the realized end-to-end quality, mixing in large-model failures for
  anything escalated -- NOT the calibrated quantity). Each has its own
  worst-group max.

## 4. CLIs (`src/router/cli/`)

Run as `python -m router.cli.<name> --help` from the repo root with the venv
active (`PYTHONPATH=src` is set automatically via `pyproject.toml`'s
`[tool.pytest.ini_options]` for tests; for direct CLI runs either
`pip install -e .` once, or export `PYTHONPATH=src`).

0. **`generate_demo_data`** — the only non-real-pipeline CLI here: produces
   synthetic small/large `RunRecord`s via `MockModelClient` for
   `scripts/run_demo.sh`'s one-command local demo (no GPU). Not used by
   any real run -- `run_baseline` (below) is the one that talks to actual
   model servers.
1. **`run_baseline`** — generate+score every problem for every configured
   model, write `RunRecord`s to a JSONL file. Config-driven (YAML, see
   `configs/`). This is proposal Future-Plan steps 1-2. `--benchmark`
   overrides the config's benchmark (e.g. `apps`); an interrupted run
   resumes and retries failed model calls when rerun.
   - **`prepare_apps`** (post-midterm) — one-time APPS preparation, see §3.1.
2. **`train_group_classifier`** — trains `GroupClassifier` on CodeContests,
   reports held-out (in-domain, CodeContests test split) accuracy/macro-F1,
   saves the model + a JSON report.
3. **`eval_group_classifier_cross_domain`** — evaluates that same trained
   classifier against an **independent out-of-domain test set**: all 164
   HumanEval problems, using the reference labels in
   `data/labels/humaneval_groups.json`. This is a REAL result (not synthetic
   -- see §7 and MIDTERM_REPORT.md §3.1): accuracy drops to 26.2%/0.167
   macro-F1 out-of-domain, which is BELOW the 57.3% majority-class baseline
   (always predicting the most common label) that this CLI also computes
   and prints alongside a full confusion matrix -- the classifier isn't
   just "worse out-of-domain," it's worse than guessing the same label every
   time. We have NOT established *why* (vocabulary mismatch between
   CodeContests prose and HumanEval docstrings is one plausible explanation,
   not a proven one -- label quality and class imbalance are others).
4. **`train_risk_predictor`** — joins a `run_baseline` output with HumanEval
   problems (now loaded `with_groups=True`, so items with a reference
   label use it instead of the classifier unless `force_predicted=True`),
   does a 3-way train/calibration/test split, trains `RiskPredictor` **on
   train only**, reports AUC/log-loss/Brier on the calibration split, saves
   the model along with its exact train/calib/test task_id fingerprint.
5. **`calibrate_thresholds`** — loads the risk predictor + (optional) group
   classifier, **verifies its own split's task_ids match the risk
   predictor's recorded fingerprint** (raises if `--seed`/fraction flags
   drifted between invocations), computes global and per-group thresholds
   **on the calibration partition only**, saves `thresholds.json` with its
   own fingerprint for `run_experiment` to check against.
6. **`run_experiment`** — the full comparison: verifies its test split
   matches the fingerprint recorded in `thresholds.json`, then for each of
   low/normal/bursty traffic, runs all 6 baselines through the simulation
   engine on the **test partition only**, TWICE -- once using each item's
   reference label (when it has one) and once FORCING the classifier's
   prediction for every item (proposal Step 1's other ablation arm; an
   earlier version silently always preferred reference labels once they
   existed for every HumanEval item, which meant the classifier-prediction
   path was never actually exercised once labels were added). Prints +
   saves the full `ComparisonMetrics` table for both arms, a summary of how
   much the two arms' group assignments disagree and what that does to
   `group_threshold_load_aware`'s metrics, and concrete failure examples
   (missed escalations, double failures, and -- counted separately from
   double failures -- harmful escalations, where the small model would
   have passed but escalating got a wrong answer anyway) for one
   policy/pattern combination.

**On the train/calibration/test split**: an earlier version of this pipeline
only split train/calibration and had `run_experiment` evaluate on that same
calibration split, which is circular -- "did we hit the target risk?"
measured on the exact data used to pick the thresholds isn't independent
evidence. All three of steps 4-6 now take matching `--calib-fraction`/
`--test-fraction`/`--seed` so they agree on one
3-way partition (`evaluation.dataset.split_eval_items_3way`), and each CLI
now also saves/verifies the EXACT task_id membership of its split
(`split_fingerprint`/`validate_split_fingerprint`) rather than relying on
flags matching by convention -- a real mismatch (wrong seed, different
`--records` file) now raises a clear error instead of silently producing
an inconsistent split.

### 4.1 What's been run for real vs. what's still pipeline validation

**Real** (see MIDTERM_REPORT.md §3.1 for the full writeup): step 2's
in-domain CodeContests classifier accuracy (63.4%/0.397 macro-F1) and step
3's out-of-domain HumanEval cross-domain accuracy (26.2%/0.167 macro-F1) are
both real measurements on real data -- no GPU needed, since group
classification only needs problem text, not model generations.

**Pipeline validation only** (steps 1, 4-6): because there's no GPU access
from this dev machine, steps 4-6 were run on **synthetic** small/large model
results over 80 real HumanEval problems using `MockModelClient` with custom
responders (small model correct 45% of the time, large model correct 88% of
the time, i.i.d. per problem — i.e. **no real correlation between problem
text and failure**, so risk-model AUC on this data is ≈0.50/chance by
construction). Building this validation surfaced and fixed several real
bugs beyond the split/metric issues above:

- **Threshold search was wrong under tied risk scores**: deployment keeps
  "risk ≤ τ" as a whole tie group, but the search was validating the bound
  against individual array positions within a tie group. Concretely,
  `risks=[0.1,0.1,0.1]`, `failed=[False,True,True]`, target 0.5 used to
  pick τ=0.1 reporting achievable risk 0.5, when the actually-retained set
  (all three, since all share risk 0.1) has true risk 0.75. Fixed in
  `calibration/thresholds.py` to validate whole tie groups; regression
  tests in `tests/test_thresholds.py`.
- **Queue-depth metrics were snapshot-averaged, not time-weighted**: a
  request held at queue depth 1 for 100 continuous seconds, with only two
  instant event snapshots (depth=1, then depth=0), used to report average
  depth 0.5 -- the correct time-weighted average is 1.0. First fix weighted
  by duration between consecutive depth-changing events, but that was
  STILL incomplete: a leading or trailing idle gap (e.g. a non-escalated
  arrival processed after the queue had already drained) was excluded
  from the duration total entirely. One request occupying the queue from
  t=10-20, then nothing until a non-escalated arrival at t=30, must
  average (1×10+0×20)/30=0.33 over the full 0-30s horizon, not 1.0 over
  just the recorded segment. Fixed in `simulation/engine.py` by tracking
  depth continuously across the whole `[0, sim_end]` horizon with a final
  flush; regression tests in `tests/test_engine.py`.
- **Duplicate RunRecords were silently discarded**: `build_eval_items`
  used to keep only the LAST RunRecord for a (task_id, model) pair,
  dropping earlier ones with no warning if `samples_per_problem > 1` were
  ever used. Now raises by default, with explicit `first`/`last`/
  `majority_vote` policies available (`evaluation/dataset.py`).
- **"Double failure" conflated two different failure modes**: escalating
  and having the large model ALSO fail was one bucket regardless of
  whether the small model would have passed. Split into `double_failures`
  (both models fail -- unavoidable, no policy fixes it) and
  `harmful_escalations` (small would have passed; escalating caused an
  actual correctness regression) in `evaluation/failure_analysis.py`.
- **Group re-bucketing confounded the reference-vs-predicted comparison**:
  `cli.run_experiment` used each arm's own group assignment both for
  routing AND for attributing outcomes to per-group metrics, so
  `always_small` (whose decisions don't depend on group at all) could
  show a DIFFERENT worst-group number between arms purely from relabeling
  identical outcomes -- confirmed directly: its `overall_pass_rate` was
  bit-for-bit identical across arms while its worst-group number still
  moved from ~0.60 to 1.0. Fixed by using one fixed grouping (reference
  labels) for reporting in both arms, varying only which group is used
  for the routing decision itself.

After those fixes, the validation confirmed the 3-way split, the
`small_retained_failure_rate` vs. `final_outcome_failure_rate` distinction,
split-fingerprint verification, the three-way failure-example buckets, the
reference-vs-predicted group comparison, and the 6-baseline ×
3-traffic-pattern comparison all run correctly end-to-end and produce
internally consistent output (e.g. `always_large` → pct_to_large=1.0,
gpu_utilization≈1.0, `small_retained_failure_rate`=n/a since it retains
nothing; `always_small`/`always_large`/`random`/`global_threshold` --
correctly -- report IDENTICAL metrics in both the reference-label and
predicted-label arms, since none of them route by group; only
`group_threshold`/`group_threshold_load_aware` differ between arms, and
only modestly on this dataset (worst-group final failure rate 0.573 vs.
0.589) despite 22/24 test items getting a different group assignment.
**The numbers from steps 4-6 are still not a scientific result** — they
reflect synthetic noise, not real model behavior, until real
Zaratan-served generations
replace `baseline.jsonl`. One more scale caveat: the test partition here is
only 24 distinct problems; the traffic simulation replays those into
hundreds of simulated requests by sampling with replacement, which adds
simulated queueing load, not independent evidence about task quality --
read any per-group number against n=24, not against the reported request
count.

## 5. Zaratan (UMD HPC) deployment (`scripts/zaratan/`)

The user has access to UMD's Zaratan cluster, class allocation
`cmsc848n-class`, A100 GPUs via Slurm. Key constraints from the HPC usage
rules: request the minimum GPU footprint needed; compute nodes have **no
internet access** (all downloads must happen on a login node first and be
cached in scratch); avoid idle GPU sessions; don't use VS Code Remote SSH if
avoidable.

- **`setup_login_node.sh`** (run once, on a login node): creates a venv in
  scratch, installs this package + `vllm`, pre-downloads the HumanEval cache
  and the model weights (so the compute-node job never touches the network).
  Has explicit `TODO`-style placeholders for the actual scratch path and
  module names, since those weren't verified against Zaratan directly — the
  comments tell the user exactly what to confirm (`echo $SCRATCH`, `module
  avail python/cuda`).
- **`run_baseline.slurm`** (1 A100): serves the small model on localhost,
  runs `cli.run_baseline` against it, kills that server, then repeats for the
  large model on the same port. **Deliberately sequential on one GPU** — the
  baseline-labeling step (CLIs 1-2 above) never needs both models running at
  once, so this matches "request the minimum GPU footprint." Set at submit
  time: `BENCHMARK=` (humaneval, mbpp, mbpp_plus, apps), `LIMIT=N` for a
  trial run into its own file, `RESUME=1` to continue a run that hit its
  time limit. For APPS, copy `data/cache/apps/apps_prepared.jsonl` over
  first (it is not in git) and use `--time=10:00:00`.
- **`serve_both_models.slurm`** (2 A100s, one per model via
  `CUDA_VISIBLE_DEVICES`): scaffolded for **later** — live-traffic routing
  experiments genuinely need both models serving concurrently, because a
  routing decision picks small-vs-large per request in real time, and "is the
  large model's GPU queue below target" is only meaningful if that GPU is
  actually live. The script starts both servers, health-checks them, then
  **exits immediately** with a TODO comment, because the live-traffic router
  client (a `cli.run_live_routing` or similar, feeding real-time requests
  through `RiskAwareRouter` + the simulation engine against live model
  servers) does not exist yet — submitting this script before that client
  exists would just idle two shared A100s for no reason.

This GPU-count split (1 for labeling, 2 for live routing) came from a
mid-build correction: the user initially asked "don't we need 2 GPUs by
design?" — the answer is yes, but only for the live-traffic phase, not the
static baseline-labeling phase, which is what's implemented so far.

## 6. Tests

`tests/` has 91 tests, all passing (`python -m pytest -q` from repo root with
venv active). Coverage by module: extraction, sandbox (success/failure/
timeout/exception), scorer, mock-backend end-to-end pipeline, HumanEval
loading (network-skippable), group classifier (fit/predict/evaluate/save-
load round trip on a synthetic separable corpus), risk predictor (same, plus
a check that a synthetic "hard" group gets higher average predicted risk),
threshold calibration (global, the -inf edge cases for no-data and
too-strict-target, group fallback-to-global, per-group target dict support,
**and a regression test reproducing the exact tied-risk-score bug described
in §4.1** -- `[0.1,0.1,0.1]`/`[False,True,True]`/target 0.5 must return
`-inf`, not a falsely confident τ=0.1), router (reference vs predicted
group, threshold enforcement, batch consistency), load-aware queue
primitives, traffic generation (rate scaling, burst density), the
simulation engine (hand-verified priority-jump and risk-ordering scenarios,
metric well-formedness, **and a regression test for the queue-depth
time-weighting bug** -- one request held at depth 1 for 100s must report
avg/p95 depth ≈1.0, not 0.5), dataset joining (**including duplicate-record
handling**: raises by default, `first`/`last`/`majority_vote` policies
tested explicitly), split-fingerprint verification (exact task_id matching,
raises on mismatch), baselines (required-flag correctness per policy,
load-aware vs plain comparison), metrics (pass rate/delta, the
small-retained vs. final-outcome failure-rate distinction including the
`None`-when-nothing-retained case, missed/unnecessary escalation counts,
budget violations, system-metric passthrough), and failure-example
extraction (missed-escalation vs. double-failure vs. **harmful-escalation**
classification -- the latter two were conflated in an earlier version,
descending-risk ordering, dedup by task_id).

## 7. What's real vs. synthetic/mocked right now

| Piece | Status |
|---|---|
| HumanEval loading, prompting, extraction, sandbox, scoring | **Real**, verified against real HumanEval data |
| CodeContests tags → group classifier training | **Real data** (DeepMind CodeContests test+valid splits), but small (282 rows) and only `test`/`valid` splits — in-domain accuracy is modest (63.4%/0.397 macro-F1) because of this, not a bug |
| Group classifier generalization to HumanEval | **Real result, and a concrete negative one**: evaluated against 164 HumanEval problems with reference labels (`cli.eval_group_classifier_cross_domain`), accuracy drops to 26.2%/0.167 macro-F1 -- BELOW the 57.3% majority-class baseline the same CLI computes. Real, not synthetic noise. We have NOT established the cause (vocabulary mismatch between CodeContests prose and HumanEval docstrings is plausible but unproven; label quality and class imbalance are equally plausible). See MIDTERM_REPORT.md §3.1. |
| Reference group labels for HumanEval | **Now exist**: `data/labels/humaneval_groups.json`, all 164 problems, single-rater LLM labeling (disclosed methodology in that file's `_meta`, not independently cross-checked by a second rater or domain expert) — enough to run the real cross-domain classifier test above and to populate `EvalItem.true_group` for the "benchmark tag" arm of `cli.run_experiment`'s reference-vs-predicted comparison, but NOT a certified ground truth. 7 rare-class items (6 dynamic_programming, 1 graphs_trees) specifically need a human spot-check -- see MIDTERM_REPORT.md §3.1 for the list. |
| Small/large model generations | **Synthetic mock** — no GPU has been available from this dev machine. `OpenAICompatibleClient` is written and ready for a real vLLM endpoint but has never been exercised against one |
| Risk predictor, thresholds, experiment comparison, failure examples | **Pipeline verified real** (including the 3-way split and the small-retained/final-outcome metric split), but the underlying pass/fail labels are synthetic-mock, so the numbers themselves are not a scientific result |
| Live-traffic concurrent-GPU routing (serving both models at once, routing real-time requests) | **Not built** — `serve_both_models.slurm` is scaffolded and intentionally stops short of this |

## 8. Setup (reproducing this environment)

```bash
cd /Users/akhil/CMSC848N
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest -q               # should show 91 passed
```

Python 3.14 was used on this dev machine; all dependencies (scikit-learn,
pandas, pyarrow, numpy, joblib) installed cleanly on it, somewhat notably
since 3.14 is very new. `requires-python = ">=3.10"` in `pyproject.toml`, so
older Python should also work, untested.

## 9. Immediate next steps

See MIDTERM_REPORT.md §4 for the dated version of this with resource budget
and risk ranking; summary:

1. Run `scripts/zaratan/setup_login_node.sh` then `run_baseline.slurm` on
   Zaratan with a real small/large model pair (currently placeholder
   `Qwen/Qwen2.5-Coder-1.5B-Instruct` / `-7B-Instruct` in the config YAMLs —
   freely swappable) to replace the synthetic `baseline.jsonl` with real
   generations over the full 164-problem HumanEval set.
2. Re-run `train_risk_predictor` → `calibrate_thresholds` → `run_experiment`
   on that real data to get an actual (not synthetic-noise) result.
3. **Address the group-classifier domain-shift finding from §7/MIDTERM_REPORT.md
   §3.1 directly** — this is now the top validated risk, not a hypothetical
   one: 63.4%→26.2% accuracy dropping out-of-domain means Step 1 (group
   prediction) may be the weakest link once real data is in. Try expanding
   CodeContests training data (more train shards, see `code_contests.py`)
   and/or adding some HumanEval-domain supervision; re-run
   `cli.eval_group_classifier_cross_domain` and check whether it improved.
4. Only after (1)-(3): build the live-traffic client that
   `serve_both_models.slurm` is waiting for, and move to the 2-GPU
   concurrent-serving experiments for proposal Step 4's full "load-aware
   under live traffic" question.

## 10. Failure taxonomy (post-midterm)

Built in response to the midterm feedback's closing ask: what do the
"large-only" problems (small model fails, large model passes) have in
common? The answer decides which failure signal is worth building.

It covers the **31 HumanEval problems that are large-only in both saved
local runs** (`data/results/local_full.jsonl`); the other 10 large-only
problems flip between runs and are kept in `labels.csv` with
`consistent_large_only = no`.

### Groups

| Group | Meaning | Problems (of 31) |
|---|---|---|
| `spec_comprehension` | Misread **what** to do: the bug traces to something the docstring or its examples state. | 20 (65%) |
| `implementation` | Knew what to do, coded it wrong: a careful reader of the docstring could still have written this bug. | 10 (32%) |
| `dependency` | Called something that doesn't exist in scope; executing the code catches it. | 1 (3%) |

An empty fallback group/category `other` also exists for failures that
fit none of these; no problem was assigned to it.

### Categories

| Category | Group | Definition (short) | Problems (of 31) |
|---|---|---|---|
| `ignored_or_misapplied_named_constraint` | spec_comprehension | The main operation is right, but one stated requirement is dropped, swapped or inverted: a qualifier, superlative, filter, tie-break, rounding mode, output type or format (e.g. "largest", "odd", "distinct", "ceiling", "0b" prefix). Inputs that don't exercise it still come out right. | 15 |
| `wrong_input_format_assumption` | spec_comprehension | Assumed a simpler input structure than the docstring shows (fixed delimiter, one kind of separator, only numeric tokens), so parsing breaks on valid inputs. | 3 |
| `task_misunderstanding` | spec_comprehension | Solved a different problem: the main operation or concept is wrong, so the output is wrong on almost every input. | 2 |
| `algorithmic_logic_error` | implementation | Read every requirement correctly but wrote the wrong procedure: wrong formula or count, broken loop/recursion, state not tracked, missing branch. | 9 |
| `edge_case_boundary_failure` | implementation | Correct on typical inputs; fails only on a degenerate input (empty, single element, zero) for lack of a guard. | 1 |
| `missing_dependency` | dependency | Calls a module function never imported, or a helper that doesn't exist (NameError / ImportError). | 1 |

Full definitions and the tie-breaking rules (e.g. "if the bug matches a
requirement the docstring states, prefer a spec_comprehension category")
are in `data/labels/failure_taxonomy/categories.json`. With all 41
large-only problems instead of the 31 consistent ones, spec comprehension
is still 61%.

### What it implies

Spec-comprehension failures break the examples the prompt itself shows, so
running the small model's code on those examples catches them (on
HumanEval: named constraint 12/15, input format 3/3, misunderstanding 2/2).
Implementation bugs mostly pass the visible examples (algorithmic 4/9,
edge case 0/1), so they need a different signal (hidden-state probe,
answer confidence). See `POST_MIDTERM_PROGRESS.md` §4–§5.

### How it was built

`router.cli.categorize_failures`, judge model Claude Sonnet 5:

1. `describe`: the LLM describes each failure in free text (`descriptions.jsonl`).
2. `propose`: it proposes categories from all descriptions.
3. The definitions were **hand-edited** (`categories.json`): sharper
   boundaries between categories, the parent groups, and decision rules.
4. `label`: every problem is re-labelled against the edited definitions (`labels.csv`).

`python -m router.cli.categorize_failures summarize` prints the counts
without calling the LLM.

### Caveats

- Labels come from **one LLM judge pass**; the blind human check has not
  been done yet.
- HumanEval only; MBPP+'s large-only problems are not labelled yet.
- The `predictable_from_prompt` column in `labels.csv` is not evidence: the
  judge saw the bug before answering.
