# Post-midterm progress

> **Dated working log, last updated 4 Dec 2026.** The current results, method and
> reproduction steps are in `README.md`. Items listed below as open have since been done:
>
> - the APPS router analysis on the Zaratan runs (`router.cli.analyze_apps`; README §4)
> - the blind human spot check of the failure taxonomy (README §3)
> - the ablation table, which shows load-aware escalation and per-group thresholds give no
>   measurable gain (`router.cli.analyze_ablations`; README §2)
>
> The test suite now has 188 tests.

What we have done since the midterm feedback (score 88.4/100), what we found,
and how to reproduce it. Status as of 28 Nov 2026; §6 (learned-router
baseline, curves, confidence intervals, learning curve) added 3 Dec 2026;
§7 (APPS: data preparation and a first local baseline) added 4 Dec 2026.

**Short version:** the failure taxonomy the professor asked for is done. It
pointed to a signal that actually separates failures: run the small model's
code on the example(s) written in the problem's own prompt, and escalate to
the large model if any fail. On MBPP+ (378 problems) this cascade solves
**283 problems while sending 24.9% to the large model, more than
always-large (272)**.

**Learned-router baseline (§6):** RouteLLM- and Hybrid-LLM-style routers,
which read only the problem text, route no better than chance (AUC
0.52–0.57) and do not improve much with 10× more training data. On the
542-problem Zaratan pool the example check matches always-7B (−0.7 points,
95% CI [−3.5, +2.0]) while sending 74.5 points fewer problems to the 7B,
about 32% less GPU time. Still open: dropping load-aware escalation and the α
feasibility write-up.

**APPS (§7):** 2,581 stdin/stdout problems (introductory 436, interview
2,145), every one with a reference solution that passes its own tests, are
prepared and scored. A first baseline with the local Ollama models is done:
the 1.5B solves 6.7%, the 7B 16.9%, a perfect router 18.6%. APPS is far
harder than HumanEval/MBPP+ (81% of problems are failed by both models), so
it needs a different risk measure than "failure rate among kept problems".
Not yet in the router analysis; the Zaratan run is ready to submit.

---

## 1. Feedback, point by point

| Feedback point | Status | Done | Still to do |
|---|---|---|---|
| **Closing ask:** what do the large-only problems have in common? | Done | 6-category taxonomy in 3 groups (§3) | Blind human check of the labels (~1 hour for the team) |
| **(1)** Pick one question; drop load-aware escalation | To discuss | All new work targets risk-calibrated routing | Team decision; then remove load-aware from code and report |
| **(2)** The data can't answer the questions | Partly | Measured the label noise; added MBPP+ (378 problems); built multi-sample / soft-label code; **APPS: 2,581 validated problems with difficulty groups, first local baseline (§7)** | APPS on Zaratan + into the router analysis; decide labelling strategy |
| **(3)** The predictor is the bottleneck | Partly | Docstring-example check: a signal that separates (§4, §5); learning curve shows prompt-only predictors barely improve with more data (§6.5) | α feasibility simulation; a signal for implementation bugs |
| **(4)** The baselines are too weak | Done | Post-generation cascade evaluated on HumanEval and MBPP+; learned routers (RouteLLM / Hybrid LLM style); quality vs large-share and quality vs cost curves; paired 95% CIs (§6) | Optional: fine-tuned DeBERTa router as a robustness row |

---

## 2. Setup used for all numbers below

- Small model: `qwen2.5-coder:1.5b`; large model: `qwen2.5-coder:7b`, both via local Ollama.
- **HumanEval** (164 problems): two saved runs per model at temperature 0.2 (`data/results/local_full.jsonl`).
- **MBPP+** (EvalPlus v0.2.0, 378 problems): one run per model at **temperature 0** (greedy decoding, so labels don't flip between runs) (`data/results/mbpp_plus_t0.jsonl`).
- Taxonomy judge: Claude Sonnet 5 through the Claude CLI.

**Exception: §6 uses the Zaratan runs** (vLLM, bf16 weights, temperature 0,
`Qwen2.5-Coder-1.5B/7B-Instruct`), not the Ollama ones. Ollama serves
4-bit-quantized models, and many labels differ between the two setups, so
don't compare §6 numbers with §4–5.

---

## 3. Failure taxonomy (HumanEval)

**Label noise first.** Comparing the two saved HumanEval runs, 28 of 328
pass/fail labels flip between runs, and 10 of the 41 "large-only" problems
(small fails, large passes) are large-only in one run but not the other. We
therefore report the taxonomy on the **31 problems that are large-only in
both runs**; the other 10 stay in `labels.csv`, marked `consistent_large_only = no`.

| Group / category | Meaning | Problems (of 31) |
|---|---|---|
| **Spec comprehension** | misread *what* to do | **20 (65%)** |
| ignored_or_misapplied_named_constraint | dropped "largest", "odd", "distinct", output type… | 15 |
| wrong_input_format_assumption | assumed a simpler input format | 3 |
| task_misunderstanding | solved a different problem | 2 |
| **Implementation** | knew what to do, coded it wrong | **10 (32%)** |
| algorithmic_logic_error | wrong formula, loop or state | 9 |
| edge_case_boundary_failure | breaks on empty or zero input | 1 |
| **Dependency** | missing import or helper | **1 (3%)** |

With all 41 problems the split barely moves (61% spec comprehension).

How it was built (`router.cli.categorize_failures`): the LLM first describes
each failure in free text, then proposes categories from all descriptions,
we hand-edited the definitions (`categories.json`), then it labels every
problem against them. The blind human check has not been done yet.

Caveat: the `predictable_from_prompt` column is not evidence. The judge saw
the bug before answering, so almost everything looks predictable in hindsight.

---

## 4. Docstring-example cascade on HumanEval

The small model answers. Its code runs on the examples in the problem's
docstring (only examples the reference solution passes are kept; 141 of 164
problems have them). If any example fails, the problem goes to the large model.

| Policy | Passed (of 164, mean of 2 runs) | Large-model share |
|---|---|---|
| Always small | 109.0 | 0% |
| Always large | 146.0 | 100% |
| **Example cascade** | **140.0** | **26.2%** |
| Oracle (perfect router) | 150.0 | 25.0% |

- Catches 86 of 110 small-model failures (78%); wrongly flags 0 of 218 correct answers.
- Of answers kept on the small model, 24 of 242 fail (**10%**), below α = 0.2.
- By category (31 consistent problems): spec failures are caught well
  (named constraint 12/15, input format 3/3, misunderstanding 2/2);
  implementation bugs much less (algorithmic 4/9, edge case 0/1).

**Caveat:** 73% of HumanEval's docstring examples are also hidden test cases
(for 81 of 141 problems, all of them are), which inflates these numbers.
Treat them as an upper bound. MBPP+ below is the fairer test.

---

## 5. MBPP+ results (the fairer test)

Pass rates: small **236/378 (62.4%)**, large **272/378 (72.0%)**.

| Problem class | Count |
|---|---|
| Large-only (small fails, large passes) | 62 |
| Both pass | 210 |
| Both fail | 80 |
| Small-only (small passes, large fails) | 26 |

Each MBPP+ prompt shows one example assert; it is 1 of about 109 tests per
problem (for 373 of 376 problems it is the first original MBPP test).

| Policy | Passed (of 378) | Large-model share |
|---|---|---|
| Always small | 236 | 0% |
| Always large | 272 | 100% |
| **Example cascade** | **283** | **24.9%** |
| Oracle (perfect router) | 298 | 16.4% |

- **The cascade beats always-large**: it keeps the 26 small-only problems on
  the small model, where always-large throws away a correct answer.
- Catches 93 of 142 small-model failures (65%); wrongly flags 1 of 236 correct answers.
- Of answers kept on the small model, 49 of 284 fail (**17.3%**): under
  α = 0.2, with much less room than on HumanEval.
- Of the 94 escalations, 47 help (large-only), **46 are wasted** (the large
  model fails too) and 1 is a false flag.
- **15 large-only problems are missed**: the small answer passes the visible
  example but fails hidden tests. These are the edge-case / implementation
  bugs the taxonomy predicted examples can't catch, and the target for a
  second signal (e.g. the small model's token uncertainty).

---

## 6. Learned-router baseline, curves and confidence intervals (Zaratan pool)

Feedback point (4) asked for a learned router (RouteLLM or Hybrid LLM style)
and for quality vs large-model-share curves instead of single points.

### 6.1 Setup

- **Pool:** 542 problems (164 HumanEval + 378 MBPP+), both models' answers
  from the Zaratan runs (see §2). Large-only: 112; both fail: 99; small-only: 27.
- **Splits:** 20 random splits of the pool, 40% train / 30% calibrate /
  30% test (163 problems), stratified by benchmark × small-model outcome.
  Every router sees the same splits (`router.cli.analyze_combined`).
- **Training data per split:** 216 pool problems + 589 original-MBPP
  problems not in MBPP+ (never tested on) = **805**.
- **Thresholds:** every scored router is calibrated with the same
  (F+1)/(k+1) rule at α = 0.2 on the calibration part.

### 6.2 The learned routers

All three read only the problem text, before either model runs. The text is
turned into a 384-number embedding by a frozen off-the-shelf encoder
(`BAAI/bge-small-en-v1.5`, not either code model).

| Router | Method | Label it learns |
|---|---|---|
| `hybrid_det` | Hybrid LLM `r_det`: logistic regression on the embedding | large-only (small fails AND large passes) |
| `hybrid_fail` | Same model | small fails (our usual label), to isolate the label's effect |
| `routellm_sw` | RouteLLM similarity-weighted ranking: weighted vote of similar training problems, weights γ^(1 + S/max S), γ = 10 | who won each training problem (tie = half) |

**Why not the papers' released routers:** they were trained on other model
pairs (GPT-4 vs Mixtral, chat data) and know nothing about Qwen 1.5B vs 7B
on code. We re-implemented the methods and trained them on our labels, so
the report should call them "RouteLLM-style" / "Hybrid-LLM-style".

**Difference from the papers:** they fine-tune the whole encoder (BERT /
DeBERTa) on 10k–100k+ examples; with 805 we keep it frozen and fit a
regularised logistic head (C chosen by 5-fold CV AUC).

### 6.3 Results at α = 0.2 (mean over 20 splits)

| Router | Solved | Sent to 7B | AUC | GPU time vs always-7B | Compute vs always-7B |
|---|---|---|---|---|---|
| Always 1.5B | 61.0% | 0% | — | 38.6% | 19.7% |
| Always 7B | 77.0% | 100% | — | 100% | 100% |
| Perfect router | 82.0% | 21.0% | — | 53.4% | 37.5% |
| **Example check** | **76.3%** | **25.8%** | 0.83 | **68.3%** | **47.1%** |
| Probe, then example check | 76.3% | 27.2% | — | 68.3% | 48.2% |
| Example check + confidence | 75.4% | 24.7% | 0.91 | 67.2% | 45.7% |
| Hidden-state probe | 74.9% | 62.8% | 0.71 | 80.1% | 81.3% |
| Hybrid-LLM-style (`hybrid_det`) | 76.5% | 97.9% | 0.53 | 98.7% | 98.5% |
| Prompt emb., small-fails (`hybrid_fail`) | 76.7% | 98.3% | 0.57 | 98.9% | 98.6% |
| RouteLLM-style (`routellm_sw`) | 76.6% | 98.4% | 0.52 | 98.9% | 98.8% |

- **The learned routers collapse into always-7B.** Their scores barely
  separate easy from hard problems, so the α rule only trusts keeping ~2% of
  problems on the 1.5B. Their "retained failure" numbers come from 3–4 kept
  problems per split and are not meaningful.
- **The example check's real saving is ~32% GPU time / ~53% compute, not
  74%:** it runs the 1.5B on every problem, and the 25.8% it escalates pay
  for both models (`router.cli.analyze_cost`). Its 95th-percentile latency
  equals always-7B (2.0 s), because escalated requests wait for both models.
- **α is not met on every split:** retained failure > 0.2 in 15% of splits
  for the example check, 40% for check + confidence, 45% for the probe. The
  rule bounds the average, and 163 calibration problems is small.

### 6.4 Quality vs large-share curves

![Problems solved vs share sent to the 7B](data/results/analysis_combined/quality_vs_large_share.png)

Each scored router's threshold is swept over the test problems (mean curve
over splits); dots mark its α = 0.2 operating point. Random routing is the
straight line from "Always 1.5B" to "Always 7B".

| Router | Solved at 30% to the 7B | 7B share needed to come within 1 point of always-7B |
|---|---|---|
| Perfect router | 82.0% | 16% |
| Example check + confidence | 76.7% | 28% |
| Probe, then example check | 76.4% | 26% |
| Hidden-state probe | 68.7% | 70% |
| Learned routers | 66.1–67.1% | 94–96% |
| *Random (computed)* | *65.8%* | *~100%* |

The example-check curves peak at **~78%, above always-7B (77%)**, between
roughly 40% and 90% to the 7B: on the small-only problems the 1.5B is
right and the 7B wrong (27 problems), and a good router keeps them on the 1.5B.

The cost version (`data/results/analysis_cost/quality_vs_cost.png`) draws
the same curves against GPU time and estimated compute; there the
post-generation curves go past 100% cost, since escalating everything pays
for both models.

### 6.5 Are the differences real? Paired 95% confidence intervals

All routers are scored on the same test problems, so they are compared
problem by problem: each problem's outcome is averaged over the splits where
it was tested, and a bootstrap over problems (5,000 resamples) gives a 95%
interval for A − B (`router.evaluation.paired`). "Real" = the interval
excludes 0.

At each router's α threshold:

| A vs B | Solved, A − B | Real? | Sent to 7B, A − B | Real? |
|---|---|---|---|---|
| Example check vs always-7B | −0.7 [−3.5, +2.0] | no | −74.5 [−78.2, −70.8] | yes |
| Example check vs probe-then-check | +0.1 [−0.2, +0.4] | no | −1.3 [−2.0, −0.8] | yes |
| Example check vs check + confidence | +0.9 [+0.3, +1.5] | yes | +1.2 [+0.3, +2.1] | yes |
| Example check vs probe | +1.2 [−1.3, +3.6] | no | −37.6 [−42.0, −33.2] | yes |
| Example check vs Hybrid-LLM-style | −0.2 [−2.9, +2.4] | no | −72.5 [−76.1, −68.8] | yes |
| Example check vs RouteLLM-style | −0.3 [−3.0, +2.4] | no | −72.9 [−76.6, −69.3] | yes |
| Probe vs always-7B | −1.9 [−3.8, 0.0] | borderline | −36.9 [−40.5, −33.4] | yes |
| Hybrid-LLM-style vs always-7B | −0.5 [−0.9, −0.1] | yes | −2.1 [−2.7, −1.5] | yes |

At a fixed 30% of problems sent to the 7B (each router's top 30% by score
vs a random 30%):

| A vs B | Solved, A − B | Real? |
|---|---|---|
| Example check + confidence vs random | +10.5 [+8.3, +12.9] | yes |
| Probe vs random | +2.7 [+0.9, +4.5] | yes |
| Hybrid-LLM-style vs random | +0.1 [−1.4, +1.6] | no |
| Prompt emb., small-fails vs random | +1.1 [−0.5, +2.7] | no |
| RouteLLM-style vs random | +1.0 [−0.6, +2.7] | no |
| Probe vs Hybrid-LLM-style | +2.6 [+0.4, +4.8] | yes |
| Example check + confidence vs probe | +7.9 [+5.3, +10.5] | yes |

(Points; intervals in brackets.)

### 6.6 Would more training data help? Learning curve

Each router trained on 10–100% of the 805 training problems, same splits,
test AUC (predicting a 1.5B failure), mean over 20 splits
(`router.cli.learning_curve`; plot in `data/results/analysis_learning_curve/`).

| Router | n = 80 | 201 | 402 | 604 | 805 | AUC gained per doubling [95% range over splits] |
|---|---|---|---|---|---|---|
| Hidden-state probe | 0.648 | 0.690 | 0.706 | 0.707 | 0.714 | +0.019 [+0.001, +0.044] |
| Hybrid-LLM-style | 0.494 | 0.508 | 0.528 | 0.524 | 0.527 | +0.011 [−0.020, +0.034] |
| Prompt emb., small-fails | 0.534 | 0.541 | 0.557 | 0.557 | 0.563 | +0.009 [−0.015, +0.030] |
| RouteLLM-style | 0.485 | 0.506 | 0.513 | 0.507 | 0.518 | +0.009 [−0.019, +0.038] |

- **10× more data moved the learned routers by only ~0.03 AUC**, and the
  gain per doubling is not distinguishable from zero.
- Even at the optimistic end (+0.034 per doubling), reaching the probe's 0.71
  would take ~5 more doublings (~26,000 training problems), more than all
  of APPS, and still far below the example check (0.83).
- The probe learns fast and levels off by ~400 problems (its layer and C are
  picked once per split on the full training set, which slightly helps it at
  small sizes).

### 6.7 What this means

1. **Prompt-only learned routers are no better than random routing** on this
   task, and the learning curve says more data is not the fix: the problem
   text does not reveal whether the 1.5B will fail.
2. **The signals rank clearly, each step statistically real:** problem text
   (≈ random) < the 1.5B's hidden state (+2.7 at 30%) < checking its answer
   (+10.5 at 30%).
3. **The example check alone is the best trade-off:** no detectable quality
   loss vs always-7B, 74.5 points fewer 7B calls, ~32% less GPU time.
   Putting the probe in front of it adds nothing.
4. **Caveat:** with 542 problems the intervals are still ±2–3 points wide;
   APPS would narrow them.

---

## 7. APPS: a larger dataset with natural groups

[APPS](https://github.com/hendrycks/apps) (Hendrycks et al., 2021) is
10,000 competitive-programming problems; each answer is a full program that
reads standard input and prints to standard output. The data is the Hugging
Face copy (`codeparrot/apps`, `test.jsonl` 1.3 GB + `train.jsonl` 107 MB, in
`data/cache/apps/`, git-ignored).

### 7.1 Which problems we kept

`python -m router.cli.prepare_apps` filters the raw file once and writes
`data/cache/apps/apps_prepared.jsonl` (41 MB) plus a report:

| Step | Problems |
|---|---|
| APPS test split | 5,000 |
| Dropped: competition level (too hard for 1.5B/7B to give a routing signal) | 1,000 |
| Dropped: fewer than 5 hidden tests | 1,162 |
| Dropped: function-call style (LeetCode-like), not stdin/stdout | 53 |
| Dropped: no reference solution | 11 |
| Candidates | 2,774 |
| Dropped: **no reference solution passes its own tests** (broken tests) | 193 |
| **Kept** | **2,581** (interview 2,145, introductory 436) |

The train split adds little: most of its problems have fewer than 5 tests
or are function-call style.

- **Tests:** on average 25 hidden tests per problem (capped at 50; tests
  over 100,000 characters dropped). Each test runs as its own process with
  4 s, as in the official APPS evaluator. Outputs are compared after
  trimming whitespace, with a small tolerance for floats. We do **not** use
  APPS's lenient "same set of words" fallback, so `2 1 3` ≠ `1 2 3`.
- **Groups:** the difficulty level (introductory / interview) is the
  problem's tag. These are natural groups for feedback point (2). They are
  unbalanced (436 vs 2,145), but each is far larger than any HumanEval group.
- **Example check:** the statement's sample input/output pairs are parsed
  (Codeforces, AtCoder, CodeChef, Kattis, ... formats) and kept only if the
  reference passes them. 2,521 problems (98%) have at least one, 5,672 in
  total.
- **Caveat for the example check:** 5,668 of those 5,672 samples are also
  hidden tests (about 2.2 of 25 tests per problem, ~9%, vs ~1% for MBPP+).
  The check therefore sees part of what it is scored on; we plan to also
  report scores with the samples removed from the hidden tests.

### 7.2 First baseline (local Ollama, temperature 0)

Both models answered all 2,581 problems
(`data/results/apps_ollama_t0.jsonl`, 5,162 answers, no failed calls).
**These are the 4-bit Ollama models**, so like §4–5 they are not directly
comparable with the Zaratan numbers in §6.

| Solved | 1.5B | 7B |
|---|---|---|
| All 2,581 | **6.7%** (172) | **16.9%** (436) |
| Introductory (436) | 18.8% | 40.4% |
| Interview (2,145) | 4.2% | 12.1% |

| Per problem | Count | Share |
|---|---|---|
| Both pass | 129 | 5.0% |
| Only the 1.5B passes | 43 | 1.7% |
| **Only the 7B passes** (where routing matters) | **307** | **11.9%** |
| Both fail | 2,102 | 81.4% |

Perfect router: **18.6%** solved. Failure reasons for the 1.5B: 1,819 wrong
answer, 502 crash, 87 timeout; 89 answers hit the 1,024-token limit (21 for
the 7B). Median time per answer on a laptop RTX 4050: 4 s (1.5B), 9 s (7B,
partly on CPU because it does not fit in 6 GB of GPU memory).

### 7.3 What this means for the analysis

1. **APPS is much harder than our other data.** The 1.5B fails 93% of
   problems (39% on HumanEval + MBPP+), and both models fail 81%.
2. **α = 0.2 on "failure rate among problems kept on the 1.5B" barely
   fits.** With a 93% base failure rate almost nothing can be kept. For
   APPS we plan to bound the share of **problems the 7B would have solved
   but we did not escalate** instead (only 11.9% of problems can cost us
   anything), and to report introductory separately (18.8% vs 40.4%, close
   to the HumanEval/MBPP+ setting).
3. **The two levels behave very differently**, which supports
   group-specific thresholds.
4. **Next:** the same run on Zaratan (vLLM, bf16) for the canonical labels;
   hidden-state signals for the probe; then APPS in `analyze_combined`
   (example check, learned routers, curves, paired CIs, per level).

---

## 8. What changed in the code

| Area | Files |
|---|---|
| Failure taxonomy | `src/router/cli/categorize_failures.py`; outputs in `data/labels/failure_taxonomy/` |
| Docstring-example cascade | `src/router/evaluation/example_check.py`, `src/router/cli/eval_example_cascade.py` |
| MBPP+ benchmark | `src/router/data/mbpp_plus.py`, `src/router/data/mbpp_plus_inputs.py`, `src/router/data/benchmarks.py`, `configs/local_ollama_mbpp_plus.yaml` |
| Re-score saved answers after a test fix | `src/router/cli/rescore_records.py` |
| Multi-sample runs / soft labels (built, not run) | `src/router/evaluation/soft_labels.py`, `src/router/cli/compute_soft_labels.py`, `configs/local_ollama_k10.yaml` |
| Small changes elsewhere | `run_baseline.py` (any benchmark, sample index, resume); `--benchmark` on `train_risk_predictor`, `calibrate_thresholds`, `run_experiment`; per-problem time limit in the scorer; MBPP+ prompt template; `Problem.benchmark` and `Problem.timeout_s` |
| Tests | `tests/test_example_check.py`, `tests/test_mbpp_plus.py`, `tests/test_soft_labels.py` (120 tests pass in total) |
| **Learned-router baselines (§6)** | `src/router/risk/prompt_embeddings.py` (frozen BGE-small prompt embeddings, cached in `data/cache/`), `src/router/risk/learned_router.py` (logistic head; RouteLLM SW ranking) |
| **Curves and paired CIs (§6)** | `src/router/cli/analyze_combined.py`: new routers `hybrid_det` / `hybrid_fail` / `routellm_sw`, `--encoder`, `--no-learned`, `--n-points`, `--budget`; writes `quality_vs_large_share.png` and a `"paired"` section in `combined_report.json`. `src/router/evaluation/paired.py`: per-problem averages and the bootstrap |
| **Learning curve (§6.6)** | `src/router/cli/learning_curve.py` → `data/results/analysis_learning_curve/` |
| Cost table | `src/router/cli/analyze_cost.py` lists the learned routers |
| Tests (§6) | `tests/test_learned_router.py`, `tests/test_paired.py`, `tests/test_learning_curve.py` (162 tests pass in total) |
| **APPS loader and preparation (§7)** | `src/router/data/apps.py` (filters, sample parsing, `load_apps`), `src/router/cli/prepare_apps.py` (reference validation, resumable, report); `apps` registered in `src/router/data/benchmarks.py` |
| **stdin/stdout scoring (§7)** | `src/router/execution/stdio.py` (one process per test, 4 s each, output comparison); `sandbox.run_python_snippet(..., stdin=)`; APPS branch in `scorer.py` |
| **APPS prompt, code extraction, example check (§7)** | APPS template in `generation/prompting.py`; `extract_code_for` in `generation/extraction.py` keeps `if __name__ == "__main__"` blocks for programs; APPS branch in `evaluation/example_check.py` (sample inputs run through stdin) |
| **Zaratan job (§7)** | `scripts/zaratan/run_baseline.slurm`: `BENCHMARK=apps`, `LIMIT=N` (trial run into its own file), `RESUME=1` (continue after a time-out) |
| Tests (§7) | `tests/test_apps.py` (174 tests pass in total) |

**Behavior change:** `run_baseline` now **resumes by default**: if the
output file already has an answer for a problem (and sample), it is skipped.
Pass `--no-resume` to regenerate everything into the same file.

### How the MBPP+ tests work

Each task runs the reference solution and the model's code on every base +
plus input (~41,000 in total) and compares outputs, as EvalPlus does. Quirks
in the data are handled explicitly, and all 378 reference solutions pass
their own tests:

- Tuples, sets and complex numbers stored as JSON lists/strings are converted
  back per task, following EvalPlus (checked against each task's input contract).
- Inputs that violate a task's own contract are skipped (Mbpp/267 stores some
  ints as floats; Mbpp/734's inputs were saved after being emptied).
- EvalPlus's special cases are copied exactly: 8 tasks compared as sets, 3
  regex tasks compared by whether there was a match.
- Mbpp/56's function is named `check`, like the test function; handled.
- Mbpp/599's reference alone takes ~2 minutes, so it gets a 300 s limit (60 s for the rest).

---

## 9. How to reproduce

The MBPP+ data file goes in `data/cache/MbppPlus.jsonl`, or is downloaded
automatically from the EvalPlus release. Both Qwen models must be pulled in
Ollama (`ollama pull qwen2.5-coder:1.5b`, `ollama pull qwen2.5-coder:7b`).

```powershell
# MBPP+ generation (~45 min locally; resumes if interrupted)
python -m router.cli.run_baseline --config configs/local_ollama_mbpp_plus.yaml

# Example cascade
python -m router.cli.eval_example_cascade --benchmark mbpp_plus --records data/results/mbpp_plus_t0.jsonl
python -m router.cli.eval_example_cascade --benchmark humaneval --records data/results/local_full.jsonl

# Taxonomy summary (no LLM needed; the LLM stages are describe / propose / label)
python -m router.cli.categorize_failures summarize

# After any change to a benchmark's tests: re-check saved answers
python -m router.cli.rescore_records --records data/results/mbpp_plus_t0.jsonl --benchmark mbpp_plus --in-place
```

**§6 (Zaratan pool).** Uses the committed Zaratan records and signal files;
no GPU needed. The first run downloads the BGE-small encoder (~130 MB) and
needs `torch` and `transformers`; after that the embeddings are cached in
`data/cache/`. Run from the project root with `src` importable (the
project `.venv`, or `$env:PYTHONPATH = "src"`).

```powershell
# Routers, curves, paired CIs -> data/results/analysis_combined/ (a few minutes)
python -m router.cli.analyze_combined

# Cost of the same decisions -> data/results/analysis_cost/
python -m router.cli.analyze_cost

# Learning curve -> data/results/analysis_learning_curve/
python -m router.cli.learning_curve
```

**§7 (APPS).** Download `test.jsonl` from
huggingface.co/datasets/codeparrot/apps into `data/cache/apps/`, then:

```powershell
# Filter + validate references -> data/cache/apps/apps_prepared.jsonl (resumes if interrupted)
python -m router.cli.prepare_apps

# Local baseline with both Ollama models (~15 h on a laptop GPU; resumes, rerun to retry failed calls)
python -m router.cli.run_baseline --config configs/local_ollama_mbpp_plus.yaml --benchmark apps --output data/results/apps_ollama_t0.jsonl
```

On Zaratan, copy `apps_prepared.jsonl` into the project's
`data/cache/apps/` (it is not in git), then:

```bash
BENCHMARK=apps LIMIT=20 sbatch --time=00:30:00 scripts/zaratan/run_baseline.slurm   # trial
BENCHMARK=apps sbatch --time=10:00:00 scripts/zaratan/run_baseline.slurm             # full run
RESUME=1 BENCHMARK=apps sbatch --time=10:00:00 scripts/zaratan/run_baseline.slurm    # after a time-out
```

---

## 10. Next steps

1. **Team decision on point (1)**: drop load-aware escalation from the code and report.
2. **Old TF-IDF router on MBPP+**: with 378 problems instead of 164, does it start working? (`--benchmark mbpp_plus` on the existing CLIs.)
3. **α feasibility simulation** for the (F+1)/(k+1) rule: what AUC and calibration size α = 0.2 needs.
4. **A second signal for implementation bugs** (token entropy, log-likelihood, hidden-state probe), aimed at the 15 large-only problems the cascade misses and the 46 wasted escalations.
5. ~~**Learned-router baseline** (RouteLLM style) and quality vs large-share curves.~~ Done (§6).
6. **APPS** as the larger dataset, with difficulty levels as groups. Not to rescue the learned routers (§6.6 says more data barely helps them), but to narrow the ±2–3 point intervals and get natural groups for feedback point (2). *Data prepared and local baseline done (§7).* Still to do:
   - Zaratan run (vLLM, bf16) for the canonical labels;
   - hidden-state signals for the probe (`extract_model_signals`);
   - APPS in `analyze_combined`, with a risk measure that fits a 93% base failure rate (§7.3) and results per difficulty level;
   - example-check scores with the samples removed from the hidden tests.
7. **Blind human check** of the taxonomy labels (~10 problems each).
8. *Optional:* fine-tuned DeBERTa router (the Hybrid LLM setup) as a robustness row, if a reviewer asks for "the real thing".
