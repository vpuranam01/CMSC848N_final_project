# Post-midterm progress

What we have done since the midterm feedback (score 88.4/100), what we found,
and how to reproduce it. Status as of 28 Nov 2026.

**Short version:** the failure taxonomy the professor asked for is done. It
pointed to a signal that actually separates failures: run the small model's
code on the example(s) written in the problem's own prompt, and escalate to
the large model if any fail. On MBPP+ (378 problems) this cascade solves
**283 problems while sending 24.9% to the large model, more than
always-large (272)**. Still open: dropping load-aware escalation, a
learned-router baseline, the α feasibility math, and a larger dataset (APPS).

---

## 1. Feedback, point by point

| Feedback point | Status | Done | Still to do |
|---|---|---|---|
| **Closing ask:** what do the large-only problems have in common? | Done | 6-category taxonomy in 3 groups (§3) | Blind human check of the labels (~1 hour for the team) |
| **(1)** Pick one question; drop load-aware escalation | To discuss | All new work targets risk-calibrated routing | Team decision; then remove load-aware from code and report |
| **(2)** The data can't answer the questions | Partly | Measured the label noise; added MBPP+ (378 problems); built multi-sample / soft-label code | APPS (larger, with difficulty groups); decide labelling strategy |
| **(3)** The predictor is the bottleneck | Partly | Docstring-example check: a signal that separates (§4, §5) | α feasibility simulation; a signal for implementation bugs |
| **(4)** The baselines are too weak | Partly | Post-generation cascade evaluated on HumanEval and MBPP+ | Learned-router baseline; quality vs large-share curves |

---

## 2. Setup used for all numbers below

- Small model: `qwen2.5-coder:1.5b`; large model: `qwen2.5-coder:7b`, both via local Ollama.
- **HumanEval** (164 problems): two saved runs per model at temperature 0.2 (`data/results/local_full.jsonl`).
- **MBPP+** (EvalPlus v0.2.0, 378 problems): one run per model at **temperature 0** (greedy decoding, so labels don't flip between runs) (`data/results/mbpp_plus_t0.jsonl`).
- Taxonomy judge: Claude Sonnet 5 through the Claude CLI.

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

## 6. What changed in the code

| Area | Files |
|---|---|
| Failure taxonomy | `src/router/cli/categorize_failures.py`; outputs in `data/labels/failure_taxonomy/` |
| Docstring-example cascade | `src/router/evaluation/example_check.py`, `src/router/cli/eval_example_cascade.py` |
| MBPP+ benchmark | `src/router/data/mbpp_plus.py`, `src/router/data/mbpp_plus_inputs.py`, `src/router/data/benchmarks.py`, `configs/local_ollama_mbpp_plus.yaml` |
| Re-score saved answers after a test fix | `src/router/cli/rescore_records.py` |
| Multi-sample runs / soft labels (built, not run) | `src/router/evaluation/soft_labels.py`, `src/router/cli/compute_soft_labels.py`, `configs/local_ollama_k10.yaml` |
| Small changes elsewhere | `run_baseline.py` (any benchmark, sample index, resume); `--benchmark` on `train_risk_predictor`, `calibrate_thresholds`, `run_experiment`; per-problem time limit in the scorer; MBPP+ prompt template; `Problem.benchmark` and `Problem.timeout_s` |
| Tests | `tests/test_example_check.py`, `tests/test_mbpp_plus.py`, `tests/test_soft_labels.py` (120 tests pass in total) |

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

## 7. How to reproduce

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

---

## 8. Next steps

1. **Team decision on point (1)**: drop load-aware escalation from the code and report.
2. **Old TF-IDF router on MBPP+**: with 378 problems instead of 164, does it start working? (`--benchmark mbpp_plus` on the existing CLIs.)
3. **α feasibility simulation** for the (F+1)/(k+1) rule: what AUC and calibration size α = 0.2 needs.
4. **A second signal for implementation bugs** (token entropy, log-likelihood, hidden-state probe), aimed at the 15 large-only problems the cascade misses and the 46 wasted escalations.
5. **Learned-router baseline** (RouteLLM style) and quality vs large-share curves.
6. **APPS** as the larger dataset, with difficulty levels as groups.
7. **Blind human check** of the taxonomy labels (~10 problems each).
