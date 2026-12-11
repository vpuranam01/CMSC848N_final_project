# Risk-Aware Model Routing for Code Generation

CMSC848N final project, University of Maryland. Akhilesh Puranam, Aadesh Kabra, Harshil Agarwal.

**Question.** When can a small code model (Qwen2.5-Coder-1.5B-Instruct) answer a programming
problem in place of a larger one (Qwen2.5-Coder-7B-Instruct), while the small model's failure
rate on the problems it keeps stays under a target α = 0.2?

**Hypothesis.** The problem text alone does not reveal whether the small model will fail, so
routers that decide before generation cannot meet the target cheaply. Checking the small
model's answer against the examples already written in the prompt separates failures far
better, and reaches near-7B quality at a fraction of the cost.

**Main result** (542 problems, HumanEval + MBPP+, 20 random splits, α = 0.2). The example
check solves **76.3%** of test problems vs **77.0%** for always using the 7B (paired
difference −0.7 points, 95% CI [−3.5, +2.0]). It sends **25.8%** of problems to the 7B instead
of 100%, and uses **68.3% of the 7B's GPU time**, counting both model calls when it escalates.
Routers that read only the problem text rank failures poorly (AUC 0.52–0.61), give no
detectable gain over random routing, and gain about 0.03 AUC from ten times more training data.

## Quick demo (CPU, about 2 minutes)

Reruns the main comparison from the committed model outputs. No GPU or model download is needed.

```bash
git clone https://github.com/vpuranam01/CMSC848N_final_project.git
cd CMSC848N_final_project
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
mkdir -p /tmp/demo && cp data/results/analysis_combined/example_checks.jsonl /tmp/demo/
python -m router.cli.analyze_combined --no-learned --out-dir /tmp/demo
```

It prints, for each router, the share of test problems solved, the share sent to the 7B, the
failure rate among kept problems and the AUC over 20 splits, followed by the paired 95%
intervals (the example check vs always-7B line is the main result above). The report and the
quality-vs-share plot are written to `/tmp/demo/`. To reproduce every table, including the
learned routers and APPS, see [§8](#8-reproducing-the-results).

---

## Contents

1. [Results](#1-results)
2. [Ablations: which components earn their place](#2-ablations-which-components-earn-their-place)
3. [Why the example check works: failure taxonomy](#3-why-the-example-check-works-failure-taxonomy)
4. [Scale check: APPS](#4-scale-check-apps)
5. [A certifiable risk: missed rescues](#5-a-certifiable-risk-missed-rescues)
6. [Method](#6-method)
7. [Limitations](#7-limitations)
8. [Reproducing the results](#8-reproducing-the-results)
9. [Repository map](#9-repository-map)
10. [Further documentation](#10-further-documentation)

---

## 1. Results

**Setup.** Both models were served with vLLM 0.11.2 (bf16 weights) on one A100, at
temperature 0 with up to 1,024 new tokens. The pool is 164 HumanEval + 378 MBPP+ problems. Each
of 20 random splits uses 40% for training, 30% for calibration and 30% (163 problems) for
testing, stratified by benchmark × small-model outcome. Every router sees the same splits and is
scored on the same test problems. Thresholds are set on the calibration split by the
(F+1)/(k+1) rule at α = 0.2 ([§6](#6-method)). All numbers are means over the 20 splits.

| Router | Decides | Solved | Sent to 7B | GPU time vs always-7B | AUC | Splits over α |
|---|---|---|---|---|---|---|
| Always 1.5B | — | 61.0% | 0% | 38.6% | — | — |
| Always 7B | — | 77.0% | 100% | 100% | — | — |
| Perfect router (oracle) | — | 82.0% | 21.0% | 53.4% | — | — |
| **Example check** | after generating | **76.3%** | **25.8%** | **68.3%** | 0.83 | 15% |
| Probe, then example check | both | 76.3% | 27.2% | 68.3% | — | 15% |
| Example check + confidence | after generating | 75.4% | 24.7% | 67.2% | 0.91 | 40% |
| Hidden-state probe | before generating | 74.9% | 62.8% | 80.1% | 0.71 | 45% |
| TF-IDF text predictor (midterm) | before generating | 76.7% | 89.9% | 93.7% | 0.61 | 67% |
| Hybrid-LLM-style learned router | before generating | 76.5% | 97.9% | 98.7% | 0.53 | 75% |
| RouteLLM-style learned router | before generating | 76.6% | 98.4% | 98.9% | 0.52 | 100% |

- **AUC** is how well a router's score ranks the small model's failures: 0.5 is chance, 1.0 is
  perfect.
- **Splits over α** is the share of splits where the small model's failure rate on the problems
  kept on it exceeded 0.2, counted over the splits that kept any problems. The example check,
  probe and their combinations keep problems in all 20 splits. TF-IDF keeps none in 5 splits,
  Hybrid-LLM-style in 12 and RouteLLM-style in 15, so their shares come from 15, 8 and 5
  splits and a handful of kept problems.
- **GPU time** is measured per request on an A100. A router that runs the 1.5B first pays for
  both models on every problem it escalates.
- Sources:
  - `data/results/analysis_combined/combined_report.json` and `analysis_cost/cost_table.md`;
  - the TF-IDF row is from `analysis_ablations/ablation_table.md`.

![Problems solved vs share sent to the 7B](data/results/analysis_combined/quality_vs_large_share.png)

**The signals rank clearly**: problem text (no detectable gain over random) < the 1.5B's hidden
state < checking its answer. With 30% of problems sent to the 7B, each router's top-scored 30%
vs a random 30%:

| A vs B (fixed 30% to the 7B) | Solved, A − B (points) | 95% CI |
|---|---|---|
| Example check + confidence vs random | +10.5 | [+8.3, +12.9] |
| Hidden-state probe vs random | +2.7 | [+0.9, +4.5] |
| Hybrid-LLM-style vs random | +0.1 | [−1.4, +1.6] |
| RouteLLM-style vs random | +1.0 | [−0.6, +2.7] |

Intervals are 95% paired bootstrap intervals over problems (5,000 resamples). Cost curves are in
`data/results/analysis_cost/quality_vs_cost.png`.

**More data does not rescue the prompt-only routers.** Trained on 10% to 100% of the 805
available training problems, the learned routers gain about +0.01 AUC per doubling, about 0.03
in total. At that rate, reaching the probe's 0.71 would take tens of thousands of training
problems. The probe levels off at about 0.71 by 400 problems
(`data/results/analysis_learning_curve/`).

## 2. Ablations: which components earn their place

Each row compares the system without one component (B) to the same system with it (A): same
pool, splits, α, threshold rule and cost accounting
(`data/results/analysis_ablations/ablation_table.md`).

| Component (B → A) | Solved, A − B [95% CI] | Sent to 7B | GPU time | Verdict |
|---|---|---|---|---|
| Example check after the probe (probe alone → probe, then check) | +1.1 [−1.3, +3.5] | 62.8% → 27.2% | 80.1% → 68.3% | **Earns its place**: much cheaper, no detectable loss |
| Probe instead of TF-IDF (pre-generation signal) | −1.5 [−3.3, +0.2] | 89.9% → 62.8% | 93.7% → 80.1% | Cheaper; quality difference not significant |
| Probe in front of the check (check → probe, then check) | −0.1 [−0.4, +0.2] | 25.8% → 27.2% | 68.3% → 68.3% | No measurable effect |
| Confidence features (check → check + confidence) | −0.9 [−1.5, −0.3] | 25.8% → 24.7% | 68.3% → 67.2% | Slightly worse |
| Per-group thresholds, probe (global → per group) | −0.3 [−0.9, +0.2] | 62.8% → 61.8% | 80.1% → 79.4% | No measurable effect |
| Per-group thresholds, check + confidence | −0.1 [−0.7, +0.5] | 24.7% → 27.6% | 67.2% → 70.1% | Costs more, no gain |
| +1 correction, probe (F/k → (F+1)/(k+1)) | +0.3 [+0.0, +0.6] | 60.2% → 62.8% | 78.6% → 80.1% | Small; still over α in 45% of splits |

**Load-aware escalation**, which sends extra problems to the 7B when its queue is short, was
tested in a live run with both models served at once on 2 A100s. It is not part of the pool
above: HumanEval + original MBPP, 338 test problems, one split, no interval. Compared with plain
per-group thresholds, it sent 4–10 points more problems to the 7B with no gain in problems
solved (low traffic 78.2% → 78.9%, normal 79.2% → 78.5%, bursty 79.3% → 78.7%). The rule counts
requests in flight from the client and did hold back optional escalations under bursty traffic,
but vLLM batches requests, and the 7B server never had a request waiting in its own queue. Load
never made escalation slower, so there was little for the rule to avoid.

**Per-group thresholds had little room to work.** Only 2 of the 5 task groups (arrays/strings,
math/greedy) had the 20 calibration problems needed for their own threshold.

## 3. Why the example check works: failure taxonomy

The 112 "large-only" problems in the pool (the 1.5B fails, the 7B passes) are the only ones
where escalating helps. Each was labelled with a root-cause category
(`router.cli.categorize_failures`). The categories were built on an earlier set, the 41
large-only HumanEval problems from the local runs (`data/labels/failure_taxonomy/`):

1. The small model's failing code is re-run to capture the real error.
2. An LLM judge (Claude, through the Claude Code CLI) describes each failure in free text.
3. The judge proposes categories from all descriptions.
4. The team edited the category definitions by hand.
5. The judge labels every problem against the edited definitions.

The 112 problems here were then described and labelled (steps 1, 2 and 5) against those same
definitions (`data/labels/failure_taxonomy_zaratan/`).

| Group | Meaning | Problems | Caught by the example check |
|---|---|---|---|
| Spec comprehension | Misread *what* to do: dropped a stated constraint, wrong input format, different task | 60 (54%) | 47 / 60 |
| Implementation | Right task, wrong code | 45 (40%) | 29 / 45 |
| Dependency | Missing import or helper | 6 (5%) | 4 / 6 |
| Other | — | 1 | 1 / 1 |

Overall it catches 81 of the 112 and wrongly flags 0 of the 331 correct answers in the pool.
It misses 31: 11 that ignore a stated constraint the visible example does not exercise, 9
edge-case bugs, 7 logic errors, 2 task misunderstandings and 2 missing dependencies.
**Edge cases are its weakest category**: of the 10 failures that only show up on empty,
single-element or zero input, it catches 1.

**Human spot check.** One team member labelled 30 randomly chosen large-only problems at the
group level, without seeing the judge's labels
(`data/labels/failure_taxonomy_zaratan/spot_check/`). Agreement with the judge was **20 / 30**
(Cohen's κ = 0.42). Most disagreements were problems the judge called spec comprehension and
the human called implementation (6 of 10). The judge therefore leans toward spec comprehension,
and the 54% above is likely an overestimate.

The counts, catch rates and spot-check agreement in this section come from
`python scripts/taxonomy_agreement.py`, which joins these files with
`data/results/analysis_combined/example_checks.jsonl`.

## 4. Scale check: APPS

APPS (Hendrycks et al., 2021) has whole stdin/stdout programs with difficulty labels, which are
natural groups. Of the 5,000 test-split problems, 2,581 introductory and interview problems were
kept: each has at least 5 tests and a reference solution that passes them (`router.cli.prepare_apps`).
The statement's sample inputs are also hidden tests, so they were removed from scoring: 2,577
problems have tests left.

| | 1.5B solves | 7B solves | Example check solves | Example check sends to 7B |
|---|---|---|---|---|
| All (2,577) | 6.8% | 17.5% | 16.4% | 85.3% |
| Introductory (436) | 21.8% | 41.3% | 35.8% | 67.1% |
| Interview (2,141) | 3.7% | 12.6% | 12.4% | 89.0% |

The first two columns are over all problems; the last two are means over 20 test splits (on
the same splits, always-7B solves 17.1%). The example check still ranks failures well (AUC 0.92),
but the 1.5B fails 93% of problems, so **α = 0.2 is essentially out of reach**. The example
check keeps 15% of problems on the 1.5B, and the retained failure rate exceeds α in every
split. The probe keeps nothing in 19 of 20 splits. Probe-then-check keeps some problems in 8
splits and stays under α in only 1 of them. Thresholds per difficulty level change nothing.
On data this hard, the failure rate among kept problems is the wrong target; [§5](#5-a-certifiable-risk-missed-rescues)
bounds missed rescues instead.
Source: `data/results/analysis_apps_no_samples/apps_report.json`.

## 5. A certifiable risk: missed rescues

The failure rate among kept problems has two problems as a routing target:
- **It counts failures no escalation can fix.** Even the perfect router has a retained failure
  rate of 22.8% on the pool, above α = 0.2, because it keeps the 99 problems neither model
  solves.
- **It is not monotone in the threshold,** so conformal risk control does not certify it.

A **missed rescue** is a problem the router kept on the 1.5B that the 7B would have solved.
The missed-rescue rate (over all problems) can only grow as the threshold keeps more
problems, so conformal risk control applies exactly. The threshold is the largest τ with
(missed rescues on calibration + 1) / (n + 1) ≤ α, and then the expected missed-rescue rate
on new problems is at most α, under exchangeability.

**Calibrated check:** escalate if the example check flags the answer, *or* if the probe score
is above a threshold calibrated this way. Flagged problems are always escalated, so they never
count as missed. Mean over the same 20 splits (`router.cli.analyze_extensions`):

| Router | α = 2%: solved | sent to 7B | α = 5%: solved | sent to 7B |
|---|---|---|---|---|
| Text-only routers (3) | 75.6–75.8% | 90.1–91.6% | 73.2–74.1% | 73.1–74.9% |
| Hidden-state probe | 76.9% | 76.1% | 74.4% | 60.3% |
| Answer confidence alone | 76.7% | 78.8% | 75.1% | 57.4% |
| Example check + confidence | 78.3% | 57.6% | 76.8% | 33.9% |
| **Calibrated check** | **78.0%** | **56.9%** | **77.1%** | **34.5%** |

- At α = 5%, the calibrated check matches always-7B (77.0%) while sending it 34.5% of problems.
  At α = 2% it solves 78.0%, above always-7B, because it keeps the 27 problems only the 1.5B
  solves.
- **The bound holds on average, not in every split.** The realized missed-rescue rate averages
  4.4% at α = 5% and 2.1% at α = 2%, and exceeds α in 6 and 7 of 20 splits. This is expected
  for a guarantee that holds in expectation over calibration draws.
- **The fixed example check alone** misses 5.7% of problems on the pool and 1.7% on APPS, where it
  rescues 265 of the 310 problems the 7B can fix. On APPS this protection is expensive: it
  sends 85% of problems to the 7B after running the 1.5B on all of them, which is 1.3× the
  measured GPU time of always using the 7B.
- **Text-only routers sit close to random routing** here as well: with no signal, meeting
  the bound requires sending most problems to the 7B. 20.7% of pool problems are large-only.

**Answer confidence as a cascade.** Escalating when the 1.5B's mean token log-probability on its
own answer is low (AUC 0.73), with no execution, solves 75.9% at α = 0.2 while sending 67.2% of
problems to the 7B. That costs 1.04× the GPU time of always using the 7B, against 0.68× for the
example check.

**No reference solution is needed.** A deployed router has no reference solution to validate
the parsed examples. Checking against every parsed example (797 instead of 782) instead:

| Fixed rule | Pool: false alarms | Pool: sent to 7B | Pool: solved | APPS: false alarms | APPS: sent to 7B |
|---|---|---|---|---|---|
| Validated examples | 0 / 331 | 25.5% | 76.0% | 11 / 175 | 85.4% |
| All parsed examples | 3 / 331 | 26.4% | 76.2% | 12 / 175 | 87.7% |

All 3 new false alarms are on HumanEval; on MBPP+ the two versions differ by 2 examples and give
identical decisions. These are whole-dataset numbers for a fixed rule, so they differ slightly
from the split means above (25.5% vs 25.8% sent to the 7B). Source:
`data/results/analysis_extensions/extensions_report.json`.

## 6. Method

- **Models and generation.** Each model answers every problem once, and the answer is scored by
  executing the benchmark's tests in a sandboxed subprocess. All routers are then evaluated
  offline on these saved answers, so differences between routers come only from routing
  decisions.
- **Example check.** Examples are parsed from the prompt (doctests, `f(x) == y` lines, MBPP+'s
  visible assert, APPS sample I/O) and kept only if the reference solution passes them. The
  1.5B's code is run on them; if any fails or crashes, the problem goes to the 7B. It has no
  threshold. 517 of the 542 pool problems have at least one usable example.
- **Hidden-state probe.** A logistic regression on the 1.5B's hidden state at the last prompt
  token, read in one forward pass. The layer and regularization are chosen by 5-fold CV on the
  training split. The training data adds 589 original-MBPP problems that are not in MBPP+.
- **Learned-router baselines.** Re-implementations of Hybrid LLM (`r_det`) and RouteLLM's
  similarity-weighted ranking, trained on our labels, over a frozen BGE-small prompt embedding.
  Hybrid LLM fine-tunes its encoder on about 10k queries; with 805 training problems we keep
  the encoder frozen and fit only a logistic head. The similarity-weighted ranking has no
  trained parameters: it is a weighted vote of similar training problems.
- **Threshold rule.** Sort calibration problems by risk; for a candidate threshold keeping *k*
  problems of which *F* fail, it qualifies if (F+1)/(k+1) ≤ α. The largest qualifying threshold
  is used, with tied scores kept or escalated together. This is inspired by Conformal Risk
  Control's finite-sample correction, **not a proven guarantee**: the retained failure rate is
  not monotone in the threshold. If nothing qualifies, everything is escalated.
- **Uncertainty.** Each problem's outcome is averaged over the splits where it was a test
  problem, and a bootstrap over problems gives 95% intervals for paired differences
  (`src/router/evaluation/paired.py`).
- **Cost.** Measured wall-clock GPU time per request on one A100 per model, and estimated
  compute (2 × non-embedding parameters × tokens). A post-generation router pays for the 1.5B on
  every problem and for the 7B on every escalation (`router.cli.analyze_cost`).

## 7. Limitations

- **The retained-failure bound is empirical.** The example check's retained failure averages
  0.177 and exceeds α = 0.2 in 15% of splits. The probe averages 0.201, just over α, and exceeds
  it in 45%. The +1 correction barely changes this. With 163 calibration problems per split,
  this rule is an empirical procedure, not a certificate. The missed-rescue bound
  ([§5](#5-a-certifiable-risk-missed-rescues)) is certified, but only in expectation over
  calibration draws: it is exceeded in 6–7 of 20 splits.
- **Intervals are ±2–3 points** for differences in problems solved, from 542 problems.
- **HumanEval's docstring examples overlap its hidden tests** (73% of them are also tests), which
  favours the example check there. MBPP+ shows one example out of about 109 tests per problem.
- **Two data setups must not be mixed.** The main results use the Zaratan vLLM runs (bf16,
  temperature 0). Earlier local runs used 4-bit Ollama models (`data/results/local_full.jsonl`,
  `mbpp_plus_t0.jsonl`, `apps_ollama_t0.jsonl`), and their pass/fail labels differ on 52 of
  378 MBPP+ answers from the small model.
- **GPU time was measured one request at a time.** Under batched serving, a request's cost is
  closer to the compute estimate (`compute` column in `analysis_cost/cost_table.md`).
- **The taxonomy rests on one LLM judge and one human rater** (κ = 0.42), and its categories
  were defined on a different, smaller set of failures.
- **The APPS probe results cannot be rerun from this repository**: their input
  (`data/results/signals_8789484.npz`) is not committed.

## 8. Reproducing the results

### Install

The analyses were run with Python 3.12; the cluster jobs used Python 3.10. `requires-python`
is ≥ 3.10, but the lock file is for Python 3.12.

```bash
git clone https://github.com/vpuranam01/CMSC848N_final_project.git
cd CMSC848N_final_project
python3.12 -m venv .venv && source .venv/bin/activate

pip install -e ".[dev,ml]"        # tests + all analyses (ml = torch, transformers)
# or the exact pinned versions:
pip install -r requirements-lock.txt && pip install --no-deps -e .

python -m pytest -q               # 188 tests
```

`.[dev]` alone is enough for the tests and for every analysis run with `--no-learned`. The `ml`
extra is needed for the learned-router baselines, the learning curve and the GPU signal job.

### Main results (CPU only, from committed data)

The saved model answers and hidden-state signals are committed, so no GPU is needed. Runtimes
are for a laptop CPU (Apple M3 Pro). The first run downloads HumanEval, MBPP+, original MBPP
(for the ablations) and, for the learned routers, the BGE-small encoder (~130 MB).

| Result | Command | Output | Runtime |
|---|---|---|---|
| Headline table, curves, paired CIs ([§1](#1-results)) | `python -m router.cli.analyze_combined` | `data/results/analysis_combined/` | ~1.5 min |
| Cost (GPU time, compute) | `python -m router.cli.analyze_cost` | `data/results/analysis_cost/` | ~1.2 min |
| Ablations ([§2](#2-ablations-which-components-earn-their-place)) | `python -m router.cli.analyze_ablations` | `data/results/analysis_ablations/` | ~1.2 min |
| Learning curve | `python -m router.cli.learning_curve` | `data/results/analysis_learning_curve/` | ~1.2 min |
| APPS ([§4](#4-scale-check-apps)) | `python -m router.cli.analyze_apps` (needs `apps_prepared.jsonl`, below) | `data/results/analysis_apps_no_samples/` | seconds with the committed caches; 10–20 min without |
| Missed rescues, answer-confidence cascade, unvalidated examples ([§5](#5-a-certifiable-risk-missed-rescues)) | `python -m router.cli.analyze_extensions` (APPS part needs `apps_prepared.jsonl`; `--skip-apps` without it) | `data/results/analysis_extensions/` | ~2 min with `--skip-apps` and the committed caches |
| Report figures: Figure 1 and the Appendix B GPU-time figure | `python -m router.cli.plot_report_figures` (`--replot` redraws from the saved curves in seconds) | `data/results/analysis_extensions/figure*.png`, `figure_curves.json` | a few minutes |
| Example check on the local Ollama runs | `python -m router.cli.eval_example_cascade --benchmark mbpp_plus --records data/results/mbpp_plus_t0.jsonl` | stdout + `data/results/example_check_mbpp_plus_t0.jsonl` | ~10 s |
| Taxonomy catch rates and spot-check agreement ([§3](#3-why-the-example-check-works-failure-taxonomy)) | `python scripts/taxonomy_agreement.py` | stdout | ~1 s |
| Taxonomy counts (no LLM calls), per benchmark | `python -m router.cli.categorize_failures summarize --results data/results/zaratan/zaratan_mbpp_plus_baseline.jsonl --benchmark mbpp_plus --out-dir data/labels/failure_taxonomy_zaratan/mbpp_plus` | stdout | ~1 s |

Run every command from the repository root with the package installed (or `PYTHONPATH=src`).
`analyze_combined`, `analyze_cost`, `analyze_ablations` and `analyze_apps` default to 20 seeds
and α = 0.2 (`--seeds`, `--alpha`); `learning_curve` takes `--seeds` only. For the HumanEval
taxonomy, use `--results data/results/zaratan/zaratan_baseline.jsonl --benchmark humaneval` and
the `humaneval` directory. `summarize` rewrites `labels.csv` in that directory and adds three
columns to it. Without these flags it summarizes the earlier local-run taxonomy.

**Default output paths overwrite the committed results.** To compare a rerun with them, write to
a scratch directory, and copy in the committed example-check results first so they are reused
instead of re-run in the sandbox:

```bash
mkdir -p /tmp/rerun && cp data/results/analysis_combined/example_checks.jsonl /tmp/rerun/
python -m router.cli.analyze_combined --out-dir /tmp/rerun
```

`analyze_apps` keeps its caches the same way (`example_checks.jsonl` and
`rescore_no_samples.jsonl` in its output directory), and so does `analyze_extensions`
(`example_checks_unfiltered_pool.jsonl` and `example_checks_unfiltered_apps.jsonl`).
`analyze_cost`, `analyze_ablations` and `learning_curve` read the committed example checks by
default (`--checks-cache`). `analyze_extensions` takes `--seeds` but no `--alpha`; it runs
α = 2%, 5% and 10% for missed rescues. `eval_example_cascade` takes `--output` instead of
`--out-dir`.

Headline numbers reproduce exactly. Some per-split AUC values differ in the fourth decimal
place across library versions, without changing any routing decision. One learning-curve cell
(prompt-embedding router, small-fails label, 805 training problems) can come out 0.569
instead of 0.563.

**APPS needs a one-time preparation step**:
1. Download `test.jsonl` (1.3 GB) from `huggingface.co/datasets/codeparrot/apps` into
   `data/cache/apps/`.
2. Run `python -m router.cli.prepare_apps` (about 25 minutes on a laptop, estimated).

### Generating the model answers (GPU)

These steps regenerate the saved model answers and signals and need GPUs. Answers were
generated on UMD's Zaratan cluster (A100s, Slurm), whose compute nodes have no internet access;
the hidden-state signals were extracted on UMD's Nexus cluster.

1. On a Zaratan login node, run `bash scripts/zaratan/setup_login_node.sh` once. It creates the
   venv with `vllm==0.11.2`, downloads the model weights, and caches HumanEval and MBPP. MBPP+
   (`MbppPlus.jsonl.gz`) and APPS (`apps_prepared.jsonl`) must be copied into the cluster's
   `data/cache/` by hand.
2. Generate both models' answers, one model after the other on one A100:
   `BENCHMARK=mbpp_plus sbatch --time=03:00:00 scripts/zaratan/run_baseline.slurm`.
   - `BENCHMARK` can also be `humaneval` (the script's default 1.5 h limit is enough), `mbpp`
     (use `--time=03:00:00`) or `apps` (use `--time=10:00:00`).
   - `LIMIT=N` makes a trial run, and `RESUME=1` continues after a time-out.
   - Output goes to `data/results/zaratan_<benchmark>_baseline.jsonl`; the HumanEval run writes
     `zaratan_baseline.jsonl`. The committed copies are in `data/results/zaratan/`.
   - The analyses read HumanEval and MBPP as one merged file,
     `data/results/zaratan_t0_he_mbpp_baseline.jsonl`, which is the four per-model files
     concatenated.
   - Generation times on one A100, small + large model: HumanEval ~5 min, MBPP ~18 min,
     MBPP+ ~18 min, APPS ~2.7 h.
3. Hidden-state signals for the probe, on Nexus (one RTX A5000):
   `sbatch scripts/nexus/signals.slurm`, which runs `python -m router.cli.extract_model_signals`.
   Its default records are HumanEval + original MBPP; for MBPP+, set
   `RECORDS=data/results/zaratan/zaratan_mbpp_plus_baseline.jsonl`.
4. Live routing on two A100s: `sbatch scripts/zaratan/serve_both_models.slurm`.

Before submitting the Zaratan jobs, change their `#SBATCH -A` account and `--mail-user` lines.
Configurations are in `configs/` (`zaratan_small.yaml`, `zaratan_large.yaml`,
`zaratan_live.yaml`); local Ollama runs use `configs/local_ollama*.yaml`.

## 9. Repository map

```
src/router/
  data/          benchmark loaders: humaneval, mbpp (960), mbpp_plus (378), apps (2,581); benchmarks.py selects them
  generation/    prompt templates per benchmark; code extraction from model output
  models/        OpenAI-compatible client (vLLM, Ollama) and a mock client for tests
  execution/     sandboxed subprocess runner; scorers for function tests and stdin/stdout programs
  storage/       RunRecord schema: one saved answer per problem × model, read by every analysis
  evaluation/    example_check.py (the example check), paired.py (bootstrap CIs), dataset joins, metrics
  risk/          TF-IDF risk predictor; learned-router baselines; prompt embeddings
  calibration/   the (F+1)/(k+1) threshold rule, global and per group
  cli/           every command below
  config.py      YAML run configurations
  routing/, simulation/, live/, classification/   midterm components (per-group routing,
                 load-aware escalation, traffic simulator, live client, group classifier)
tests/           188 tests
configs/         run configurations (local Ollama, Zaratan, live, mock)
scripts/         Zaratan and Nexus Slurm jobs; benchmark sanity checks
data/labels/     task-group labels; failure taxonomy and the human spot check
data/results/    saved model answers, signals and every analysis output (index: data/results/README.md)
```

**Commands** (`python -m router.cli.<name>`):

| Command | Purpose |
|---|---|
| `run_baseline` | Generate and score both models' answers over a benchmark (needs model servers) |
| `analyze_combined` | Main analysis: every router on the HumanEval + MBPP+ pool |
| `analyze_cost` | GPU time and compute of each router's decisions |
| `analyze_ablations` | With-vs-without table for each component |
| `learning_curve` | Router AUC vs training-set size |
| `analyze_apps` | Routers on APPS, with per-difficulty thresholds |
| `analyze_extensions` | Missed-rescue calibration, answer-confidence cascade, example check without reference validation |
| `plot_report_figures` | The report's figures: problems solved vs share sent to the 7B and vs measured GPU time |
| `eval_example_cascade` | Example check on a single records file |
| `categorize_failures` | Failure taxonomy (LLM judge) and its summary |
| `extract_model_signals` | Hidden states and token log-probabilities from the 1.5B (GPU) |
| `prepare_apps` | One-time APPS filtering and reference validation |
| `rescore_records` | Re-score saved answers after a test-harness change |
| `analyze_routing` | Earlier analysis on HumanEval + original MBPP: TF-IDF, signals, α feasibility |
| `run_live_routing` | Live two-model routing under replayed traffic (2 GPUs) |
| `compute_soft_labels` | Pass rates from multi-sample runs (built, not used in the results) |
| `run_experiment`, `train_risk_predictor`, `calibrate_thresholds`, `train_group_classifier`, `eval_group_classifier_cross_domain`, `generate_demo_data` | Midterm pipeline (see `docs/implementation_notes.md`) |

## 10. Further documentation

- `POST_MIDTERM_PROGRESS.md`: dated log of the work after the midterm, with more detail on each
  analysis.
- `MIDTERM_REPORT.md`: the midterm report (October 2026).
- `docs/implementation_notes.md`: module-by-module notes, including the midterm pipeline
  (group classifier, simulator, load-aware routing).
