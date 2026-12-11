# Risk-Aware Model Routing — Midterm Report

Akhilesh Puranam, Aadesh Kabra, Harshil Agarwal

> **Midterm snapshot (October 2026), kept for reference.** Statements about the code and
> results describe the project at that time; for example, there was no GPU access and the
> test suite had 91 tests. The current results are in `README.md`, and the module-by-module
> notes this report refers to are now in `docs/implementation_notes.md`.

This report covers: the research question, related work, the implemented
method, preliminary evidence, limitations, and an updated evaluation plan.
`README.md` is the deeper implementation reference (module-by-module, with
the engineering issues found and fixed during this build); this document
is the short version against the midterm rubric.

## 0. Reproducing this submission

```bash
git clone/copy this repo, then:
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
bash scripts/run_demo.sh
```

One command, five steps, ~15 seconds, no GPU. Needs internet on the *first*
run only (downloads HumanEval, ~45KB, and DeepMind's CodeContests test+valid
splits, ~115MB; both cached under `data/` afterward).

**What it does and why**: steps 1, 4, 5 generate+route over **synthetic**
small/large model outputs (`MockModelClient`, no GPU) to demonstrate that
the pipeline mechanics work end-to-end — group classification, risk
prediction, threshold calibration, the 6-baseline × 3-traffic-pattern
comparison. This is pipeline validation, not a result (see §4.2). Step 3 is
different: it evaluates the group classifier (trained on real CodeContests
data in step 2) against real HumanEval reference labels — this is this
project's one piece of real preliminary evidence, and the only part of the
demo whose numbers should be read as a finding (see §4.1). `pytest -q` runs
the 91-test suite covering every module.

**On the problem counts below**: the demo uses 80 of HumanEval's 164
problems (a deliberately small subset so the local demo stays fast; full
164 is what the real Zaratan run in §6 targets). After a 40/30/30
train/calibration/test split, that's 32 training, 24 calibration, and
**24 held-out test problems** — the "24" and "22/24" figures in §4.1 and §5
refer to this test partition, not the full benchmark.

Representative output (step 3, the real part):

```
Reference label distribution: {'arrays_strings': 94, 'math_greedy': 63,
  'dynamic_programming': 6, 'graphs_trees': 1}
Majority-class baseline (always predict 'arrays_strings'): 0.573 accuracy
Out-of-domain (CodeContests -> HumanEval) classifier accuracy: 0.262
  (majority-class baseline was:                                0.573)
Out-of-domain macro F1: 0.167
```

## 1. Research question and scope

**Central question**: can a router keep per-group failure rates on a small
code model within a target, and use large-model GPU idle time to
opportunistically improve quality, while using substantially less
large-model GPU time than always escalating?

**Concrete success criteria** (the proposal left these qualitative):
- **Failure budget**: for any task group, the failure rate among requests
  the router *keeps on the small model* should not exceed a target risk α,
  calibrated per-group via conformal-style calibration (§3). **Planned
  target for the real Zaratan evaluation: α ≈ 0.2**, with {0.1, 0.2, 0.3}
  as a small sweep if time allows. The demo in §4.2 instead uses a relaxed
  α=0.6 purely to get a non-degenerate threshold out of a small, weak-
  signal synthetic calibration set (24 items) — that value is a
  demo convenience, not the research target, and shouldn't be read as one.
- **Quality**: overall pass rate ≥ 90% of always-large's pass rate.
- **Cost**: the plain group-threshold policy should route ≤50% of requests
  to the large model under normal traffic. This is a **cost proxy** —
  % of requests escalated, not a direct measurement of large-model
  GPU-seconds consumed, since generation length/latency varies per
  request; we don't currently report a direct GPU-time/cost metric. The
  load-aware variant is judged on a *different* axis — it adds
  optional escalations on top of the plain policy, so it should use *at
  least* as much large-model traffic, not less; its payoff is better
  quality during idle windows, not lower cost.
- **Semester scope**: HumanEval (164 problems, function-call test harness,
  built and verified) as the execution benchmark; CodeContests as the
  source of real topic-tag labels for the group classifier; one small/large
  open-weight model pair on Zaratan. Live concurrent 2-GPU routing is
  explicitly out of scope unless the work below leaves time — it needs a
  router client that doesn't exist yet, on a shared allocation.

## 2. Related work and citations

Citations verified (title/authors confirmed against the source) before
inclusion here:

| Source | Relationship to our implementation |
|---|---|
| RouteLLM, Ong et al., [arxiv.org/abs/2406.18665](https://arxiv.org/abs/2406.18665) | **Structural inspiration, not reused directly.** RouteLLM learns a router from human preference labels between two models' answers. We use a direct failure-probability classifier trained on executable test outcomes instead — always the plan per our proposal, not a RouteLLM reimplementation. |
| FrugalGPT, Chen et al., [arxiv.org/abs/2305.05176](https://arxiv.org/abs/2305.05176) | **Not implemented.** Its cascade (generate with the cheap model, then decide whether to discard) is a possible future comparison to our pre-generation router; deferred. |
| AutoMix, [automix-llm.github.io](https://automix-llm.github.io/automix/) | **Not implemented.** Cited as related work (self-verification + POMDP routing); not building a POMDP router this semester. |
| Conformal Risk Control, Angelopoulos et al., [arxiv.org/abs/2208.02814](https://arxiv.org/abs/2208.02814) | **Adapted, with a caveat.** CRC proves its risk bound for a *monotone* loss in the threshold; we have not proven "failure rate among what's currently kept small" is monotone here. Our calibration (§3) is an empirical threshold-selection procedure *inspired by* CRC's finite-sample correction, not a certified guarantee. |
| Agent-as-a-Router, Zhou et al., 2026, [arxiv.org/abs/2606.22902](https://arxiv.org/abs/2606.22902) | Routes coding tasks among 8 frontier LLMs and finds that just giving the router per-task-category performance statistics yields a 15.3% relative gain. This independently supports our use of a predicted task group for routing. Unlike our work, it has no calibrated per-group failure bound and does not consider GPU load. |
| Conformal Cascade, Dou et al., 2026, [arxiv.org/abs/2607.25018](https://arxiv.org/abs/2607.25018) | A small→large cascade that escalates when the small model's conformal prediction set contains more than one answer, with a finite-sample coverage guarantee of at least 1−Kα for K tiers. It is limited to multiple-choice questions (the authors leave open-ended generation such as code to future work), decides only after the small model has generated, and its guarantee is over all queries rather than per group. |
| HG-CRC, Salem et al., 2026, [arxiv.org/abs/2607.24562](https://arxiv.org/abs/2607.24562) | The closest work to our per-group threshold calibration. It shows that meeting a risk budget on average does not mean every group meets it (standard CRC exceeds the budget in up to 47% of trials under mild shifts in group mix), and calibrates a threshold per group with a fallback to coarser groups, similar to our fallback to a global threshold. It differs from our setting in that the model abstains rather than escalating to a larger model, groups are known rather than predicted, and the tasks are multiple-choice rather than executable code. |
| RouterWise, Kasnavieh et al., 2026, [arxiv.org/abs/2604.10907](https://arxiv.org/abs/2604.10907) | Shows that on shared GPUs a model's latency depends on the load the routing policy itself creates, and jointly optimizes deployment and routing fractions under a latency target (achievable quality varies by up to 87% across deployment setups on the same cluster). This supports our load-aware escalation, but RouterWise plans offline from profiled latencies rather than reacting per request to the live queue, and has no per-group reliability control. |
| MESS+, Woisetschläger et al., NeurIPS 2025, [arxiv.org/abs/2505.19947](https://arxiv.org/abs/2505.19947) | Routes requests among many models at minimum cost while guaranteeing a minimum satisfaction rate, using a virtual queue to track the constraint (about 2× average cost savings over existing routers). Its queue is a constraint-tracking device rather than real GPU load, and its guarantee covers all requests together rather than each group; we see it as an alternative formulation for future work. |

**Baseline**: six routing policies, all implemented and runnable through
the same simulation path: always-small, always-large, random, one global
threshold, group-specific thresholds, group-specific thresholds with
load-aware escalation.

## 3. Implemented method

Four-stage router, matching the proposal's methodology:

1. **Group classification** (`classification/`): TF-IDF + logistic
   regression predicts one of 5 task groups (dynamic programming,
   graphs/trees, math/greedy, arrays/strings, other) from the problem
   statement alone. Trained on DeepMind CodeContests' real Codeforces tags
   (`cf_tags`), since HumanEval has no built-in tags.
2. **Risk prediction** (`risk/`): TF-IDF + group-one-hot → logistic
   regression predicts P(small model fails), trained on executable test
   outcomes (pass/fail), never a subjective difficulty label.
3. **Threshold calibration** (`calibration/`): per-group and global
   thresholds τ via the CRC-inspired procedure in §2, each the *largest*
   τ (fewest escalations) such that the finite-sample-corrected failure
   rate among calibration points kept small stays ≤ target. Groups with
   too little calibration data fall back to the pooled global threshold.
4. **Load-aware escalation** (`routing/load_aware.py`): required
   escalations (risk > τ) always go through; optional escalations (risk ≤
   τ, but the large model has spare capacity) are admitted only while the
   large model's simulated queue depth is below a target q*, prioritized
   by risk among themselves.

A discrete-event simulation (`simulation/engine.py`) replays each policy's
decisions as a priority multi-server queue for the large model, producing
every metric in §4: pass rate, per-group failure rates, escalation rate,
queue depth, latency percentiles.

## 4. Preliminary evidence

### 4.1 Real: group classifier, in-domain vs. out-of-domain

- **In-domain** (held-out CodeContests test split): **63.4% accuracy,
  0.397 macro-F1**.
- **Out-of-domain** (all 164 HumanEval problems, reference labels):
  **26.2% accuracy, 0.167 macro-F1** — *below* the **57.3% majority-class
  baseline** (always predicting the most common label). A confusion matrix
  shows the specific failure: the classifier predicts `graphs_trees` for
  54/164 problems when only 1 reference-labeled problem actually is one.

**What we can and can't conclude**: this is an observed negative result
against provisional reference labels — accuracy below trivial majority-
class guessing, and reproducible. But it is not independent of the labels'
own reliability (§5), and we have *not* isolated *why* the classifier
transfers poorly. Vocabulary mismatch between competitive-
programming prose (CodeContests) and Python docstrings (HumanEval) is one
plausible explanation; label quality, training-set class imbalance, and
mismatched category definitions between the two labeling schemes are
equally plausible, and this experiment alone doesn't distinguish them.

**On the reference labels**: HumanEval has no tags, so we labeled all 164
problems ourselves (`data/labels/humaneval_groups.json`) — **a single
LLM rating pass, not independently verified**. The distribution is
itself skewed (94 arrays/strings, 63 math/greedy, 6 dynamic programming, 1
graphs/trees), so any accuracy number is dominated by the two largest
classes. **We are asking for a human spot-check of the 7 rare-class
items** before trusting any group-level claim about them:

| task_id | label | function |
|---|---|---|
| HumanEval/39, 46, 55, 63, 114, 130 | dynamic_programming | `prime_fib`, `fib4`, `fib`, `fibfib`, `minSubArraySum`, `tri` |
| HumanEval/129 | graphs_trees | `minPath` |

**Downstream consequence, measured directly**: running the full routing
comparison once with reference labels and once forcing the classifier's
prediction for every item (same calibrated thresholds, same mock pass/fail
data — only group assignment differs), 22/24 test items got a different
group. For the load-aware policy, overall pass rate barely moved (0.525 vs.
0.511) but worst-group failure rate shifted (0.573 vs. 0.589). Classifier
error, propagated through per-group thresholds, is a measurable channel by
which routing quality can degrade even when it looks fine in aggregate —
the actual size of that effect on real data is still unknown.

### 4.2 Pipeline validation (mock data) — explicitly not a result

Steps 1, 4, 5 of the demo run the full pipeline — risk prediction,
calibration, routing, load-aware escalation, traffic simulation, the
6-baseline comparison — on **synthetic** small/large outputs (small model
correct 45% of the time, large 88%, independent of problem content, so
risk-model AUC on this data is ≈0.50/chance by construction). This
validates that the mechanism is wired correctly (3-way train/calibration/
test split with no leakage, the "failure rate among kept-small items" vs.
"final outcome failure rate" distinction, failure-example extraction, all
6 baselines × 3 traffic patterns running without error and producing
internally consistent output — e.g. policies that don't route by group
report *identical* metrics whether using reference or predicted labels, as
they should). **It is not evidence that the router works** — it shows the
pipeline runs end-to-end and passes the consistency checks we implemented
(matching splits, identical-outcomes-same-bucket invariants, no crashes
across 6 baselines × 3 traffic patterns). That is necessary but not
sufficient for trusting real Zaratan numbers (§6) — passing our own checks
is not a proof of correctness, only evidence against the specific failure
modes we thought to test for. Several real bugs in this
apparatus were found and fixed while building this validation (tied-score
threshold handling, time-weighted queue-depth accounting, a group-
rebucketing confound between the two comparison arms, model-call failures
being scored as coding failures, threshold/budget fallback defaults); see
README.md §4.1 and §6 for the specifics.

## 5. Limitations

- **Group classifier training data is small** (282 CodeContests rows, test+
  valid splits only — the full 39-shard train set wasn't pulled down for
  this dev machine) and **generalizes poorly out-of-domain** (§4.1) — the
  single largest validated risk going into real Zaratan runs.
- **Reference HumanEval labels are single-rater, unverified** — 7 rare-
  class items specifically need a human check (§4.1).
- **No real model generations yet.** No GPU access during this build
  cycle; everything in §4.2 is synthetic. `OpenAICompatibleClient` is
  written for a real vLLM endpoint but has never been exercised against
  one.
- **The CRC-style calibration has no proven guarantee** here (§2) —
  treat it as a threshold-selection heuristic, not a certified bound,
  until the monotonicity question is resolved.
- **The traffic/queue simulation is modeled, not measured**: `concurrency`
  is a simple server-slot count, not real vLLM batching, and replayed
  latencies come from sequential (not concurrent) generation calls.
  "Simulated GPU utilization," never measured hardware utilization.
- **Small effective sample size.** With only 24 distinct test problems
  once split, the traffic simulation's "hundreds of requests" come from
  sampling those 24 with replacement — more simulated queueing load, not
  more independent evidence about task quality. Per-group numbers should
  be read against n≈24 (and much smaller per rare group), not against the
  simulated request count.
- **Known, deferred robustness gaps** in the execution harness and model
  client (e.g., an adversarial candidate that exits before its tests run
  would score as passing; a malformed API response could crash a run)
  are real but require unlikely/adversarial inputs for a cooperative
  instruct model — documented in README.md, not fixed for this submission
  since they don't affect any evidence reported here.

## 6. Updated evaluation plan

**Pipeline**: small Zaratan pilot → real model outcomes → retrain risk
predictor + recalibrate thresholds → held-out comparison. Each stage gates
the next; we don't move to the full run until the pilot's plumbing is
confirmed against real vLLM output.

**Metrics** (per baseline × traffic pattern): overall pass rate and gap to
always-large; per-group "kept-small" failure rate (what calibration
controls) reported separately from final-outcome failure rate (realized
quality, includes large-model failures); worst-group rate and count of
groups over budget; % routed to large (a **cost proxy** — request count,
not measured GPU-seconds, per §1); missed-escalation, double-failure, and
harmful-escalation counts with concrete examples; simulated GPU
utilization, throughput, queue depth, latency percentiles (labeled as
modeled, not measured, per §5).

**Resource budget**: 164 problems × 2 models × 1 sample ≈ 328 generations.
At 10-30s/generation on one A100 for a 1.5B/7B pair, pure generation time
is ≈0.9-2.7 GPU-hours; with model-loading overhead, a conservative budget
is **~2-3.5 GPU-hours** for the full labeling run — within "start with one
A100" from the class allocation rules. `scripts/zaratan/run_baseline.slurm`
implements this as one sequential 1-GPU job (small, then large).

**Top risks, ranked**:
1. Group classifier generalization (§4.1, §5) — top priority to address,
   not just monitor.
2. No GPU access yet — real results are gated on actually running Zaratan.
3. HumanEval's group imbalance and small test-set size (§5) — rare-group
   thresholds will stay low-confidence; we'll report them as such rather
   than suppress or fabricate balance.
4. CRC guarantee unproven (§5).
5. Reference labels unverified for 7 rare items (§4.1, §5).

**Dated milestones** (relative to 2026-10-08 — adjust to the real course
calendar):
- **~Oct 15**: small Zaratan **pilot** — a subset of HumanEval (e.g. 20-30
  problems), both models, confirming the real vLLM round-trip, extraction,
  and scoring work end-to-end before spending the full budget.
- **~Oct 20**: full 164-problem run via `run_baseline.slurm`, replacing
  the synthetic `baseline.jsonl`.
- **~Oct 27**: retrain `RiskPredictor` and recalibrate thresholds on real
  outcomes; re-run `run_experiment` (both reference- and predicted-label
  arms) for the first real held-out comparison.
- **~Nov 10**: address the group-classifier generalization risk directly —
  more CodeContests training data and/or HumanEval-domain supervision; get
  the human spot-check on the 7 rare-class labels; re-run the cross-domain
  evaluation and report whether it improved.
- **~Nov 24**: scope whether a live 2-GPU concurrent-serving experiment is
  feasible for the final deliverable, given the above.

**Held-out protection (a standing rule, not a one-time step)**: every time
the classifier, its training data, or the reference labels change (Oct
27's retrain, Nov 10's added supervision, or any later iteration), the
change may only use TRAIN-partition data — never calibration or test. The
classifier, label set, and thresholds must be frozen *before* each
test-partition evaluation that follows it; a result from a test partition
the current classifier version has already been tuned against doesn't
count as held-out evidence.
