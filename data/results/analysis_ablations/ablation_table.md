Ablations on 542 problems (164 HumanEval + 378 MBPP+), 20 random 40/30/30 train/calib/test splits (163 test problems each), alpha = 0.2; each cell is B (without the component) → A (with it), mean over splits, and intervals are 95% paired bootstrap intervals over problems.

| Row | Component tested (B → A) | Problems solved | A − B solved, pts [95% CI] | CI excludes 0? | Sent to 7B | GPU time vs always-7B | A − B GPU time, pts [95% CI] | Retained failure (splits > α) |
|---|---|---|---|---|---|---|---|---|
| 1 | Pre-generation signal: TF-IDF text predictor → hidden-state probe | 76.7% → 74.9% | -1.53 [-3.25, +0.23] | no | 89.9% → 62.8% | 93.7% → 80.1% | -13.67 [-16.48, -10.90] | 0.237 (67%); keeps none in 5/20 → 0.201 (45%) |
| 1b | Same, at a fixed 30% sent to the 7B (no threshold) | 67.1% → 68.7% | +1.56 [-0.28, +3.47] | no | 30.1% → 30.1% | 58.3% → 61.2% | +3.78 [+0.73, +7.07] | 0.354 (100%) → 0.304 (100%) |
| 2 | Example check after the probe: probe alone → probe, then check | 74.9% → 76.3% | +1.11 [-1.28, +3.53] | no | 62.8% → 27.2% | 80.1% → 68.3% | -12.73 [-17.91, -7.44] | 0.201 (45%) → 0.174 (15%) |
| 3 | Probe in front of the check: check alone → probe, then check | 76.3% → 76.3% | -0.06 [-0.36, +0.15] | no | 25.8% → 27.2% | 68.3% → 68.3% | -0.37 [-1.54, +0.66] | 0.177 (15%) → 0.174 (15%) |
| 4 | Confidence features: check alone → check + confidence | 76.3% → 75.4% | -0.88 [-1.54, -0.32] | yes, A lower | 25.8% → 24.7% | 68.3% → 67.2% | -1.22 [-2.47, -0.15] | 0.177 (15%) → 0.190 (40%) |
| 5a | Per-group thresholds (probe): global → per group | 74.9% → 74.6% | -0.34 [-0.89, +0.16] | no | 62.8% → 61.8% | 80.1% → 79.4% | -0.62 [-1.33, +0.06] | 0.201 (45%) → 0.209 (50%) |
| 5b | Per-group thresholds (check + confidence): global → per group | 75.4% → 75.3% | -0.10 [-0.67, +0.45] | no | 24.7% → 27.6% | 67.2% → 70.1% | +2.90 [+1.74, +4.22] | 0.190 (40%) → 0.192 (50%) |
| 6a | +1 correction (probe): F/k → (F+1)/(k+1) | 74.6% → 74.9% | +0.29 [+0.01, +0.59] | yes, A higher | 60.2% → 62.8% | 78.6% → 80.1% | +1.59 [+1.11, +2.15] | 0.209 (50%) → 0.201 (45%) |
| 6b | +1 correction (check + confidence): F/k → (F+1)/(k+1) | 75.3% → 75.4% | +0.14 [+0.03, +0.30] | yes, A higher | 24.4% → 24.7% | 66.8% → 67.2% | +0.47 [+0.11, +1.08] | 0.194 (45%) → 0.190 (40%) |

Row 7, load-aware escalation (read from the live 2-GPU run, not recomputed). Different pool: humaneval + mbpp, 338 test problems from one split, TF-IDF predictor with per-group thresholds; one run per traffic pattern, so no interval. B = group_threshold, A = group_threshold_load_aware; both replay the same request stream.

| Traffic | Requests | Problems solved | Sent to 7B | p95 latency | Optional escalations in A | Requests only A solved / only B solved |
|---|---|---|---|---|---|---|
| low | 133 | 78.2% → 78.9% | 90.2% → 100.0% | 2.16 s → 2.16 s | 13 | 2 / 1 |
| normal | 558 | 79.2% → 78.5% | 90.0% → 99.6% | 1.82 s → 1.97 s | 54 | 3 / 7 |
| bursty | 670 | 79.3% → 78.7% | 89.9% → 94.3% | 1.85 s → 1.85 s | 30 | 2 / 6 |

Notes:
- Groups: HumanEval reference labels; MBPP+ tasks take the original-MBPP label of the same task number. 7 pool problems have no label (MbppPlus/2, MbppPlus/3, MbppPlus/4, MbppPlus/6, MbppPlus/7, MbppPlus/8, MbppPlus/9; MBPP task numbers 1-10 are the paper's few-shot examples and were never labeled) and use "other". Pool groups: arrays_strings 318, math_greedy 189, dynamic_programming 27, other 7, graphs_trees 1.
- Per-group thresholds (min 20 calib problems per group, else the global one): 2 groups got their own threshold in each split (arrays_strings, math_greedy); every other group uses the global threshold. Retained failure within those groups, mean over splits (share of splits > alpha), global → per group: probe arrays_strings 0.195 (55%), math_greedy 0.211 (55%) → arrays_strings 0.195 (55%), math_greedy 0.206 (63%); check + confidence arrays_strings 0.164 (20%), math_greedy 0.214 (60%) → arrays_strings 0.180 (45%), math_greedy 0.173 (45%).
- TF-IDF row: midterm RiskPredictor refit per split on the probe's training problems (pool train + 589 original-MBPP problems not in MBPP+). Test AUC: TF-IDF 0.606, probe 0.714. Where no TF-IDF threshold passes the rule on calib it escalates everything (keeps none); its retained failure and share over alpha are over the other splits. Trained on pool train only, TF-IDF solves 76.3% and sends 95.8% to the 7B (AUC 0.591).
- Row 1b sends the top 30% by score to the 7B on every split, so retained failure there is not calibrated to alpha. Its GPU-time gap is not about the share: the problems the probe escalates get longer 7B answers (1.05 s per 7B call vs 0.98 s for TF-IDF's), and the probe pays its prompt pass.
- GPU time: measured per-request latency on one A100 per model (cli.analyze_cost): a post-generation router pays for both models when it escalates; a router using the probe pays a 1.5B prompt pass on problems sent straight to the 7B. Retained failure = share of the problems kept on the 1.5B that it fails; in brackets the share of splits where that exceeds alpha = 0.2.
- Row 7: answers were generated live, so an outcome can differ between the two policies without a routing change: 4 of the 21 requests one policy solved and the other did not went to the same model under both.
- Row 7 in the simulator (zaratan_t0_he_mbpp_experiment_report.json, simulated queueing): solved low 77.2% → 77.6%, to 7B 89.7% → 100.0%; normal 80.3% → 80.3%, to 7B 90.0% → 90.1%; bursty 80.4% → 80.4%, to 7B 89.6% → 89.7%.
