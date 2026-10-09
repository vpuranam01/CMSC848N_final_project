from CMSC848N_final_project.src.router.evaluation.baselines import align_to_arrivals, build_baselines, run_baseline
from CMSC848N_final_project.src.router.evaluation.dataset import EvalItem

DP = "dynamic_programming"
ARR = "arrays_strings"

RISKS = [0.9, 0.8, 0.3, 0.1, 0.7, 0.6, 0.2, 0.1]
GROUPS = [DP, DP, DP, DP, ARR, ARR, ARR, ARR]

ITEMS = [
    EvalItem(f"t{i}", f"text {i}", None, small_passed=False, large_passed=True,
              small_latency_s=1.0, large_latency_s=1.0)
    for i in range(8)
]


def test_always_small_never_requires_escalation():
    specs = build_baselines(global_tau=0.5, group_thresholds={DP: 0.5, ARR: 0.5})
    required = specs["always_small"].compute_required(RISKS, GROUPS)
    assert required == [False] * 8


def test_always_large_always_requires_escalation():
    specs = build_baselines(global_tau=0.5, group_thresholds={DP: 0.5, ARR: 0.5})
    required = specs["always_large"].compute_required(RISKS, GROUPS)
    assert required == [True] * 8


def test_random_respects_probability_within_tolerance():
    specs = build_baselines(global_tau=0.5, group_thresholds={}, random_p=0.3, random_seed=0)
    big_risks = [0.5] * 5000
    big_groups = [DP] * 5000
    required = specs["random"].compute_required(big_risks, big_groups)
    rate = sum(required) / len(required)
    assert 0.25 < rate < 0.35


def test_global_vs_group_threshold_disagree_as_expected():
    specs = build_baselines(global_tau=0.75, group_thresholds={DP: 0.5, ARR: 0.65})
    global_required = specs["global_threshold"].compute_required(RISKS, GROUPS)
    group_required = specs["group_threshold"].compute_required(RISKS, GROUPS)

    assert global_required == [True, True, False, False, False, False, False, False]
    assert group_required == [True, True, False, False, True, False, False, False]
    # They disagree exactly on item 4 (risk 0.7: > group ARR threshold 0.65, but <= global 0.75).
    disagreements = [i for i in range(8) if global_required[i] != group_required[i]]
    assert disagreements == [4]


def test_run_baseline_always_large_escalates_every_request():
    specs = build_baselines(global_tau=0.5, group_thresholds={DP: 0.5, ARR: 0.5})
    arrival_times = [float(i) for i in range(8)]
    item_order = align_to_arrivals(len(ITEMS), len(arrival_times))
    outcomes, metrics = run_baseline(
        specs["always_large"], ITEMS, RISKS, GROUPS, arrival_times, item_order, concurrency=8
    )
    assert all(o.escalated for o in outcomes)
    assert metrics.n_escalated == 8
    assert all(o.passed is True for o in outcomes)  # large_passed=True for every synthetic item


def test_load_aware_variant_escalates_more_than_plain_threshold_when_all_below_threshold():
    # Every risk is below both thresholds, so plain group_threshold (no
    # load-aware slack) should escalate nobody, while the load-aware
    # variant should optionally escalate some since the GPU is idle.
    specs = build_baselines(
        global_tau=0.5,
        group_thresholds={DP: 0.95, ARR: 0.95},
        load_aware_target_depth=4,
    )
    arrival_times = [float(i) for i in range(8)]
    item_order = align_to_arrivals(len(ITEMS), len(arrival_times))

    _, plain_metrics = run_baseline(
        specs["group_threshold"], ITEMS, RISKS, GROUPS, arrival_times, item_order, concurrency=8
    )
    _, load_aware_metrics = run_baseline(
        specs["group_threshold_load_aware"],
        ITEMS,
        RISKS,
        GROUPS,
        arrival_times,
        item_order,
        concurrency=8,
    )

    assert plain_metrics.n_escalated == 0
    assert load_aware_metrics.n_escalated > 0
