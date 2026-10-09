from CMSC848N_final_project.src.router.simulation.traffic import TrafficConfig, generate_arrival_times


def test_arrivals_are_sorted_and_within_duration():
    cfg = TrafficConfig(pattern="normal", duration_s=200.0, normal_rate=1.0, seed=1)
    arrivals = generate_arrival_times(cfg)
    assert arrivals == sorted(arrivals)
    assert all(0 <= t < 200.0 for t in arrivals)


def test_higher_rate_yields_more_arrivals_on_average():
    low_cfg = TrafficConfig(pattern="low", duration_s=2000.0, low_rate=0.2, seed=2)
    normal_cfg = TrafficConfig(pattern="normal", duration_s=2000.0, normal_rate=2.0, seed=2)
    low = generate_arrival_times(low_cfg)
    normal = generate_arrival_times(normal_cfg)
    assert len(normal) > len(low)
    # Roughly matches rate * duration (loose tolerance -- it's a stochastic process).
    assert 0.5 * (0.2 * 2000) < len(low) < 2.0 * (0.2 * 2000)
    assert 0.5 * (2.0 * 2000) < len(normal) < 2.0 * (2.0 * 2000)


def test_bursty_pattern_is_denser_inside_burst_windows():
    cfg = TrafficConfig(
        pattern="bursty",
        duration_s=1200.0,
        bursty_base_rate=0.1,
        bursty_burst_rate=5.0,
        bursty_period_s=120.0,
        bursty_burst_duration_s=20.0,
        seed=3,
    )
    arrivals = generate_arrival_times(cfg)
    in_burst = sum(1 for t in arrivals if (t % cfg.bursty_period_s) < cfg.bursty_burst_duration_s)
    out_burst = len(arrivals) - in_burst
    burst_frac_of_time = cfg.bursty_burst_duration_s / cfg.bursty_period_s  # 1/6 of time
    # Burst windows are 1/6 of total time but should contain the clear
    # majority of arrivals given a 50x rate multiplier.
    assert in_burst > out_burst
    assert in_burst / len(arrivals) > burst_frac_of_time * 3


def test_unknown_pattern_raises():
    import pytest

    with pytest.raises(ValueError):
        generate_arrival_times(TrafficConfig(pattern="unknown"))
