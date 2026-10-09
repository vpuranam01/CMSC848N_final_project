"""Synthetic request-arrival streams for the three controlled traffic
patterns the proposal evaluates under: low, normal, bursty.

Arrivals are a Poisson process at a given rate; "bursty" alternates
between a base rate and a short high-rate window on a fixed period, e.g.
calm for 100s then a 20s spike, repeating -- enough to exercise the
load-aware admission rule (routing.load_aware) without needing a real
traffic trace.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TrafficConfig:
    pattern: str  # "low" | "normal" | "bursty"
    duration_s: float = 600.0
    seed: int = 0

    low_rate: float = 0.5
    normal_rate: float = 2.0
    bursty_base_rate: float = 1.0
    bursty_burst_rate: float = 8.0
    bursty_period_s: float = 120.0
    bursty_burst_duration_s: float = 20.0


def _poisson_arrivals(rate_per_s: float, duration_s: float, rng: np.random.Generator) -> list[float]:
    arrivals = []
    t = 0.0
    while True:
        t += rng.exponential(1.0 / rate_per_s)
        if t >= duration_s:
            break
        arrivals.append(t)
    return arrivals


def _bursty_arrivals(cfg: TrafficConfig, rng: np.random.Generator) -> list[float]:
    arrivals = []
    t = 0.0
    while True:
        cycle_pos = t % cfg.bursty_period_s
        rate = cfg.bursty_burst_rate if cycle_pos < cfg.bursty_burst_duration_s else cfg.bursty_base_rate
        t += rng.exponential(1.0 / rate)
        if t >= cfg.duration_s:
            break
        arrivals.append(t)
    return arrivals


def generate_arrival_times(cfg: TrafficConfig) -> list[float]:
    rng = np.random.default_rng(cfg.seed)
    if cfg.pattern == "low":
        return _poisson_arrivals(cfg.low_rate, cfg.duration_s, rng)
    if cfg.pattern == "normal":
        return _poisson_arrivals(cfg.normal_rate, cfg.duration_s, rng)
    if cfg.pattern == "bursty":
        return _bursty_arrivals(cfg, rng)
    raise ValueError(f"Unknown traffic pattern: {cfg.pattern!r}")
