"""Analysis utilities that turn raw per-episode training results into
the compact summaries fed to the LLM (Fig. 4's "Data analysis
content") and into the paper's Section 4.4 learning-efficiency metrics
(Eqs. 27-29).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TrendSummary:
    slope: float
    correlation: float  # correlation of the series against episode index
    trend: str  # "Increasing" | "Decreasing" | "Flat"
    stability: str  # "Stable" | "Unstable"


def summarize_series(values: list[float], stability_threshold: float = 0.5) -> TrendSummary:
    """Slope (linear trend) + correlation-based stability, matching the
    "Trend / Stability" fields shown in Fig. 4's example output."""
    n = len(values)
    if n < 2:
        return TrendSummary(slope=0.0, correlation=0.0, trend="Flat", stability="Stable")
    x = np.arange(n, dtype=float)
    y = np.asarray(values, dtype=float)
    slope = float(np.polyfit(x, y, 1)[0])
    if np.std(y) < 1e-9:
        corr = 0.0
    else:
        corr = float(np.corrcoef(x, y)[0, 1])
    trend = "Increasing" if slope > 1e-6 else ("Decreasing" if slope < -1e-6 else "Flat")
    # Normalize slope by series scale to judge stability (small relative
    # drift + low residual scatter -> "Stable").
    scale = max(1e-6, float(np.mean(np.abs(y))))
    residual = y - (slope * x + np.polyfit(x, y, 1)[1])
    rel_noise = float(np.std(residual)) / scale
    stability = "Stable" if rel_noise < stability_threshold else "Unstable"
    return TrendSummary(slope=slope, correlation=corr, trend=trend, stability=stability)


def build_training_summary(
    rewards: list[float], makespans: list[float], tardiness: list[float]
) -> dict:
    """Matches Fig. 4's "Example of output content":
    {'Reward': 'Trend: ..., Stability: ...', 'Makespan': ..., 'Tardiness': ...}
    """
    out = {}
    for name, series in (("Reward", rewards), ("Makespan", makespans), ("Tardiness", tardiness)):
        s = summarize_series(series)
        out[name] = f"Trend: {s.trend}, Stability: {s.stability}"
    return out


def evaluation_score(rewards: list[float], makespans: list[float], tardiness: list[float]) -> float:
    """Scalar score used by the greedy exploitation selector (Algorithm 3)
    to rank historical state/reward definitions: rewards increasing +
    reward series stable is good; makespan/tardiness decreasing + stable
    is good."""
    r = summarize_series(rewards)
    m = summarize_series(makespans)
    t = summarize_series(tardiness)

    def dir_score(trend: str, want_increase: bool) -> float:
        if trend == "Flat":
            return 0.0
        good = (trend == "Increasing") == want_increase
        return 1.0 if good else -1.0

    def stab_score(stability: str) -> float:
        return 1.0 if stability == "Stable" else -0.5

    score = (
        dir_score(r.trend, want_increase=True) + stab_score(r.stability)
        + dir_score(m.trend, want_increase=False) + stab_score(m.stability)
        + dir_score(t.trend, want_increase=False) + stab_score(t.stability)
    )
    return float(score)


# --- Section 4.4 metrics (Eqs. 27-29) -------------------------------------

def sample_efficiency(rewards_per_episode: list[float], steps_per_episode: list[int], threshold_frac: float = 0.8) -> float:
    """Eq. (27): T_80% * steps_per_iteration, i.e. total environment steps
    needed to first reach `threshold_frac` of the max observed return."""
    if not rewards_per_episode:
        return float("nan")
    max_r = max(rewards_per_episode)
    target = threshold_frac * max_r
    cumulative_steps = 0
    for r, steps in zip(rewards_per_episode, steps_per_episode):
        cumulative_steps += steps
        if r >= target:
            return float(cumulative_steps)
    return float(cumulative_steps)  # never reached threshold within the run


def convergence_iteration(rewards_per_episode: list[float], window: int = 5, rel_tol: float = 0.02) -> int:
    """Practical stand-in for Eq. (28)'s theoretical convergence bound:
    first iteration z such that |r_{z+1} - r_z| stays below `rel_tol` of
    the running mean for `window` consecutive episodes."""
    n = len(rewards_per_episode)
    if n < window + 1:
        return n
    for z in range(n - window):
        seg = rewards_per_episode[z : z + window + 1]
        deltas = [abs(seg[i + 1] - seg[i]) for i in range(len(seg) - 1)]
        scale = max(1e-6, abs(np.mean(seg)))
        if all(d / scale < rel_tol for d in deltas):
            return z
    return n


def correlation_coefficient(x: list[float], y: list[float]) -> float:
    """Eq. (29): Pearson correlation between an LLM-derived feature
    series X (e.g. the potential-function values) and actual rewards Y."""
    if len(x) < 2 or len(y) < 2:
        return 0.0
    x_arr, y_arr = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if np.std(x_arr) < 1e-9 or np.std(y_arr) < 1e-9:
        return 0.0
    return float(np.corrcoef(x_arr, y_arr)[0, 1])
