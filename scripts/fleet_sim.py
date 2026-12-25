#!/usr/bin/env python3
"""Trace-driven, deterministic fleet routing & execution simulator (T131 agy-fleet).

Pure Python 3.9+ standard library. Zero external dependencies.

Calibrates per-pool empirical distributions directly from anonymized agent traces
(right-censored Kaplan-Meier completion times, separate true-stall rates, warm vs
cold KV-cache hit rates & prefill penalties, token-based API-equivalent costs,
Bayesian-shrunk clean rates, and multi-subscription 5h/weekly quota envelopes),
then evaluates 6 routing/execution policies on identical seeded task streams
(common random numbers) plus timeout and quota-pressure sensitivity sweeps.

Usage:
    python3 scripts/fleet_sim.py --traces data/anonymized_runs.jsonl \
        --out data/sim_results.json --seeds 20 --tasks 500
    python3 scripts/fleet_sim.py --self-test
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import heapq
import json
import math
import os
import random
import statistics
import sys
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Frozen constants & policy registry
# ---------------------------------------------------------------------------

POLICIES: Tuple[str, ...] = (
    "api_price_greedy",
    "round_robin_fixed",
    "static_best_pool",
    "quota_fixed_tmo",
    "fleet_no_cache_affinity",
    "agy_fleet_full",
)

SWEEP_POLICIES: Tuple[str, ...] = (
    "api_price_greedy",
    "static_best_pool",
    "quota_fixed_tmo",
    "agy_fleet_full",
)

TIMEOUT_SWEEP_FIXED: Tuple[int, ...] = (120, 180, 240, 300, 450, 600, 900)
QUOTA_SWEEP_MULTIPLIERS: Tuple[float, ...] = (0.6, 0.8, 1.0, 1.25, 1.5)

MIN_POOL_N = 10
SHRINKAGE_KAPPA = 10.0
SPECIALTY_KAPPA = 5.0
CACHE_DISCOUNT = 0.90  # cached input tokens cost 10% of uncached input tokens
DEFAULT_WARM_HIT = 0.90
DEFAULT_COLD_HIT = 0.15
DEFAULT_OVERCLAIM_RATE = 0.222  # P(defective | claimed_clean), summary recent-200 12/54
DEFAULT_ORCHESTRATOR_STRICTER_RATE = 7.0 / 22.0  # P(truly_clean | claimed_not_clean), summary 7/(84-62)
DEFAULT_CROSS_FAMILY_CATCH = 0.85
FIXED_TIMEOUT_S = 300.0
DYNAMIC_BASE_TIMEOUT_S = 300.0
DYNAMIC_MAX_TIMEOUT_S = 900.0
DYNAMIC_MODE_ASSUMPTION = (
    "Activity-renewal simplification: non-stalled attempts emit heartbeat/activity signals at least "
    "every 300s and may renew to the 900s hard ceiling; stalled attempts stop activity and are "
    "killed after 120s without progress. No separate stochastic heartbeat-gap process is calibrated."
)
STALL_PROGRESS_AGE_KILL_S = 120.0
PEAK_LATENCY_MULT = 1.35
CACHE_TTL_S = 900.0
BURST_WINDOW_S = 5.0 * 3600.0
WEEKLY_WINDOW_S = 7.0 * 24.0 * 3600.0
FIRST_RESET_S = 48.0 * 3600.0  # 2-day burn-in before first weekly reset
HORIZON_S = FIRST_RESET_S + 7.0 * 24.0 * 3600.0  # 9 days: burn-in + 1 full measured week
URGENCY_WINDOW_S = 24.0 * 3600.0
MAX_QUOTA_WAIT_S = 3600.0
START_HOUR_UTC = 8
BURST_HEADROOM_MULT = 2.5   # pool can absorb 2.5x its balanced 5h share (or empirical peak)
WEEKLY_HEADROOM_MULT = 1.10  # 1.0x balanced load uses ~91% of weekly quota, leaving surplus
MIN_TASKS_PER_5H = 8.0
COLD_PREFILL_TOKENS_PER_S = 2500.0  # standard cold KV prefill throughput
MEAN_TURNS_PER_TASK = 1.70          # 0.45*1 + 0.40*2 + 0.15*3
RETRY_ROUND_OVERHEAD = 1.12         # empirical rework/timeout retry multiplier

COMPLETION_EXIT_CLASSES = frozenset({"ok", "ok_extended"})
ACTIVE_TIMEOUT_CLASSES = frozenset(
    {"timeout_generating", "timeout_working", "timeout_in_tool"}
)
CENSORED_EXIT_CLASSES = ACTIVE_TIMEOUT_CLASSES | frozenset({"running"})
QUALITY_CODING_ROLES = frozenset({"project-coding", "fast-task"})
QUALITY_OUTCOMES = frozenset({"clean", "rework", "takeover", "fail"})
KNOWN_EXIT_CLASSES = frozenset(
    {
        "ok",
        "ok_extended",
        "timeout_generating",
        "timeout_working",
        "timeout_in_tool",
        "timeout_stalled",
        "quota",
        "error",
        "lost",
        "running",  # still in-flight at trace export -> right-censored at duration_s
    }
)
COLD_SESSION_MODES = frozenset(
    {"cold", "new", "first", "start", "cold_start", "fresh", "single", "none"}
)
WARM_SESSION_MODES = frozenset(
    {"warm", "continue", "continued", "resume", "resumed", "followup", "follow_up", "multi"}
)

# Student t two-sided 97.5% critical values for df = 1..30 (df > 30 -> 1.96).
T_CRIT_975: Dict[int, float] = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
    8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
    15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080,
    22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048,
    29: 2.045, 30: 2.042,
}


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return default
    try:
        out = float(val)
    except (TypeError, ValueError):
        return default
    if math.isnan(out) or math.isinf(out):
        return default
    return out


def mean(xs: Sequence[float]) -> float:
    return statistics.fmean(xs) if xs else 0.0


def sample_std(xs: Sequence[float]) -> float:
    return statistics.stdev(xs) if len(xs) >= 2 else 0.0


def quantile(sorted_xs: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile on an already-sorted non-empty sequence."""
    if not sorted_xs:
        return 0.0
    if len(sorted_xs) == 1:
        return float(sorted_xs[0])
    pos = clamp(q, 0.0, 1.0) * (len(sorted_xs) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_xs) - 1)
    frac = pos - lo
    return float(sorted_xs[lo] * (1.0 - frac) + sorted_xs[hi] * frac)


def normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def normal_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def normal_ppf(p: float) -> float:
    """Acklam's inverse standard normal CDF (max abs error ~1.15e-9)."""
    p = clamp(p, 1e-12, 1.0 - 1e-12)
    a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
    b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00)
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
        ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
    )


def normal_from_u(u: float) -> float:
    return normal_ppf(clamp(u, 1e-9, 1.0 - 1e-9))


def t_crit_975(df: int) -> float:
    if df <= 0:
        return float("nan")
    return T_CRIT_975.get(df, 1.96)


def engineering_utility_v2(q: float, t_s: float, c_usd: float) -> float:
    """Exact frozen v2 utility formula from agy-fleet.

    U = clamp[0, 100](Q * (100 - 100 * 0.09 * t / (t + 600)
                              - 100 * 0.06 * c / (c + 5)))
    Q = 1.0 (R1), 0.85 (R2), 0.70 (R3), 0.0 (fail/killed); t in seconds, c in USD.
    """
    if q <= 0.0:
        return 0.0
    t = max(0.0, float(t_s))
    c = max(0.0, float(c_usd))
    time_pen = 100.0 * 0.09 * t / (t + 600.0)
    cost_pen = 100.0 * 0.06 * c / (c + 5.0)
    return clamp(q * (100.0 - time_pen - cost_pen), 0.0, 100.0)


def effective_input_tokens(in_total: float, hit_frac: float) -> float:
    """Uncached-equivalent input tokens under the standard 90% cache discount."""
    h = clamp(hit_frac, 0.0, 1.0)
    return max(0.0, in_total) * (1.0 - CACHE_DISCOUNT * h)


def normalize_hit_pct(val: Any) -> Optional[float]:
    v = safe_float(val)
    if v is None:
        return None
    if v > 1.5:  # stored as 0..100 percentage
        v = v / 100.0
    return clamp(v, 0.0, 1.0)


def normalize_tier(val: Any) -> str:
    s = str(val if val is not None else "medium").strip().lower()
    if s in {"low", "simple", "easy", "t1", "l1", "tier1", "tier_1", "1"}:
        return "low"
    if s in {"high", "hard", "complex", "t3", "l3", "l4", "t4", "tier3", "tier_3", "tier4", "3", "4"}:
        return "high"
    return "medium"


def model_family(pool: str, model: str) -> str:
    text = f"{pool} {model}".lower()
    for fam, keys in (
        ("anthropic", ("claude", "anthropic", "sonnet", "opus", "haiku")),
        ("openai", ("gpt", "openai", "o1", "o3", "o4", "codex", "pi-ultra", "gpt-pi", "gpt-omp")),
        ("moonshot", ("kimi", "moonshot")),
        ("google", ("gemini", "google", "agy-3p", "agy")),
        ("muse", ("muse",)),
        ("pi", ("pi",)),
    ):
        if any(k in text for k in keys):
            return fam
    return pool.lower()


# ---------------------------------------------------------------------------
# Core data structures
# ---------------------------------------------------------------------------


@dataclass
class RunRecord:
    pool: str
    agent_id: str
    model: str
    role: str
    specialty: str
    complexity_tier: str
    session_mode: str
    duration_s: float
    exit_class: str
    warm_cache_hit_pct: Optional[float]
    cost_api_eq: float
    in_uncached: float
    cache_read: float
    in_total: float
    context_tokens: float
    out: float
    timeout_mode: str
    base_timeout_s: float
    max_timeout_s: float
    timeout_extensions: int
    extended_s: float
    last_progress_age_s: float
    outcome: Optional[str]
    outcome_source: str
    rel_ts_s: float
    hour_utc: int


@dataclass
class KMSurvival:
    """Terminal-event Kaplan-Meier curve with a censored-lognormal tail.

    Event 1 is a clean completion and event 2 is a competing operational/quota
    termination. Both remove a run from the event-free risk set; only active
    timeouts and still-running traces are right-censored.
    """

    times: List[float]  # [0.0, t_1, ..., t_m]
    surv: List[float]   # [1.0, S(t_1), ..., S(t_m)], non-increasing
    n_events: int
    n_censored: int
    mu: float
    sigma: float
    n_competing: int = 0
    tail_family: str = "lognormal_censored_mle"

    def s_at(self, t: float) -> float:
        if t <= 0.0:
            return 1.0
        idx = bisect.bisect_right(self.times, t) - 1
        t_max = self.times[-1]
        if t <= t_max:
            return self.surv[max(0, min(idx, len(self.surv) - 1))]
        s_max = self.surv[-1]
        if s_max <= 0.0:
            return 0.0
        if self.tail_family == "exponential_zero_events":
            rate = math.exp(-self.mu)  # mu stores log(mean)
            return clamp(s_max * math.exp(-rate * (t - t_max)), 0.0, 1.0)
        sf_max = normal_sf((math.log(t_max) - self.mu) / self.sigma)
        sf_t = normal_sf((math.log(t) - self.mu) / self.sigma)
        return clamp(s_max * sf_t / max(sf_max, 1e-300), 0.0, s_max)

    def median_s(self) -> float:
        return self.quantile_s(0.50)

    def p90_s(self) -> float:
        return self.quantile_s(0.90)

    def quantile_s(self, q: float) -> float:
        target = 1.0 - q
        for t, s in zip(self.times[1:], self.surv[1:]):
            if s <= target + 1e-12:
                return t
        s_max = self.surv[-1]
        if s_max <= target + 1e-12:
            return self.times[-1]
        if self.tail_family == "exponential_zero_events":
            rate = math.exp(-self.mu)  # mu stores log(mean)
            return self.times[-1] - math.log(max(target, 1e-12) / s_max) / max(rate, 1e-9)
        s_lognorm_max = normal_sf((math.log(self.times[-1]) - self.mu) / self.sigma)
        p_lognorm = s_lognorm_max * (target / s_max)
        return math.exp(self.mu + self.sigma * normal_ppf(1.0 - p_lognorm))

    def sample(self, u: float) -> float:
        """Inverse-CDF sample: exact KM steps up to max observed time, smooth tail beyond."""
        u = clamp(u, 0.0, 1.0 - 1e-12)
        target = 1.0 - u
        s_max = self.surv[-1]
        if target >= s_max - 1e-12:
            # First index i >= 1 with surv[i] <= target (surv is non-increasing).
            lo, hi = 1, len(self.surv) - 1
            ans = hi
            while lo <= hi:
                mid = (lo + hi) // 2
                if self.surv[mid] <= target + 1e-12:
                    ans = mid
                    hi = mid - 1
                else:
                    lo = mid + 1
            return self.times[ans]
        if self.tail_family == "exponential_zero_events":
            rate = math.exp(-self.mu)
            return self.times[-1] + (-math.log(target / s_max) / max(rate, 1e-9))
        s_lognorm_max = normal_sf((math.log(self.times[-1]) - self.mu) / self.sigma)
        p_lognorm = s_lognorm_max * (target / s_max)
        t = math.exp(self.mu + self.sigma * normal_ppf(1.0 - p_lognorm))
        return max(t, self.times[-1])


@dataclass
class PoolModel:
    name: str
    family: str
    n_runs: int
    exit_counts: Dict[str, int]
    km: KMSurvival
    p_stall: float
    warm_hit_mean: float
    warm_hit_std: float
    cold_hit_mean: float
    cold_hit_source: str
    n_warm_obs: int
    n_cold_obs: int
    cold_ttft_penalty_s: float
    input_rate: float   # USD per token
    output_rate: float  # USD per token
    cost_source: str
    uncached_cost_per_task: float
    raw_clean_rate: float
    shrunk_clean_rate: float
    n_reviewed: int
    n_clean: int
    raw_claim_clean_rate: float
    shrunk_claim_clean_rate: float
    specialty_claim_clean: Dict[str, float]
    specialty_clean: Dict[str, float]
    burst_5h_limit: float
    weekly_limit: float
    empirical_peak_5h: float
    empirical_weekly_rate: float
    concurrency: int
    observed_max_overlap: int
    quota_source: str
    median_in_total: float
    median_out: float
    usage_share: float = 1.0
    median_task_cost: float = 0.05
    trace_timestamps: List[float] = field(default_factory=list)

    def quality_for(self, specialty: str, tier_mult: float) -> float:
        base = self.specialty_clean.get(specialty, self.shrunk_clean_rate)
        return clamp(base * (1.0 - 0.08 * max(0.0, tier_mult - 1.0)), 0.05, 0.995)

    def claim_clean_for(self, specialty: str, tier_mult: float) -> float:
        base = self.specialty_claim_clean.get(specialty, self.shrunk_claim_clean_rate)
        return clamp(base * (1.0 - 0.08 * max(0.0, tier_mult - 1.0)), 0.005, 0.995)

    def turn_cost(self, in_total: float, out_tokens: float, hit: float) -> float:
        return self.input_rate * effective_input_tokens(in_total, hit) + self.output_rate * max(0.0, out_tokens)


@dataclass
class FleetCalibration:
    pools: Dict[str, PoolModel]
    excluded_pools: Dict[str, Dict[str, Any]]
    global_clean_rate: float
    global_claim_clean_rate: float
    global_stall_rate: float
    overclaim_rate: float
    overclaim_source: str
    orchestrator_stricter_rate: float
    cross_family_catch_rate: float
    catch_source: str
    tier_multipliers: Dict[str, float]
    tier_frequencies: Dict[str, float]
    specialties: List[str]
    specialty_weights: List[float]
    in_total_samples: List[float]      # per-turn KV context tokens
    out_samples: List[float]
    raw_run_in_total_median: float
    median_steps_per_run: float
    peak_utc_hours: List[int]
    hour_factors: Dict[int, float]
    n_traces_total: int
    n_traces_used: int
    is_fallback_fixture: bool
    notes: List[str] = field(default_factory=list)

    @property
    def pool_names(self) -> List[str]:
        return sorted(self.pools.keys())

    def best_quality_pool(self) -> str:
        return min(
            self.pools.values(),
            key=lambda p: (-p.shrunk_clean_rate, p.km.median_s(), p.name),
        ).name

    def cheapest_pool(self) -> str:
        return min(
            self.pools.values(),
            key=lambda p: (p.uncached_cost_per_task, p.name),
        ).name

    def quality_draw_probabilities(
        self, pool: PoolModel, specialty: str, tier_mult: float
    ) -> Tuple[float, float, float]:
        """Return P(true clean), P(claim clean|clean), P(claim clean|defective).

        Trace outcomes calibrate C = claimed_clean. The audit summary supplies
        o = P(defective|C) and s = P(true clean|not C). Bayes' rule then gives
        P(D) = o*P(C) + (1-s)*P(not C), and the two claim-conditionals below.
        This avoids incorrectly treating o as P(claim clean|defective).
        """
        c = pool.claim_clean_for(specialty, tier_mult)
        o = clamp(self.overclaim_rate, 0.0, 0.999)
        s = clamp(self.orchestrator_stricter_rate, 0.0, 0.999)
        p_defective = clamp(o * c + (1.0 - s) * (1.0 - c), 1e-9, 1.0 - 1e-9)
        p_true_clean = 1.0 - p_defective
        p_claim_if_clean = clamp((1.0 - o) * c / max(p_true_clean, 1e-9), 0.0, 1.0)
        p_claim_if_defective = clamp(o * c / p_defective, 0.0, 1.0)
        return p_true_clean, p_claim_if_clean, p_claim_if_defective


# ---------------------------------------------------------------------------
# Built-in fallback fixture (ONLY used by --self-test)
# ---------------------------------------------------------------------------


def build_fallback_fixture() -> List[Dict[str, Any]]:
    """Deterministic synthetic trace rows matching the anonymized JSONL contract.

    Never used when real traces are supplied; exists solely so --self-test can
    validate calibration, censoring, simulation, and reproducibility standalone.
    """
    rng = random.Random("t131-selftest-fixture-v1")
    specs = [
        ("gpt-pi", "gpt-5.1", "openai", 165.0, 0.82, 0.88, 2.20, 10.0, 0.22),
        ("kimi", "kimi-k2", "moonshot", 195.0, 0.86, 0.90, 1.10, 5.0, 0.16),
        ("claude", "claude-sonnet-4", "anthropic", 150.0, 0.90, 0.92, 3.00, 15.0, 0.25),
        ("muse", "muse-1", "muse", 215.0, 0.78, 0.84, 1.40, 6.0, 0.12),
        ("agy-3p", "gemini-3-pro", "google", 180.0, 0.84, 0.87, 1.80, 9.0, 0.20),
        ("gpt-omp", "gpt-5-mini", "openai", 125.0, 0.70, 0.82, 0.60, 3.0, 0.14),
        ("pi-ultra", "pi-ultra-1", "openai", 205.0, 0.81, 0.86, 2.50, 12.0, 0.18),
    ]
    specialties = ["backend", "frontend", "infra", "testing", "docs"]
    tiers = ["low", "medium", "high"]
    rows: List[Dict[str, Any]] = []
    for p_idx, (pool, model, _fam, med, q_clean, warm_hit, in_rate_m, out_rate_m, overclaim) in enumerate(specs):
        n = 110 if pool != "muse" else 30
        for i in range(n):
            ts = rng.uniform(0.0, 96.0 * 3600.0)
            hour = int((8 + ts / 3600.0) % 24)
            tier = rng.choices(tiers, weights=[0.25, 0.55, 0.20])[0]
            tier_m = {"low": 0.72, "medium": 1.0, "high": 1.48}[tier]
            peak_m = 1.30 if hour in (14, 15, 16, 17, 18) else 1.0
            base = rng.lognormvariate(math.log(med * tier_m * peak_m), 0.48)
            in_tot = rng.lognormvariate(math.log(90000 * tier_m), 0.35)
            out_tok = rng.lognormvariate(math.log(4500 * tier_m), 0.40)
            is_warm = rng.random() < 0.72
            hit = clamp(rng.gauss(warm_hit if is_warm else 0.15, 0.05), 0.0, 0.99)
            cache_read = in_tot * hit
            uncached = in_tot - cache_read
            cost = (uncached + 0.10 * cache_read) * (in_rate_m / 1e6) + out_tok * (out_rate_m / 1e6)
            u = rng.random()
            if u < 0.62:
                exit_class = "ok"
                dur = base
            elif u < 0.74:
                exit_class = rng.choice(["timeout_generating", "timeout_working", "timeout_in_tool"])
                dur = 300.0 if rng.random() < 0.7 else rng.uniform(300.0, 620.0)
            elif u < 0.80:
                exit_class = "timeout_stalled"
                dur = rng.uniform(180.0, 300.0)
            elif u < 0.84:
                exit_class = "quota"
                dur = rng.uniform(1.0, 30.0)
            elif u < 0.88:
                exit_class = rng.choice(["error", "lost"])
                dur = rng.uniform(20.0, 180.0)
            else:
                exit_class = "ok"
                dur = base * 0.85
            if exit_class == "ok":
                r = rng.random()
                if r < q_clean:
                    outcome: Optional[str] = "clean"
                elif r < q_clean + (1.0 - q_clean) * overclaim * (1.0 - 0.85):
                    outcome = "clean"  # uncaught overclaim in raw traces
                else:
                    outcome = rng.choice(["rework", "takeover", "fail"])
            else:
                outcome = None
            rows.append(
                {
                    "pool": pool,
                    "agent_id": f"{pool}-a{i % 3}",
                    "model": model,
                    "role": "project-coding",
                    "specialty": specialties[i % len(specialties)],
                    "complexity_tier": tier,
                    "session_mode": "warm" if is_warm else "cold",
                    "duration_s": round(dur, 3),
                    "exit_code": 0 if exit_class == "ok" else 124,
                    "exit_class": exit_class,
                    "warm_cache_hit_pct": round(hit * 100.0, 2),
                    "cost_api_eq": round(cost, 6),
                    "usage": {
                        "in_uncached": int(uncached),
                        "cache_read": int(cache_read),
                        "in_total": int(in_tot),
                        "out": int(out_tok),
                    },
                    "timing": {
                        "timeout_mode": "dynamic" if i % 2 == 0 else "fixed",
                        "base_timeout_s": 300,
                        "max_timeout_s": 900,
                        "timeout_extensions": 1 if dur > 300 and exit_class == "ok" else 0,
                        "extended_s": max(0.0, dur - 300.0) if dur > 300 and exit_class == "ok" else 0.0,
                        "last_progress_age_s": rng.uniform(125.0, 240.0) if exit_class == "timeout_stalled" else rng.uniform(0.5, 25.0),
                    },
                    "outcome": outcome,
                    "outcome_source": "orchestrator",
                    "rel_ts_s": round(ts, 2),
                    "hour_utc": hour,
                }
            )
    # Add a tiny pool (n < 10) to exercise the min-n active-pool filter.
    for j in range(4):
        rows.append(
            {
                "pool": "tiny-fallback",
                "agent_id": "tiny-0",
                "model": "other-1",
                "role": "worker",
                "specialty": "docs",
                "complexity_tier": "low",
                "session_mode": "cold",
                "duration_s": 120.0 + j,
                "exit_code": 0,
                "exit_class": "ok",
                "warm_cache_hit_pct": 10.0,
                "cost_api_eq": 0.05,
                "usage": {"in_uncached": 18000, "cache_read": 2000, "in_total": 20000, "out": 1500},
                "timing": {"timeout_mode": "fixed", "base_timeout_s": 300, "max_timeout_s": 300,
                           "timeout_extensions": 0, "extended_s": 0.0, "last_progress_age_s": 2.0},
                "outcome": "clean",
                "outcome_source": "orchestrator",
                "rel_ts_s": j * 500.0,
                "hour_utc": 9,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Trace loading & empirical calibration
# ---------------------------------------------------------------------------


def parse_run(raw: Dict[str, Any]) -> Optional[RunRecord]:
    pool = str(raw.get("pool") or "").strip()
    if not pool:
        return None
    exit_class = str(raw.get("exit_class") or "error").strip().lower()
    if exit_class not in KNOWN_EXIT_CLASSES:
        exit_class = "error"
    usage = raw.get("usage") or {}
    if not isinstance(usage, dict):
        usage = {}
    timing = raw.get("timing") or {}
    if not isinstance(timing, dict):
        timing = {}
    in_uncached = max(0.0, safe_float(usage.get("in_uncached"), 0.0) or 0.0)
    cache_read = max(0.0, safe_float(usage.get("cache_read"), 0.0) or 0.0)
    in_total_raw = safe_float(usage.get("in_total"))
    in_total = max(0.0, in_total_raw) if in_total_raw is not None else (in_uncached + cache_read)
    if in_total <= 0.0 and (in_uncached + cache_read) > 0.0:
        in_total = in_uncached + cache_read
    out_tok = max(0.0, safe_float(usage.get("out"), 0.0) or 0.0)
    outcome_raw = raw.get("outcome")
    outcome_str = "" if outcome_raw is None else str(outcome_raw).strip().lower()
    outcome = None if outcome_str in {"", "null", "none", "unrated", "unknown", "na", "n/a"} else outcome_str
    hour_raw = safe_float(raw.get("hour_utc"))
    rel_ts = safe_float(raw.get("rel_ts_s"), 0.0) or 0.0
    if hour_raw is None:
        hour = int(((rel_ts / 3600.0) + START_HOUR_UTC) % 24)
    else:
        hour = int(hour_raw) % 24
    turns_val = safe_float(raw.get("turns"))
    return RunRecord(
        pool=pool,
        agent_id=str(raw.get("agent_id") or ""),
        model=str(raw.get("model") or ""),
        role=str(raw.get("role") or "worker"),
        specialty=str(raw.get("specialty") or "general").strip().lower() or "general",
        complexity_tier=normalize_tier(raw.get("complexity_tier")),
        session_mode=str(raw.get("session_mode") or "").strip().lower(),
        duration_s=max(0.0, safe_float(raw.get("duration_s"), 0.0) or 0.0),
        exit_class=exit_class,
        warm_cache_hit_pct=normalize_hit_pct(raw.get("warm_cache_hit_pct")),
        cost_api_eq=max(0.0, safe_float(raw.get("cost_api_eq"), 0.0) or 0.0),
        in_uncached=in_uncached,
        cache_read=cache_read,
        in_total=in_total,
        context_tokens=(in_total / max(1.0, turns_val)) if (turns_val is not None and turns_val >= 1.0) else in_total,
        out=out_tok,
        timeout_mode=str(timing.get("timeout_mode") or "unknown"),
        base_timeout_s=max(0.0, safe_float(timing.get("base_timeout_s"), 300.0) or 300.0),
        max_timeout_s=max(0.0, safe_float(timing.get("max_timeout_s"), 900.0) or 900.0),
        timeout_extensions=int(safe_float(timing.get("timeout_extensions"), 0.0) or 0.0),
        extended_s=max(0.0, safe_float(timing.get("extended_s"), 0.0) or 0.0),
        last_progress_age_s=max(0.0, safe_float(timing.get("last_progress_age_s"), 0.0) or 0.0),
        outcome=outcome,
        outcome_source=str(raw.get("outcome_source") or "").strip().lower(),
        rel_ts_s=rel_ts,
        hour_utc=hour,
    )


def load_traces(path: str) -> List[RunRecord]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Trace file not found: {path}")
    records: List[RunRecord] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
            if not isinstance(raw, dict):
                continue
            rec = parse_run(raw)
            if rec is not None:
                records.append(rec)
    return records


def is_quality_calibration_run(r: RunRecord) -> bool:
    """Completed, manually/externally adjudicated coding runs only.

    Review runs and auto-exit timeout/failure labels are excluded so operational
    execution failures are not counted a second time as quality defects.
    """
    return (
        r.role in QUALITY_CODING_ROLES
        and r.exit_class in COMPLETION_EXIT_CLASSES
        and r.outcome in QUALITY_OUTCOMES
        and r.outcome_source != "auto-exit"
    )


def kaplan_meier(samples: Sequence[Tuple[float, int]]) -> KMSurvival:
    """Compute event-free Kaplan-Meier survival with competing terminations.

    samples are (time_s, event): event=1 for clean completion, event=2 for a
    competing non-OK operational/quota/stall termination, and event=0 for
    right-censoring (active timeout or still running). Competing events drop
    survival and leave the risk set; they are not mislabeled as censored.
    Censoring at an identical timestamp is ordered just after terminal events.
    """
    clean = [(round(float(t), 6), int(e)) for t, e in samples if t > 0.0 and math.isfinite(t)]
    if not clean:
        # Degenerate fallback: single censored observation at 300s.
        clean = [(300.0, 0)]
    by_time: Dict[float, List[int]] = defaultdict(lambda: [0, 0, 0])
    for t, e in clean:
        if e not in (0, 1, 2):
            raise ValueError(f"Unknown KM event indicator: {e}")
        by_time[t][e] += 1
    uniq = sorted(by_time.keys())
    n_at_risk = len(clean)
    times = [0.0]
    surv = [1.0]
    s = 1.0
    n_events = 0
    n_censored = 0
    n_competing = 0
    for t in uniq:
        c, d, competing = by_time[t]
        n_events += d
        n_censored += c
        n_competing += competing
        terminal = d + competing
        if terminal > 0 and n_at_risk > 0:
            s *= (1.0 - terminal / n_at_risk)
        times.append(t)
        surv.append(clamp(s, 0.0, 1.0))
        n_at_risk -= terminal + c
    mu, sigma, family = fit_tail_model(clean, times[-1], surv[-1])
    return KMSurvival(
        times=times,
        surv=surv,
        n_events=n_events,
        n_censored=n_censored,
        n_competing=n_competing,
        mu=mu,
        sigma=sigma,
        tail_family=family,
    )


def fit_tail_model(
    samples: Sequence[Tuple[float, int]], t_max: float, s_max: float
) -> Tuple[float, float, str]:
    """Fit censored lognormal (mu, sigma) via Nelder-Mead on cause-specific likelihood.

    Used only to extrapolate completion times beyond the largest observed
    (possibly censored) duration, where the empirical KM curve is flat.
    """
    events = [math.log(t) for t, e in samples if e in (1, 2)]
    if not events:
        mean_t = mean([t for t, _ in samples])
        return math.log(max(mean_t, 1.0)), 1.0, "exponential_zero_events"
    m0 = mean(events)
    v0 = sample_std(events)
    s0 = max(0.25, v0 if len(events) >= 2 else 0.5)
    logs = [(math.log(t), e) for t, e in samples]
    inv_sqrt2 = 1.0 / math.sqrt(2.0)

    def nll(params: Tuple[float, float]) -> float:
        mu, log_sig = params
        if log_sig < -3.0 or log_sig > 3.0 or abs(mu) > 20.0:
            return 1e18
        sig = math.exp(log_sig)
        total = 0.0
        for lt, e in logs:
            z = (lt - mu) / sig
            if e in (1, 2):
                total += 0.5 * z * z + log_sig
            else:
                sf = 0.5 * math.erfc(z * inv_sqrt2)
                total -= math.log(max(sf, 1e-300))
        return total

    # Compact 2D Nelder-Mead.
    simplex = [(m0, math.log(s0)), (m0 + 0.4, math.log(s0)), (m0, math.log(s0) + 0.25)]
    vals = [nll(p) for p in simplex]
    for _ in range(220):
        order = sorted(range(3), key=lambda i: vals[i])
        simplex = [simplex[i] for i in order]
        vals = [vals[i] for i in order]
        if max(abs(vals[i] - vals[0]) for i in (1, 2)) < 1e-7:
            break
        cx = (simplex[0][0] + simplex[1][0]) / 3.0
        cy = (simplex[0][1] + simplex[1][1]) / 3.0
        xr = (cx + (cx - simplex[2][0]), cy + (cy - simplex[2][1]))
        fr = nll(xr)
        if fr < vals[0]:
            xe = (cx + 2.0 * (xr[0] - cx), cy + 2.0 * (xr[1] - cy))
            fe = nll(xe)
            if fe < fr:
                simplex[2], vals[2] = xe, fe
            else:
                simplex[2], vals[2] = xr, fr
        elif fr < vals[1]:
            simplex[2], vals[2] = xr, fr
        else:
            xc = (cx + 0.5 * (simplex[2][0] - cx), cy + 0.5 * (simplex[2][1] - cy))
            fc = nll(xc)
            if fc < vals[2]:
                simplex[2], vals[2] = xc, fc
            else:
                best = simplex[0]
                simplex = [best, ((best[0] + simplex[1][0]) / 2.0, (best[1] + simplex[1][1]) / 2.0),
                           ((best[0] + simplex[2][0]) / 2.0, (best[1] + simplex[2][1]) / 2.0)]
                vals = [vals[0], nll(simplex[1]), nll(simplex[2])]
    mu, log_sig = simplex[0]
    sigma = clamp(math.exp(log_sig), 0.15, 2.5)
    if not math.isfinite(mu) or not math.isfinite(sigma) or s_max <= 0.0:
        return m0, s0, "lognormal_censored_mle"
    return mu, sigma, "lognormal_censored_mle"


def fit_cost_rates(pairs: Sequence[Tuple[float, float, float]]) -> Tuple[float, float]:
    """Non-negative 2-variable OLS: cost = a * eff_input_tokens + b * out_tokens."""
    if not pairs:
        return 2.50e-6, 10.0e-6
    s11 = sum(x * x for x, _, _ in pairs)
    s12 = sum(x * z for x, z, _ in pairs)
    s22 = sum(z * z for _, z, _ in pairs)
    b1 = sum(x * y for x, _, y in pairs)
    b2 = sum(z * y for _, z, y in pairs)
    det = s11 * s22 - s12 * s12
    if det > 1e-12 and s11 > 0.0 and s22 > 0.0:
        a = (b1 * s22 - b2 * s12) / det
        b = (s11 * b2 - s12 * b1) / det
        if a >= 0.0 and b >= 0.0:
            return clamp(a, 0.05e-6, 60.0e-6), clamp(b, 0.10e-6, 250.0e-6)
    denom = sum(x + 4.0 * z for x, z, _ in pairs)
    ratio = sum(y for _, _, y in pairs) / max(denom, 1.0)
    return clamp(ratio, 0.05e-6, 60.0e-6), clamp(4.0 * ratio, 0.10e-6, 250.0e-6)


def rolling_peak_usage(events: Sequence[Tuple[float, float]], window_s: float) -> float:
    if not events:
        return 0.0
    ev = sorted(events)
    dq: Deque[Tuple[float, float]] = deque()
    cur = 0.0
    best = 0.0
    for ts, val in ev:
        dq.append((ts, val))
        cur += val
        while dq and dq[0][0] <= ts - window_s:
            cur -= dq.popleft()[1]
        best = max(best, cur)
    return best


def max_overlap(intervals: Sequence[Tuple[float, float]]) -> int:
    pts: List[Tuple[float, int]] = []
    for start, end in intervals:
        if end > start:
            pts.append((start, 1))
            pts.append((end, -1))
    pts.sort(key=lambda x: (x[0], x[1]))
    cur = 0
    best = 0
    for _, delta in pts:
        cur += delta
        best = max(best, cur)
    return best


def per_turn_context(r: RunRecord, has_steps: bool, median_steps: float) -> float:
    """KV-context tokens per orchestrator turn.

    Multi-step agent traces report cumulative usage.in_total across all internal
    LLM steps of a run; applying one cold-start prefill penalty to that sum
    would charge cold prefill N times. Divide by internal steps so each
    orchestrator turn pays cold prefill once on its context window.
    """
    if not has_steps or r.in_total <= 0.0:
        return r.in_total
    if r.context_tokens > 0.0 and r.context_tokens < r.in_total:
        return r.context_tokens
    return r.in_total / max(1.0, median_steps)


def calibrate_fleet(records: Sequence[RunRecord], is_fallback_fixture: bool = False) -> FleetCalibration:
    if not records:
        raise ValueError("No valid trace records to calibrate; refusing to fabricate parameters.")

    pool_groups: Dict[str, List[RunRecord]] = defaultdict(list)
    for r in records:
        pool_groups[r.pool].append(r)

    active_pools = {p: rs for p, rs in pool_groups.items() if len(rs) >= MIN_POOL_N}
    excluded = {
        p: {"n_runs": len(rs), "reason": f"n < {MIN_POOL_N}"}
        for p, rs in sorted(pool_groups.items())
        if len(rs) < MIN_POOL_N
    }
    if not active_pools:
        raise ValueError(
            f"No pool has n >= {MIN_POOL_N} runs (pools seen: {dict((p, len(rs)) for p, rs in pool_groups.items())}). "
            "Refusing to fabricate fallback parameters outside --self-test."
        )

    notes: List[str] = []
    if len(active_pools) < 3:
        notes.append(f"Only {len(active_pools)} active pools have n >= {MIN_POOL_N}; routing evaluated on available pools.")

    # --- Global empirical distributions ---
    all_ok = [
        r for rs in active_pools.values() for r in rs
        if r.exit_class in COMPLETION_EXIT_CLASSES and r.duration_s > 0.0
    ]
    reviewed = [r for rs in active_pools.values() for r in rs if is_quality_calibration_run(r)]
    n_clean_all = sum(1 for r in reviewed if r.outcome == "clean")
    global_claim_clean = (n_clean_all + 1.0) / (len(reviewed) + 2.0) if reviewed else 0.80
    if not reviewed:
        notes.append(
            "No eligible completed coding outcomes; using a documented 0.80 claimed-clean prior "
            "rather than inferring quality from operational exit failures."
        )

    total_runs = sum(len(rs) for rs in active_pools.values())
    total_stalls = sum(1 for rs in active_pools.values() for r in rs if r.exit_class == "timeout_stalled")
    global_stall = (total_stalls + 1.0) / (total_runs + 20.0)

    # Self-claim overclaim & cross-family review catch rates (paper defaults;
    # logged explicitly as assumptions when not separately observable in traces).
    overclaim_rate = DEFAULT_OVERCLAIM_RATE
    overclaim_source = "summary_recent_200_12/54_P(defective|claimed_clean)"
    stricter_rate = DEFAULT_ORCHESTRATOR_STRICTER_RATE
    stricter_source = "summary_all_time_7/(84-62)_P(true_clean|claimed_not_clean)"
    global_clean = clamp(
        (1.0 - overclaim_rate) * global_claim_clean
        + stricter_rate * (1.0 - global_claim_clean),
        0.0,
        1.0,
    )
    notes.append(
        "Quality calibration is restricted to completed project-coding/fast-task runs with "
        "adjudicated outcomes (auto-exit excluded); claimed-clean rates are Bayes-adjusted using "
        "P(defective|claimed_clean), not misused as P(claimed_clean|defective)."
    )
    catch_rate = DEFAULT_CROSS_FAMILY_CATCH
    catch_source = "paper_default_0.85_cross_family"

    # Complexity tiers: duration ratios relative to overall median ok duration.
    overall_med_ok = statistics.median([r.duration_s for r in all_ok]) if all_ok else 300.0
    tier_durs: Dict[str, List[float]] = defaultdict(list)
    tier_counts: Counter = Counter()
    spec_counts: Counter = Counter()
    for rs in active_pools.values():
        for r in rs:
            tier_counts[r.complexity_tier] += 1
            spec_counts[r.specialty] += 1
            if r.exit_class in COMPLETION_EXIT_CLASSES and r.duration_s > 0.0:
                tier_durs[r.complexity_tier].append(r.duration_s)
    default_tier_m = {"low": 0.75, "medium": 1.0, "high": 1.45}
    tier_multipliers = {
        t: clamp(statistics.median(tier_durs[t]) / overall_med_ok, 0.60, 2.20)
        if tier_durs.get(t) else default_tier_m[t]
        for t in ("low", "medium", "high")
    }
    tier_multipliers["medium"] = 1.0 if not tier_durs.get("medium") else tier_multipliers["medium"]
    tier_sum = sum(tier_counts.values())
    tier_frequencies = {
        t: (tier_counts[t] / tier_sum if tier_sum else d)
        for t, d in (("low", 0.25), ("medium", 0.55), ("high", 0.20))
    }
    specialties = sorted(spec_counts.keys()) or ["general"]
    specialty_weights = [spec_counts[s] / max(1, sum(spec_counts.values())) for s in specialties]

    all_active_runs = [r for rs in active_pools.values() for r in rs]
    step_ratios = [
        r.in_total / r.context_tokens
        for r in all_active_runs
        if r.in_total > 0.0 and 1.0 <= r.context_tokens < r.in_total
    ]
    has_steps = bool(step_ratios)
    median_steps = statistics.median(step_ratios) if step_ratios else 1.0
    raw_run_in_median = (
        statistics.median([r.in_total for r in all_active_runs if r.in_total > 0.0])
        if any(r.in_total > 0.0 for r in all_active_runs) else 0.0
    )
    if has_steps:
        notes.append(
            f"usage.in_total is cumulative across internal agent steps (median {median_steps:.1f} steps/run); "
            "per-turn KV context = in_total / steps so cold prefill is charged once per orchestrator turn."
        )
    in_samples = sorted(
        per_turn_context(r, has_steps, median_steps)
        for r in all_active_runs
        if per_turn_context(r, has_steps, median_steps) > 0.0
    )
    out_samples = sorted(r.out for r in all_active_runs if r.out > 0.0)
    if not in_samples:
        in_samples = [80000.0]
        notes.append("Missing usage.in_total in traces; using conservative 80k input-token prior.")
    if not out_samples:
        out_samples = [4000.0]

    # Peak-hour analysis: estimate empirical hourly duration inflation, then
    # normalize KM durations to off-peak so the 1.35x peak multiplier is causal.
    hour_durs: Dict[int, List[float]] = defaultdict(list)
    for r in all_ok:
        hour_durs[r.hour_utc].append(r.duration_s)
    hour_medians = {h: statistics.median(ds) for h, ds in hour_durs.items() if ds}
    raw_hour_factors = {
        h: clamp(m / overall_med_ok, 0.75, 1.60) for h, m in hour_medians.items()
    }
    if len(raw_hour_factors) >= 4:
        peak_hours = sorted(h for h, f in raw_hour_factors.items() if f >= 1.10)
        if len(peak_hours) < 4:
            peak_hours = sorted(sorted(raw_hour_factors, key=lambda h: (-raw_hour_factors[h], h))[:6])
        hour_factors = {h: raw_hour_factors.get(h, 1.0) for h in range(24)}
    else:
        peak_hours = [13, 14, 15, 16, 17, 18, 19, 20]
        hour_factors = {h: 1.0 for h in range(24)}
        notes.append("Insufficient hourly coverage for empirical peak detection; using standard 13-20 UTC peak window.")

    # Global cost rates (for shrinkage / imputation when a pool lacks cost data).
    global_cost_pairs = [
        (r.in_uncached + (1.0 - CACHE_DISCOUNT) * r.cache_read, r.out, r.cost_api_eq)
        for rs in active_pools.values()
        for r in rs
        if r.cost_api_eq > 0.0 and (r.in_total + r.out) > 0.0
    ]
    g_in_rate, g_out_rate = fit_cost_rates(global_cost_pairs)
    if not global_cost_pairs:
        notes.append("cost_api_eq is zero/missing across traces; quota & cost use documented token-rate priors ($2.50/$10 per MTok).")

    session_mode_counts = Counter(
        r.session_mode or "unspecified" for rs in active_pools.values() for r in rs
    )
    warm_hits_global = [
        r.warm_cache_hit_pct
        for rs in active_pools.values()
        for r in rs
        if r.warm_cache_hit_pct is not None and r.session_mode not in COLD_SESSION_MODES
    ]
    g_warm_mean = clamp(mean(warm_hits_global), 0.40, 0.99) if warm_hits_global else DEFAULT_WARM_HIT
    if "ephemeral" in session_mode_counts:
        notes.append(
            "session_mode='ephemeral' rows are fresh sessions on warm agent pools (high shared-prefix "
            "KV hit), not cross-pool cold starts; cross-pool first turns use cold_hit=0.15 prior."
        )

    models: Dict[str, PoolModel] = {}
    for pool in sorted(active_pools.keys()):
        rs = active_pools[pool]
        n = len(rs)
        exit_counts = dict(sorted(Counter(r.exit_class for r in rs).items()))
        fam = model_family(pool, rs[0].model)

        # Event-free KM: clean completions and non-OK operational/quota/stall
        # failures are terminal events; only active timeouts and running traces
        # are right-censored. True stalls are also tracked separately below.
        km_samples = [
            (
                r.duration_s / hour_factors.get(r.hour_utc, 1.0),
                1 if r.exit_class in COMPLETION_EXIT_CLASSES else (0 if r.exit_class in CENSORED_EXIT_CLASSES else 2),
            )
            for r in rs
            if r.duration_s > 0.0
        ]
        km = kaplan_meier(km_samples)
        n_stall = exit_counts.get("timeout_stalled", 0)
        p_stall = (n_stall + SHRINKAGE_KAPPA * global_stall) / (n + SHRINKAGE_KAPPA)

        # Cache hit & cold-start prefill penalty.
        warm_hits = [
            r.warm_cache_hit_pct for r in rs
            if r.warm_cache_hit_pct is not None and r.session_mode not in COLD_SESSION_MODES
        ]
        cold_hits = [
            r.warm_cache_hit_pct for r in rs
            if r.warm_cache_hit_pct is not None and r.session_mode in COLD_SESSION_MODES
        ]
        w_mean = (
            (sum(warm_hits) + 5.0 * g_warm_mean) / (len(warm_hits) + 5.0)
            if warm_hits else g_warm_mean
        )
        w_std = max(0.03, sample_std(warm_hits)) if len(warm_hits) >= 2 else 0.05
        if len(cold_hits) >= 3:
            c_mean = clamp(mean(cold_hits), 0.0, 0.50)
            c_source = "trace_cold_session_mode"
        else:
            c_mean = DEFAULT_COLD_HIT
            c_source = "paper_default_cold_start_0.15"

        ok_rs = [
            r for r in rs
            if r.exit_class in COMPLETION_EXIT_CLASSES and r.duration_s > 0.0 and r.in_total > 0.0
        ]
        med_in = (
            statistics.median([per_turn_context(r, has_steps, median_steps) for r in ok_rs])
            if ok_rs else quantile(in_samples, 0.5)
        )
        med_out = statistics.median([r.out for r in ok_rs]) if ok_rs else quantile(out_samples, 0.5)
        # Cold-start TTFT penalty: incremental uncached prefill on the session's
        # initial context (~(warm-cold) * min(median_in, 40k)) at standard cold
        # prefill throughput, cross-checked with empirical duration-vs-hit slope.
        # (Cumulative in_total spans many tool-call turns and is NOT TTFT prefill.)
        init_context_tokens = min(med_in, 40000.0)
        cold_extra_tokens_s = (w_mean - c_mean) * init_context_tokens / COLD_PREFILL_TOKENS_PER_S
        xs = [1.0 - (r.warm_cache_hit_pct if r.warm_cache_hit_pct is not None else w_mean) for r in ok_rs]
        ys = [r.duration_s for r in ok_rs]
        slope_s = 0.0
        if len(ok_rs) >= 8:
            mx, my = mean(xs), mean(ys)
            denom = sum((x - mx) ** 2 for x in xs)
            if denom > 1e-6:
                slope_s = max(0.0, sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom)
        cold_ttft = clamp(max(cold_extra_tokens_s, slope_s * (w_mean - c_mean)), 3.0, 45.0)

        # Cost rates (per-pool OLS shrunk toward global OLS).
        p_cost_pairs = [
            (r.in_uncached + (1.0 - CACHE_DISCOUNT) * r.cache_read, r.out, r.cost_api_eq)
            for r in rs
            if r.cost_api_eq > 0.0 and (r.in_total + r.out) > 0.0
        ]
        if len(p_cost_pairs) >= 8:
            p_in, p_out = fit_cost_rates(p_cost_pairs)
            w_c = len(p_cost_pairs) / (len(p_cost_pairs) + 10.0)
            in_rate = w_c * p_in + (1.0 - w_c) * g_in_rate
            out_rate = w_c * p_out + (1.0 - w_c) * g_out_rate
            cost_source = f"pooled_ols_n{len(p_cost_pairs)}_shrunk_global"
        else:
            in_rate, out_rate = g_in_rate, g_out_rate
            cost_source = "global_ols" if global_cost_pairs else "token_rate_prior_no_cost_field"
        mean_hit = w_mean * 0.75 + c_mean * 0.25
        uncached_cost_task = in_rate * med_in + out_rate * med_out

        # Quality: observed claims are shrunk before Bayes conversion to true
        # clean probability. Unreviewed pools use the coding-only global prior,
        # never their operational OK/failure ratio.
        p_rev = [r for r in rs if is_quality_calibration_run(r)]
        n_rev = len(p_rev)
        n_cl = sum(1 for r in p_rev if r.outcome == "clean")
        raw_claim_q = (n_cl / n_rev) if n_rev else global_claim_clean
        shrunk_claim_q = (
            (n_cl + SHRINKAGE_KAPPA * global_claim_clean) / (n_rev + SHRINKAGE_KAPPA)
            if n_rev else global_claim_clean
        )
        raw_q = clamp(
            (1.0 - overclaim_rate) * raw_claim_q + stricter_rate * (1.0 - raw_claim_q),
            0.0,
            1.0,
        )
        shrunk_q = clamp(
            (1.0 - overclaim_rate) * shrunk_claim_q + stricter_rate * (1.0 - shrunk_claim_q),
            0.0,
            1.0,
        )
        spec_groups: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
        for r in p_rev:
            spec_groups[r.specialty][1] += 1
            if r.outcome == "clean":
                spec_groups[r.specialty][0] += 1
        spec_claim_clean = {
            sp: (cl + SPECIALTY_KAPPA * shrunk_claim_q) / (tot + SPECIALTY_KAPPA)
            for sp, (cl, tot) in sorted(spec_groups.items())
        }
        spec_clean = {
            sp: clamp(
                (1.0 - overclaim_rate) * claim_q + stricter_rate * (1.0 - claim_q),
                0.0,
                1.0,
            )
            for sp, claim_q in spec_claim_clean.items()
        }

        # Multi-subscription quota envelopes from empirical trace usage.
        cost_events = [(r.rel_ts_s, r.cost_api_eq) for r in rs]
        peak_5h = rolling_peak_usage(cost_events, BURST_WINDOW_S)
        med_task_cost = max(1e-4, in_rate * med_in * (1.0 - CACHE_DISCOUNT * mean_hit) + out_rate * med_out)
        all_ts = [r.rel_ts_s for r_groups in active_pools.values() for r in r_groups]
        span_h = max(1.0, (max(all_ts) - min(all_ts)) / 3600.0) if all_ts else 24.0
        total_cost_p = sum(r.cost_api_eq for r in rs)
        weekly_rate_p = total_cost_p / span_h * 168.0
        burst_5h = max(peak_5h * 1.10, MIN_TASKS_PER_5H * med_task_cost)
        weekly_lim = max(burst_5h * 14.0, weekly_rate_p * WEEKLY_HEADROOM_MULT)
        overlap = max_overlap([(r.rel_ts_s, r.rel_ts_s + r.duration_s) for r in rs])
        conc = int(clamp(max(2, overlap), 2, 4))
        quota_source = "pending_workload_scaled_envelope"

        models[pool] = PoolModel(
            name=pool,
            family=fam,
            n_runs=n,
            exit_counts=exit_counts,
            km=km,
            p_stall=p_stall,
            warm_hit_mean=w_mean,
            warm_hit_std=w_std,
            cold_hit_mean=c_mean,
            cold_hit_source=c_source,
            n_warm_obs=len(warm_hits),
            n_cold_obs=len(cold_hits),
            cold_ttft_penalty_s=cold_ttft,
            input_rate=in_rate,
            output_rate=out_rate,
            cost_source=cost_source,
            uncached_cost_per_task=uncached_cost_task,
            raw_clean_rate=raw_q,
            shrunk_clean_rate=shrunk_q,
            n_reviewed=n_rev,
            n_clean=n_cl,
            raw_claim_clean_rate=raw_claim_q,
            shrunk_claim_clean_rate=shrunk_claim_q,
            specialty_claim_clean=spec_claim_clean,
            specialty_clean=spec_clean,
            burst_5h_limit=burst_5h,
            weekly_limit=weekly_lim,
            empirical_peak_5h=peak_5h,
            empirical_weekly_rate=weekly_rate_p,
            concurrency=int(conc),
            observed_max_overlap=overlap,
            quota_source=quota_source,
            median_in_total=med_in,
            median_out=med_out,
            median_task_cost=med_task_cost,
            trace_timestamps=[r.rel_ts_s for r in rs],
        )

    # Empirical run-count share (Laplace-smoothed) reflects how many tasks each
    # subscription pool is provisioned to handle in the real traces.
    total_fleet_runs = sum(p.n_runs for p in models.values())
    n_active = len(models)
    for p in models.values():
        p.usage_share = (p.n_runs + 2.0) / (total_fleet_runs + 2.0 * n_active)

    calib = FleetCalibration(
        pools=models,
        excluded_pools=excluded,
        global_clean_rate=global_clean,
        global_claim_clean_rate=global_claim_clean,
        global_stall_rate=global_stall,
        overclaim_rate=overclaim_rate,
        overclaim_source=overclaim_source,
        orchestrator_stricter_rate=stricter_rate,
        cross_family_catch_rate=catch_rate,
        catch_source=catch_source,
        tier_multipliers=tier_multipliers,
        tier_frequencies=tier_frequencies,
        specialties=specialties,
        specialty_weights=specialty_weights,
        in_total_samples=in_samples,
        out_samples=out_samples,
        raw_run_in_total_median=raw_run_in_median,
        median_steps_per_run=median_steps,
        peak_utc_hours=peak_hours,
        hour_factors=hour_factors,
        n_traces_total=len(records),
        n_traces_used=total_runs,
        is_fallback_fixture=is_fallback_fixture,
        notes=notes,
    )
    finalize_quota_envelopes(calib, tasks=500)
    return calib


def finalize_quota_envelopes(calib: FleetCalibration, tasks: int) -> None:
    """Size subscription 5h/weekly envelopes for the 1.0x workload using trace shares.

    Preserves each pool's empirical share of fleet usage and observed peak 5h
    bursts from the real traces, scaled so balanced 1.0x routing uses ~83% of
    weekly quota (leaving expiring surplus) and can absorb 2.5x 5h bursts.
    Caps remain fixed across the quota-pressure sweep.
    """
    weekly_tasks_1x = max(1, tasks) * (WEEKLY_WINDOW_S / HORIZON_S)
    burst_tasks_1x = weekly_tasks_1x * (BURST_WINDOW_S / WEEKLY_WINDOW_S)
    tier_scale = sum(calib.tier_frequencies.get(t, 0.0) * calib.tier_multipliers.get(t, 1.0) for t in ("low", "medium", "high"))
    mean_in = mean(calib.in_total_samples) * tier_scale
    mean_out = mean(calib.out_samples) * tier_scale
    # Expected quota burn per multi-turn task matching the execution profile:
    # turn 1 cold (15% hit, 1.0x in/out) + 0.70 warm follow-ups (85% hit,
    # 0.85x in, 0.65x out), scaled by retry/rework round overhead.
    cold_eff = 1.0 - CACHE_DISCOUNT * DEFAULT_COLD_HIT
    warm_eff = 1.0 - CACHE_DISCOUNT * 0.85
    n_follow = MEAN_TURNS_PER_TASK - 1.0
    eff_in_per_task = mean_in * (cold_eff + n_follow * 0.85 * warm_eff) * RETRY_ROUND_OVERHEAD
    eff_out_per_task = mean_out * (1.0 + n_follow * 0.65) * RETRY_ROUND_OVERHEAD
    for p in calib.pools.values():
        cost_per_sim_task = max(p.input_rate * eff_in_per_task + p.output_rate * eff_out_per_task, 1e-5)
        peak_5h_units = p.empirical_peak_5h
        balanced_5h_units = burst_tasks_1x * p.usage_share * cost_per_sim_task
        balanced_week_units = weekly_tasks_1x * p.usage_share * cost_per_sim_task
        burst_cap = max(
            balanced_5h_units * BURST_HEADROOM_MULT,
            min(peak_5h_units * 1.10, balanced_5h_units * BURST_HEADROOM_MULT * 2.0),
            MIN_TASKS_PER_5H * cost_per_sim_task,
        )
        week_cap = max(balanced_week_units * WEEKLY_HEADROOM_MULT, burst_cap * 2.5)
        p.burst_5h_limit = burst_cap
        p.weekly_limit = week_cap
        p.quota_source = (
            f"trace_run_share({p.usage_share:.4f})_1.0x_week={weekly_tasks_1x:.1f}tasks_"
            f"cost/sim_task({cost_per_sim_task:.4f})_5h_cap({burst_cap:.4f})_week_cap({week_cap:.4f})"
        )


# ---------------------------------------------------------------------------
# Seeded task streams (common random numbers across all policies)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AttemptDraws:
    u_dur: float
    u_cache: float
    u_stall: float
    u_stall_time: float
    u_quality: float
    u_overclaim: float
    u_review: float


@dataclass(frozen=True)
class TaskSpec:
    task_id: int
    arrival_ts: float
    tier: str
    tier_mult: float
    specialty: str
    n_turns: int
    in_total: float
    out_total: float
    draws: Tuple[AttemptDraws, ...]


# Diurnal arrival intensity by hour offset from START_HOUR_UTC (08:00 UTC).
DIURNAL_WEIGHTS: Tuple[float, ...] = (
    1.20, 1.30, 1.40, 1.30, 1.20, 1.10, 1.00, 0.90,
    0.50, 0.35, 0.25, 0.25, 0.35, 0.50, 0.80, 0.90,
    1.00, 0.80, 0.60, 0.50, 0.50, 0.60, 0.80, 1.00,
)


def diurnal_arrival_ts(day_u: float, hour_u: float) -> float:
    """Sample a day and a within-day hour independently over the true 24h cycle."""
    total = sum(DIURNAL_WEIGHTS)
    cum = [0.0]
    for w in DIURNAL_WEIGHTS:
        cum.append(cum[-1] + w / total)
    n_days = int(round(HORIZON_S / (24.0 * 3600.0)))
    day = min(n_days - 1, max(0, int(clamp(day_u, 0.0, 1.0 - 1e-12) * n_days)))
    x = clamp(hour_u, 0.0, 1.0 - 1e-12)
    h = min(23, max(0, bisect.bisect_right(cum, x) - 1))
    frac = (x - cum[h]) / max(1e-12, cum[h + 1] - cum[h])
    return day * 24.0 * 3600.0 + (h + frac) * 3600.0


def sample_sorted_empirical(sorted_vals: Sequence[float], u: float) -> float:
    if not sorted_vals:
        return 1.0
    idx = min(len(sorted_vals) - 1, max(0, int(clamp(u, 0.0, 1.0 - 1e-12) * len(sorted_vals))))
    return float(sorted_vals[idx])


def weighted_choice(rng: random.Random, keys: Sequence[str], weights: Sequence[float]) -> str:
    total = sum(weights)
    if total <= 0.0:
        return keys[0]
    x = rng.random() * total
    acc = 0.0
    for k, w in zip(keys, weights):
        acc += w
        if x <= acc:
            return k
    return keys[-1]


def build_task_stream(
    calib: FleetCalibration, seed: int, n_tasks: int, intensity: float = 1.0
) -> List[TaskSpec]:
    """Generate the exact same per-(seed, task_index) stream for every policy (CRN)."""
    n_eff = max(1, int(round(n_tasks * intensity)))
    tiers = ["low", "medium", "high"]
    tier_w = [calib.tier_frequencies.get(t, 0.0) for t in tiers]
    specs: List[TaskSpec] = []
    for i in range(n_eff):
        rng = random.Random(f"t131-agy-fleet-task-{seed}-{i}")
        day_u = (i + rng.random()) / n_eff
        arrival = diurnal_arrival_ts(day_u, rng.random())
        tier = weighted_choice(rng, tiers, tier_w)
        tier_mult = calib.tier_multipliers.get(tier, 1.0)
        specialty = weighted_choice(rng, calib.specialties, calib.specialty_weights)
        n_turns = rng.choices([1, 2, 3], weights=[0.45, 0.40, 0.15], k=1)[0]
        in_total = sample_sorted_empirical(calib.in_total_samples, rng.random()) * tier_mult
        out_total = sample_sorted_empirical(calib.out_samples, rng.random()) * tier_mult
        draws = tuple(
            AttemptDraws(
                u_dur=rng.random(),
                u_cache=rng.random(),
                u_stall=rng.random(),
                u_stall_time=rng.random(),
                u_quality=rng.random(),
                u_overclaim=rng.random(),
                u_review=rng.random(),
            )
            for _ in range(6)
        )
        specs.append(
            TaskSpec(
                task_id=i,
                arrival_ts=arrival,
                tier=tier,
                tier_mult=tier_mult,
                specialty=specialty,
                n_turns=n_turns,
                in_total=in_total,
                out_total=out_total,
                draws=draws,
            )
        )
    specs.sort(key=lambda s: (s.arrival_ts, s.task_id))
    return [
        TaskSpec(
            task_id=idx,
            arrival_ts=s.arrival_ts,
            tier=s.tier,
            tier_mult=s.tier_mult,
            specialty=s.specialty,
            n_turns=s.n_turns,
            in_total=s.in_total,
            out_total=s.out_total,
            draws=s.draws,
        )
        for idx, s in enumerate(specs)
    ]


def cyclic_next_available(
    pool_names: Sequence[str], eligible: Sequence[bool], start_idx: int
) -> Optional[int]:
    """First eligible pool in cyclic order; exhausted pools are skipped."""
    n = len(pool_names)
    if n == 0 or len(eligible) != n:
        return None
    for offset in range(n):
        idx = (start_idx + offset) % n
        if eligible[idx]:
            return idx
    return None


# ---------------------------------------------------------------------------
# Discrete-event fleet simulator
# ---------------------------------------------------------------------------


@dataclass
class PoolRuntime:
    model: PoolModel
    slots_free: List[float]
    burst_dq: Deque[List[float]] = field(default_factory=deque)
    week_used: float = 0.0
    remaining_at_urgency: float = 0.0
    natural_burn_urgency: float = 0.0
    urgency_burn: float = 0.0

    def prune_burst(self, now: float) -> None:
        cutoff = now - BURST_WINDOW_S
        while self.burst_dq and self.burst_dq[0][0] <= cutoff:
            self.burst_dq.popleft()

    def burst_used(self, now: float) -> float:
        self.prune_burst(now)
        return sum(e[1] for e in self.burst_dq)


@dataclass
class TaskRuntime:
    spec: TaskSpec
    turn_idx: int = 0
    rounds_used: int = 1
    rework_on_turn: int = 0
    attempts: int = 0
    last_turn_pool: Dict[str, float] = field(default_factory=dict)
    pool_fail_counts: Dict[str, int] = field(default_factory=dict)
    cost_usd: float = 0.0
    in_total_sum: float = 0.0
    cache_read_sum: float = 0.0
    quota_wait_s: float = 0.0
    quota_stalled: bool = False
    ever_active_killed: bool = False
    ever_stall_killed: bool = False
    exec_s: float = 0.0
    done: bool = False
    q_final: float = 0.0
    wall_s: float = 0.0
    fail_reason: Optional[str] = None


@dataclass
class TurnReservation:
    task: TaskRuntime
    pool: PoolRuntime
    start_ts: float
    finish_ts: float
    entry: List[float]
    window_idx: int
    est_cost: float
    actual_cost: float
    in_tok: float
    cache_read: float
    completed: bool
    active_killed: bool
    stall_killed: bool
    draw: AttemptDraws


@dataclass
class SeedResult:
    policy: str
    seed: int
    n_tasks: int
    metrics: Dict[str, float]
    fail_reasons: Dict[str, int]
    diagnostics: Dict[str, float] = field(default_factory=dict)


def router_score(
    policy: str,
    rt: PoolRuntime,
    now: float,
    reset_ts: float,
    cost_scale: float,
    window_start: float = 0.0,
    urgency_enabled: bool = True,
) -> float:
    p = rt.model
    reset_in_h = max(0.05, (reset_ts - now) / 3600.0)
    elapsed_h = max(0.25, (now - window_start) / 3600.0)
    b_frac = clamp(rt.burst_used(now) / p.burst_5h_limit, 0.0, 1.5)
    w_frac = clamp(rt.week_used / p.weekly_limit, 0.0, 1.5)
    # Projected expiring weekly surplus: fraction of weekly quota that will NOT
    # be consumed at the pool's current burn rate before reset, ramped up over
    # the final 36h before reset to productively burn soon-to-expire allowance.
    week_rem = max(0.0, p.weekly_limit - rt.week_used)
    burn_rate_per_h = rt.week_used / elapsed_h
    projected_natural_burn = min(week_rem, burn_rate_per_h * reset_in_h)
    expiring_frac = max(0.0, week_rem - projected_natural_burn) / max(p.weekly_limit, 1e-9)
    urgency_bonus = (
        3.0 * expiring_frac * clamp((36.0 - reset_in_h) / 36.0, 0.0, 1.0)
        if urgency_enabled else 0.0
    )
    if policy == "quota_fixed_tmo":
        return (
            0.60 * (p.uncached_cost_per_task / cost_scale)
            + 0.50 * (p.km.median_s() / 600.0)
            + 0.80 * b_frac
            + 0.80 * w_frac
            - urgency_bonus
        )
    # Kaplan-Meier survival-aware routing: penalize P(T > 300s) directly.
    s300 = p.km.s_at(DYNAMIC_BASE_TIMEOUT_S)
    exp_wall = min(p.km.median_s() * 1.25, DYNAMIC_MAX_TIMEOUT_S) / 600.0
    return (
        1.40 * s300
        + 0.60 * exp_wall
        + 0.50 * b_frac
        + 0.80 * w_frac
        - urgency_bonus
    )


def estimate_reservation_cost(task: TaskRuntime, p: PoolModel, start_ts: float) -> float:
    """The single admission/reservation estimate used by every policy."""
    last_seen = task.last_turn_pool.get(p.name)
    is_warm = last_seen is not None and (start_ts - last_seen <= CACHE_TTL_S)
    turn_scale = (
        1.0
        if (task.turn_idx == 0 and task.rework_on_turn == 0)
        else (0.65 if task.rework_on_turn == 0 else 0.55)
    )
    in_tok = task.spec.in_total * (1.0 if task.turn_idx == 0 else 0.85)
    est_hit = p.warm_hit_mean if is_warm else p.cold_hit_mean
    return max(1e-5, p.turn_cost(in_tok, task.spec.out_total * turn_scale * 0.85, est_hit))


def quota_ready_ts(rt: PoolRuntime, now: float, need: float, reset_ts: float) -> Tuple[float, bool]:
    """Return (actual earliest feasible timestamp, eventually_feasible).

    Full (never halved) reservation cost is checked against both envelopes.
    Oversized requests are rejected. Future waits are returned verbatim; the
    caller applies its wait-timeout policy rather than disguising exhaustion as
    immediate readiness.
    """
    p = rt.model
    need = max(0.0, need)
    eps = 1e-8
    if need > p.burst_5h_limit + eps or need > p.weekly_limit + eps:
        return float("inf"), False
    rt.prune_burst(now)
    earliest = now
    if p.weekly_limit - rt.week_used < need - eps:
        earliest = max(earliest, reset_ts + 1e-3)

    # Evaluate the rolling 5h envelope at the weekly-ready time without
    # destructively pruning entries at a future timestamp.
    active = [e for e in rt.burst_dq if e[0] + BURST_WINDOW_S > earliest + eps]
    used_5h = sum(e[1] for e in active)
    if p.burst_5h_limit - used_5h >= need - eps:
        return earliest, True
    deficit = need - max(0.0, p.burst_5h_limit - used_5h)
    acc = 0.0
    for ts, units in sorted(active):
        acc += units
        if acc + eps >= deficit:
            return max(earliest, ts + BURST_WINDOW_S + 1e-3), True
    # With need <= cap this is reachable only for malformed accounting; never
    # silently admit the request.
    return float("inf"), False


def assert_dispatch_quota(rt: PoolRuntime, now: float, need: float) -> None:
    """Runtime P0 invariant: every dispatch has full 5h and weekly headroom."""
    p = rt.model
    used_5h = rt.burst_used(now)
    assert math.isfinite(need) and need > 0.0, "dispatch reservation must be finite and positive"
    assert used_5h + need <= p.burst_5h_limit + 1e-7, (
        f"5h quota violated on {p.name}: used={used_5h} need={need} cap={p.burst_5h_limit}"
    )
    assert rt.week_used + need <= p.weekly_limit + 1e-7, (
        f"weekly quota violated on {p.name}: used={rt.week_used} need={need} cap={p.weekly_limit}"
    )


def execute_turn(
    calib: FleetCalibration,
    task: TaskRuntime,
    rt: PoolRuntime,
    start_ts: float,
    timeout_mode: str,
    fixed_timeout_s: float,
    peak_set: frozenset,
) -> TurnReservation:
    p = rt.model
    draw = task.spec.draws[min(task.attempts, len(task.spec.draws) - 1)]
    task.attempts += 1
    last_seen = task.last_turn_pool.get(p.name)
    is_warm = last_seen is not None and (start_ts - last_seen <= CACHE_TTL_S)
    if is_warm:
        hit = clamp(p.warm_hit_mean + p.warm_hit_std * normal_from_u(draw.u_cache), 0.30, 0.99)
        cold_extra = 0.0
    else:
        hit = clamp(p.cold_hit_mean + 0.04 * normal_from_u(draw.u_cache), 0.0, 0.45)
        cold_extra = p.cold_ttft_penalty_s * (1.0 - hit) / max(0.05, 1.0 - p.cold_hit_mean)

    turn_scale = (
        1.0
        if (task.turn_idx == 0 and task.rework_on_turn == 0)
        else (0.65 if task.rework_on_turn == 0 else 0.55)
    )
    base_dur = p.km.sample(draw.u_dur)
    raw_dur = base_dur * turn_scale * task.spec.tier_mult + cold_extra
    hour = int(((start_ts / 3600.0) + START_HOUR_UTC) % 24)
    if hour in peak_set:
        raw_dur *= PEAK_LATENCY_MULT
    raw_dur = max(5.0, raw_dur)

    is_stall = draw.u_stall < p.p_stall
    active_killed = False
    stall_killed = False
    if timeout_mode == "dynamic":
        if is_stall:
            t_stall = min(
                raw_dur * (0.15 + 0.55 * draw.u_stall_time),
                DYNAMIC_MAX_TIMEOUT_S - STALL_PROGRESS_AGE_KILL_S - 10.0,
            )
            finish_ts = start_ts + min(t_stall + STALL_PROGRESS_AGE_KILL_S, DYNAMIC_MAX_TIMEOUT_S)
            completed = False
            stall_killed = True
        elif raw_dur <= DYNAMIC_MAX_TIMEOUT_S:
            finish_ts = start_ts + raw_dur
            completed = True
        else:
            finish_ts = start_ts + DYNAMIC_MAX_TIMEOUT_S
            completed = False
            active_killed = True
    else:
        t_hard = fixed_timeout_s
        if is_stall:
            t_stall = min(raw_dur * (0.15 + 0.55 * draw.u_stall_time), t_hard * 0.90)
            finish_ts = start_ts + t_hard
            completed = False
            stall_killed = True
            _ = t_stall
        elif raw_dur <= t_hard:
            finish_ts = start_ts + raw_dur
            completed = True
        else:
            finish_ts = start_ts + t_hard
            completed = False
            active_killed = True

    dur = finish_ts - start_ts
    frac = 1.0 if completed else clamp(dur / raw_dur, 0.10, 0.95)
    in_tok = task.spec.in_total * (1.0 if task.turn_idx == 0 else 0.85)
    out_tok = task.spec.out_total * turn_scale * frac
    actual_cost = p.turn_cost(in_tok, out_tok, hit)
    est_cost = estimate_reservation_cost(task, p, start_ts)
    entry = [start_ts, est_cost]
    rt.burst_dq.append(entry)
    rt.week_used += est_cost

    task.last_turn_pool[p.name] = finish_ts
    return TurnReservation(
        task=task,
        pool=rt,
        start_ts=start_ts,
        finish_ts=finish_ts,
        entry=entry,
        window_idx=0,  # filled by caller
        est_cost=est_cost,
        actual_cost=actual_cost,
        in_tok=in_tok,
        cache_read=in_tok * hit,
        completed=completed,
        active_killed=active_killed,
        stall_killed=stall_killed,
        draw=draw,
    )


def simulate_policy(
    calib: FleetCalibration,
    policy: str,
    tasks: Sequence[TaskSpec],
    seed: int,
    timeout_mode: str = "fixed",
    fixed_timeout_s: float = FIXED_TIMEOUT_S,
    urgency_enabled: bool = True,
) -> SeedResult:
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy: {policy}")
    pool_names = calib.pool_names
    runtimes: Dict[str, PoolRuntime] = {
        name: PoolRuntime(model=calib.pools[name], slots_free=[0.0] * calib.pools[name].concurrency)
        for name in pool_names
    }
    for rt in runtimes.values():
        heapq.heapify(rt.slots_free)

    cost_scale = mean([p.uncached_cost_per_task for p in calib.pools.values()]) or 1.0
    best_pool = calib.best_quality_pool()
    peak_set = frozenset(calib.peak_utc_hours)

    # Events: (ts, kind, seq, payload); kind 0=weekly_reset, 1=urgency_start,
    # 2=task_ready, 3=turn_finished.
    events: List[Tuple[float, int, int, Any]] = []
    seq = 0

    def push(ts: float, kind: int, payload: Any) -> None:
        nonlocal seq
        heapq.heappush(events, (ts, kind, seq, payload))
        seq += 1

    periodic_keys = set()
    periodic_schedule_counts: Counter = Counter()
    duplicate_periodic_events = 0

    def push_periodic(ts: float, kind: int) -> None:
        nonlocal duplicate_periodic_events
        key = (kind, round(ts, 6))
        if key in periodic_keys:
            duplicate_periodic_events += 1
            raise AssertionError(f"periodic event scheduled twice: {key}")
        periodic_keys.add(key)
        periodic_schedule_counts[kind] += 1
        push(ts, kind, None)

    window_idx = 0
    window_start = 0.0
    reset_ts = FIRST_RESET_S
    # The 48h burn-in has its own quota state. Only the post-burn-in weekly
    # cycle contributes to headline surplus accounting.
    total_surplus_at_risk = 0.0
    total_extra_surplus_burn = 0.0

    push_periodic(reset_ts, 0)

    task_states: List[TaskRuntime] = []
    for spec in tasks:
        tr = TaskRuntime(spec=spec)
        task_states.append(tr)
        push(spec.arrival_ts, 2, tr)

    rr_idx = 0
    n_done = 0
    n_arrivals = len(task_states)
    n_tasks = sum(1 for tr in task_states if tr.spec.arrival_ts >= FIRST_RESET_S)
    n_warmup = n_arrivals - n_tasks

    def finish_task(tr: TaskRuntime, q_final: float, now: float, reason: Optional[str]) -> None:
        nonlocal n_done
        if tr.done:
            return
        tr.done = True
        tr.q_final = q_final
        tr.wall_s = max(0.0, now - tr.spec.arrival_ts)
        tr.fail_reason = reason
        n_done += 1

    def choose_pool(tr: TaskRuntime, now: float) -> Tuple[Optional[PoolRuntime], float]:
        readiness: Dict[str, Tuple[float, bool]] = {}
        for name, rt in runtimes.items():
            need = estimate_reservation_cost(tr, rt.model, now)
            readiness[name] = quota_ready_ts(rt, now, need, reset_ts)

        if policy == "api_price_greedy":
            # Cheapest-available baseline: fail over by price, then use the
            # actual earliest ready pool if every pool is quota-waiting.
            feasible = [
                (rt.model.uncached_cost_per_task, rt.model.name, readiness[rt.model.name][0], rt)
                for rt in runtimes.values() if readiness[rt.model.name][1]
            ]
            available = [x for x in feasible if x[2] <= now + 1e-6]
            if available:
                available.sort(key=lambda x: (x[0], x[1]))
                return available[0][3], now
            if feasible:
                feasible.sort(key=lambda x: (x[2], x[0], x[1]))
                return feasible[0][3], feasible[0][2]
            return None, float("inf")

        if policy == "round_robin_fixed":
            # Cyclic-next-available baseline, not a frozen exhausted pool.
            eligible = [
                readiness[name][1] and readiness[name][0] <= now + 1e-6
                for name in pool_names
            ]
            idx = cyclic_next_available(pool_names, eligible, rr_idx)
            if idx is not None:
                return runtimes[pool_names[idx]], now
            waiting = [
                (readiness[name][0], (i - rr_idx) % len(pool_names), name)
                for i, name in enumerate(pool_names) if readiness[name][1]
            ]
            if waiting:
                waiting.sort()
                ready, _distance, name = waiting[0]
                return runtimes[name], ready
            return None, float("inf")

        if policy == "static_best_pool":
            # Deliberate single-pool negative control.
            rt = runtimes[best_pool]
            ready, feasible = readiness[best_pool]
            return (rt, ready) if feasible else (None, float("inf"))

        available: List[Tuple[float, str, PoolRuntime, float]] = []
        waiting: List[Tuple[float, str, PoolRuntime]] = []
        for name in pool_names:
            rt = runtimes[name]
            ready, feasible = readiness[name]
            if not feasible:
                continue
            if ready > now + 1e-6:
                waiting.append((ready, name, rt))
                continue
            slot_wait = max(0.0, rt.slots_free[0] - now)
            score = router_score(
                policy, rt, now, reset_ts, cost_scale, window_start, urgency_enabled
            ) + slot_wait / 1800.0
            available.append((score, name, rt, ready))

        if not available:
            if waiting:
                waiting.sort(key=lambda x: (x[0], x[1]))
                ready, _name, rt = waiting[0]
                return rt, ready
            return None, float("inf")

        available.sort(key=lambda x: (x[0], x[1]))

        # Warm KV-cache session affinity (agy_fleet_full): stick to a healthy warm
        # pool for follow-up / fix turns unless quota-constrained. If that pool
        # already failed on this task (timeout/stall/defect), fail over when a
        # clearly healthier pool is available.
        if policy == "agy_fleet_full" and tr.last_turn_pool:
            warm_name = max(tr.last_turn_pool, key=lambda nm: (tr.last_turn_pool[nm], nm))
            if now - tr.last_turn_pool[warm_name] <= CACHE_TTL_S:
                for score, name, rt, ready in available:
                    if name == warm_name:
                        fails = tr.pool_fail_counts.get(warm_name, 0)
                        best_score = available[0][0]
                        if fails == 0 or score <= best_score + 0.35:
                            return rt, ready
                        break

        _score, _name, chosen, ready = available[0]
        return chosen, ready

    while events:
        now, kind, _seq, payload = heapq.heappop(events)
        if now > HORIZON_S:
            break
        if kind == 0:  # weekly reset
            for rt in runtimes.values():
                if window_idx >= 1:
                    extra = clamp(rt.urgency_burn - rt.natural_burn_urgency, 0.0, rt.remaining_at_urgency)
                    total_extra_surplus_burn += extra
                rt.urgency_burn = 0.0
                rt.natural_burn_urgency = 0.0
                rt.week_used = 0.0
            window_idx += 1
            window_start = now
            reset_ts = now + WEEKLY_WINDOW_S
            if reset_ts - URGENCY_WINDOW_S < HORIZON_S:
                push_periodic(reset_ts - URGENCY_WINDOW_S, 1)
            if reset_ts <= HORIZON_S:
                push_periodic(reset_ts, 0)
        elif kind == 1:  # urgency window opened
            elapsed_h = max(0.25, (now - window_start) / 3600.0)
            urgency_h = URGENCY_WINDOW_S / 3600.0
            for rt in runtimes.values():
                rem = max(0.0, rt.model.weekly_limit - rt.week_used)
                nat = min(rem, (rt.week_used / elapsed_h) * urgency_h)
                rt.remaining_at_urgency = max(0.0, rem - nat)  # at-risk expiring surplus
                rt.natural_burn_urgency = nat
                if window_idx >= 1:
                    total_surplus_at_risk += rt.remaining_at_urgency
        elif kind == 2:  # task ready for next turn
            tr: TaskRuntime = payload
            if tr.done:
                continue
            if tr.quota_wait_s > MAX_QUOTA_WAIT_S:
                finish_task(tr, 0.0, now, "quota")
                continue
            rt, ready = choose_pool(tr, now)
            if rt is None or not math.isfinite(ready):
                tr.quota_stalled = True
                finish_task(tr, 0.0, now, "quota")
                continue
            if ready > now + 1e-6:
                tr.quota_stalled = True
                tr.quota_wait_s += ready - now
                if tr.quota_wait_s > MAX_QUOTA_WAIT_S:
                    finish_task(tr, 0.0, now, "quota")
                else:
                    push(ready, 2, tr)
                continue
            slot_ts = rt.slots_free[0]
            if slot_ts > now + 1e-6:
                push(slot_ts + 1e-6, 2, tr)
                continue
            # Dispatch immediately on a free slot, with an explicit P0 runtime
            # invariant using the exact same estimate as execute_turn reserves.
            need = estimate_reservation_cost(tr, rt.model, now)
            assert_dispatch_quota(rt, now, need)
            heapq.heappop(rt.slots_free)
            res = execute_turn(calib, tr, rt, now, timeout_mode, fixed_timeout_s, peak_set)
            res.window_idx = window_idx
            assert abs(res.est_cost - need) <= 1e-10 * max(1.0, need), "admission/reservation estimate mismatch"
            if policy == "round_robin_fixed":
                rr_idx = (pool_names.index(rt.model.name) + 1) % len(pool_names)
            heapq.heappush(rt.slots_free, res.finish_ts)
            push(res.finish_ts, 3, res)
        elif kind == 3:  # turn finished
            res: TurnReservation = payload
            tr = res.task
            rt = res.pool
            delta = res.actual_cost - res.est_cost
            res.entry[1] = res.actual_cost
            if res.window_idx == window_idx:
                rt.week_used = max(0.0, rt.week_used + delta)
            tr.cost_usd += res.actual_cost
            tr.in_total_sum += res.in_tok
            tr.cache_read_sum += res.cache_read
            tr.exec_s += res.finish_ts - res.start_ts
            if res.active_killed:
                tr.ever_active_killed = True
            if res.stall_killed:
                tr.ever_stall_killed = True

            # Numerator and denominator both use actual/projected API-eq USD
            # spend. Every attempt counts, including failed/retried attempts.
            if (
                window_idx >= 1
                and res.window_idx == window_idx
                and reset_ts - URGENCY_WINDOW_S <= now <= reset_ts
            ):
                rt.urgency_burn += res.actual_cost

            if not res.completed:
                tr.pool_fail_counts[rt.model.name] = tr.pool_fail_counts.get(rt.model.name, 0) + 1
                tr.rounds_used += 1
                tr.rework_on_turn += 1
                if tr.rounds_used > 3:
                    finish_task(tr, 0.0, now, "stall" if res.stall_killed else "timeout")
                else:
                    push(now, 2, tr)
                continue

            q_prob, p_claim_if_clean, p_claim_if_defective = calib.quality_draw_probabilities(
                rt.model, tr.spec.specialty, tr.spec.tier_mult
            )
            truly_clean = res.draw.u_quality < q_prob
            p_claim_clean = p_claim_if_clean if truly_clean else p_claim_if_defective
            claimed_clean = res.draw.u_overclaim < p_claim_clean
            if truly_clean and claimed_clean:
                tr.rework_on_turn = 0
                if tr.turn_idx + 1 < tr.spec.n_turns:
                    tr.turn_idx += 1
                    push(now, 2, tr)
                else:
                    q_val = {1: 1.0, 2: 0.85, 3: 0.70}[tr.rounds_used]
                    finish_task(tr, q_val, now, None)
                continue

            # A non-clean claim always enters rework. A defective clean claim is
            # caught with the cross-family review probability; otherwise it is
            # an uncaught overclaim. Truly-clean false-negative claims also
            # enter rework (the observed orchestrator-stricter direction).
            caught = (not claimed_clean) or (res.draw.u_review < calib.cross_family_catch_rate)
            if caught:
                tr.pool_fail_counts[rt.model.name] = tr.pool_fail_counts.get(rt.model.name, 0) + 1
                tr.rounds_used += 1
                tr.rework_on_turn += 1
                if tr.rounds_used > 3:
                    finish_task(tr, 0.0, now, "rework_exhausted")
                else:
                    push(now, 2, tr)
            else:
                finish_task(tr, 0.0, now, "uncaught_overclaim")

    # Finalize any tasks unfinished at the horizon boundary.
    for tr in task_states:
        if not tr.done:
            finish_task(tr, 0.0, HORIZON_S, "horizon")

    measured_tasks = [tr for tr in task_states if tr.spec.arrival_ts >= FIRST_RESET_S]
    walls = sorted(tr.wall_s for tr in measured_tasks)
    completed_le2 = sum(1 for tr in measured_tasks if tr.q_final in (1.0, 0.85))
    active_kills = sum(1 for tr in measured_tasks if tr.ever_active_killed)
    quota_stalls = sum(1 for tr in measured_tasks if tr.quota_stalled)
    in_sum = sum(tr.in_total_sum for tr in measured_tasks)
    cache_sum = sum(tr.cache_read_sum for tr in measured_tasks)
    utils = [engineering_utility_v2(tr.q_final, tr.wall_s, tr.cost_usd) for tr in measured_tasks]
    fail_counts = dict(sorted(Counter(tr.fail_reason for tr in measured_tasks if tr.fail_reason).items()))
    assert total_extra_surplus_burn >= -1e-8, "negative surplus numerator"
    assert total_extra_surplus_burn <= total_surplus_at_risk + 1e-7, (
        f"surplus numerator exceeds denominator: {total_extra_surplus_burn} > {total_surplus_at_risk}"
    )
    surplus_ratio = (
        100.0 * total_extra_surplus_burn / total_surplus_at_risk
        if total_surplus_at_risk > 1e-9 else 0.0
    )

    metrics = {
        "completion_rate_pct": 100.0 * completed_le2 / max(1, n_tasks),
        "active_timeout_kill_pct": 100.0 * active_kills / max(1, n_tasks),
        "quota_stall_pct": 100.0 * quota_stalls / max(1, n_tasks),
        "expiring_surplus_utilized_pct": surplus_ratio,
        "surplus_numerator_usd": total_extra_surplus_burn,
        "surplus_denominator_usd": total_surplus_at_risk,
        "effective_cache_hit_pct": 100.0 * cache_sum / max(1.0, in_sum),
        "mean_wall_s": mean(walls),
        "p90_wall_s": quantile(walls, 0.90),
        "effective_api_eq_usd_per_task": mean([tr.cost_usd for tr in measured_tasks]),
        "engineering_utility_v2": mean(utils),
        # Extra diagnostic metrics for paper transparency.
        "r3_completion_pct": 100.0 * sum(1 for tr in measured_tasks if tr.q_final == 0.70) / max(1, n_tasks),
        "mean_exec_s": mean([tr.exec_s for tr in measured_tasks]),
        "mean_quota_wait_s": mean([tr.quota_wait_s for tr in measured_tasks]),
        "stall_kill_pct": 100.0 * sum(1 for tr in measured_tasks if tr.ever_stall_killed) / max(1, n_tasks),
        "measured_task_count": float(n_tasks),
        "warmup_tasks_excluded": float(n_warmup),
    }
    return SeedResult(
        policy=policy,
        seed=seed,
        n_tasks=n_tasks,
        metrics=metrics,
        fail_reasons=fail_counts,
        diagnostics={
            "urgency_events_scheduled": float(periodic_schedule_counts[1]),
            "weekly_resets_scheduled": float(periodic_schedule_counts[0]),
            "duplicate_periodic_events": float(duplicate_periodic_events),
            "total_arrivals_including_warmup": float(n_arrivals),
        },
    )


# ---------------------------------------------------------------------------
# Statistical aggregation, paired deltas & sensitivity sweeps
# ---------------------------------------------------------------------------


def summarize_values(vals: Sequence[float], include_values: bool = True) -> Dict[str, Any]:
    n = len(vals)
    m = mean(vals)
    s = sample_std(vals)
    half = t_crit_975(n - 1) * s / math.sqrt(n) if n >= 2 else 0.0
    out: Dict[str, Any] = {
        "mean": m,
        "std": s,
        "ci95_half": half,
        "n_seeds": n,
    }
    if include_values:
        out["values"] = list(vals)
    return out


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for incomplete beta (Numerical Recipes Lentz method)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-14:
            break
    return h


def student_t_two_sided_p(t_stat: float, df: int) -> float:
    """Exact two-sided Student-t p-value via regularized incomplete beta."""
    if df <= 0 or not math.isfinite(t_stat):
        return 1.0
    if t_stat == 0.0:
        return 1.0
    x = df / (df + t_stat * t_stat)
    a, b = 0.5 * df, 0.5
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(max(1e-300, 1.0 - x))
    )
    if x < (a + 1.0) / (a + b + 2.0):
        p = bt * _betacf(a, b, x) / a
    else:
        p = 1.0 - bt * _betacf(b, a, 1.0 - x) / b
    return clamp(p, 0.0, 1.0)


def paired_delta(vals_policy: Sequence[float], vals_base: Sequence[float]) -> Dict[str, Any]:
    diffs = [a - b for a, b in zip(vals_policy, vals_base)]
    n = len(diffs)
    m = mean(diffs)
    s = sample_std(diffs)
    se = s / math.sqrt(n) if n >= 2 else 0.0
    half = t_crit_975(n - 1) * se if n >= 2 else 0.0
    t_stat = m / se if se > 1e-15 else (0.0 if m == 0.0 else math.copysign(float("inf"), m))
    p_val = student_t_two_sided_p(t_stat, n - 1) if math.isfinite(t_stat) else 0.0
    return {
        "mean_diff": m,
        "std_diff": s,
        "ci95_half": half,
        "t_stat": t_stat,
        "p_value": p_val,
        "wins": sum(1 for d in diffs if d > 0),
        "losses": sum(1 for d in diffs if d < 0),
        "n_seeds": n,
        "values": diffs,
    }


def aggregate_policy_runs(runs: Sequence[SeedResult], include_values: bool = True) -> Dict[str, Any]:
    metric_names = list(runs[0].metrics.keys()) if runs else []
    return {
        name: summarize_values([r.metrics[name] for r in runs], include_values=include_values)
        for name in metric_names
    }


def run_timeout_sweep(
    calib: FleetCalibration, streams: Dict[int, List[TaskSpec]]
) -> Dict[str, Any]:
    points: List[Dict[str, Any]] = []
    configs: List[Tuple[Any, str, float]] = [(f"fixed_{t}", "fixed", float(t)) for t in TIMEOUT_SWEEP_FIXED]
    configs.append(("dynamic_300_900", "dynamic", FIXED_TIMEOUT_S))
    for label, mode, fixed_s in configs:
        runs = [
            simulate_policy(calib, "agy_fleet_full", streams[s], s, timeout_mode=mode, fixed_timeout_s=fixed_s)
            for s in sorted(streams)
        ]
        agg = aggregate_policy_runs(runs, include_values=False)
        points.append(
            {
                "timeout": label,
                "timeout_mode": mode,
                "fixed_timeout_s": fixed_s if mode == "fixed" else None,
                "metrics": {
                    k: agg[k]
                    for k in (
                        "active_timeout_kill_pct",
                        "stall_kill_pct",
                        "completion_rate_pct",
                        "mean_wall_s",
                        "p90_wall_s",
                        "engineering_utility_v2",
                    )
                },
            }
        )
    return {
        "description": "Deadline-matched fixed hard timeouts 120..900s (including fixed_900) vs activity-renewing dynamic 300->900s on agy_fleet_full routing.",
        "dynamic_mode_assumption": DYNAMIC_MODE_ASSUMPTION,
        "routing_policy": "agy_fleet_full",
        "points": points,
    }


def run_quota_pressure_sweep(
    calib: FleetCalibration, seed_list: Sequence[int], tasks: int
) -> Dict[str, Any]:
    points: List[Dict[str, Any]] = []
    for mult in QUOTA_SWEEP_MULTIPLIERS:
        streams = {s: build_task_stream(calib, s, tasks, intensity=mult) for s in seed_list}
        pol_stats: Dict[str, Any] = {}
        for pol in SWEEP_POLICIES:
            mode = "dynamic" if pol == "agy_fleet_full" else "fixed"
            runs = [
                simulate_policy(calib, pol, streams[s], s, timeout_mode=mode, fixed_timeout_s=FIXED_TIMEOUT_S)
                for s in seed_list
            ]
            agg = aggregate_policy_runs(runs, include_values=False)
            pol_stats[pol] = {
                k: agg[k]
                for k in (
                    "completion_rate_pct",
                    "quota_stall_pct",
                    "active_timeout_kill_pct",
                    "expiring_surplus_utilized_pct",
                    "mean_wall_s",
                    "effective_api_eq_usd_per_task",
                    "engineering_utility_v2",
                )
            }
        points.append({"multiplier": mult, "n_tasks_per_seed": len(streams[seed_list[0]]), "policies": pol_stats})
    return {
        "description": "Workload intensity multipliers over the 9-day arrival horizon (48h burn-in plus a measured week; paired CRN across policies).",
        "multipliers": list(QUOTA_SWEEP_MULTIPLIERS),
        "policies": list(SWEEP_POLICIES),
        "points": points,
    }


def run_harness(calib: FleetCalibration, seeds: int, tasks: int) -> Dict[str, Any]:
    finalize_quota_envelopes(calib, tasks=tasks)
    seed_list = list(range(seeds))
    streams = {s: build_task_stream(calib, s, tasks) for s in seed_list}
    by_policy: Dict[str, List[SeedResult]] = {}
    for pol in POLICIES:
        mode = "dynamic" if pol in {"fleet_no_cache_affinity", "agy_fleet_full"} else "fixed"
        by_policy[pol] = [
            simulate_policy(calib, pol, streams[s], s, timeout_mode=mode, fixed_timeout_s=FIXED_TIMEOUT_S)
            for s in seed_list
        ]

    summaries = {pol: aggregate_policy_runs(by_policy[pol], include_values=True) for pol in POLICIES}
    no_urgency_runs = [
        simulate_policy(
            calib,
            "agy_fleet_full",
            streams[s],
            s,
            timeout_mode="dynamic",
            fixed_timeout_s=FIXED_TIMEOUT_S,
            urgency_enabled=False,
        )
        for s in seed_list
    ]
    no_urgency_summary = aggregate_policy_runs(no_urgency_runs, include_values=True)
    results: Dict[str, Any] = {}
    for pol in POLICIES:
        agg = summaries[pol]
        fail_totals: Counter = Counter()
        for r in by_policy[pol]:
            fail_totals.update(r.fail_reasons)
        entry: Dict[str, Any] = {
            "timeout_mode": "dynamic_300_900" if pol in {"fleet_no_cache_affinity", "agy_fleet_full"} else "fixed_300",
            "metrics": agg,
            "fail_reason_counts": dict(sorted(fail_totals.items())),
        }
        for base in ("api_price_greedy", "quota_fixed_tmo"):
            if pol != base:
                entry[f"paired_vs_{base}"] = {
                    m: paired_delta(agg[m]["values"], summaries[base][m]["values"])
                    for m in agg
                }
        results[pol] = entry

    ablation_metrics = (
        "expiring_surplus_utilized_pct",
        "surplus_numerator_usd",
        "surplus_denominator_usd",
        "completion_rate_pct",
        "effective_api_eq_usd_per_task",
        "engineering_utility_v2",
    )

    return {
        "results": results,
        "sensitivity": {
            "timeout_sweep": run_timeout_sweep(calib, streams),
            "quota_pressure_sweep": run_quota_pressure_sweep(calib, seed_list, tasks),
            "no_urgency_ablation": {
                "description": (
                    "Direct paired ablation of only the expiring-surplus urgency routing bonus. "
                    "Both arms use identical full-fleet routing, dynamic timeouts, and actual-USD "
                    "surplus numerator/denominator accounting."
                ),
                "policies": {
                    "agy_fleet_full": {
                        m: summaries["agy_fleet_full"][m] for m in ablation_metrics
                    },
                    "fleet_no_urgency": {m: no_urgency_summary[m] for m in ablation_metrics},
                },
                "paired_full_minus_no_urgency": {
                    m: paired_delta(
                        summaries["agy_fleet_full"][m]["values"],
                        no_urgency_summary[m]["values"],
                    )
                    for m in ablation_metrics
                },
            },
        },
    }


def serialize_calibration(calib: FleetCalibration) -> Dict[str, Any]:
    pools_out: Dict[str, Any] = {}
    for name in calib.pool_names:
        p = calib.pools[name]
        # Downsample KM step curve to at most 40 auditable (t, S(t)) points.
        n_pts = len(p.km.times)
        if n_pts <= 40:
            idxs = list(range(n_pts))
        else:
            idxs = sorted(set(int(round(i * (n_pts - 1) / 39.0)) for i in range(40)))
        curve = [[p.km.times[i], p.km.surv[i]] for i in idxs]
        pools_out[name] = {
            "family": p.family,
            "n_runs": p.n_runs,
            "exit_class_counts": p.exit_counts,
            "duration_km": {
                "n_events_ok": p.km.n_events,
                "n_competing_operational": p.km.n_competing,
                "n_right_censored": p.km.n_censored,
                "censoring_rule": (
                    "ok/ok_extended=completion event; other non-OK exits=competing terminal event; "
                    "timeout_generating/working/in_tool and running=right-censored"
                ),
                "s0": p.km.surv[0],
                "s_at_120_300_600_900": {str(t): p.km.s_at(t) for t in (120, 300, 600, 900)},
                "median_s": p.km.median_s(),
                "p90_s": p.km.p90_s(),
                "max_observed_s": p.km.times[-1],
                "tail_model": {
                    "family": p.km.tail_family,
                    "mu": p.km.mu,
                    "sigma": p.km.sigma,
                },
                "curve_points": curve,
            },
            "true_stall": {
                "n_stalled": p.exit_counts.get("timeout_stalled", 0),
                "raw_stall_rate": p.exit_counts.get("timeout_stalled", 0) / p.n_runs,
                "shrunk_p_stall": p.p_stall,
            },
            "cache": {
                "warm_hit_mean": p.warm_hit_mean,
                "warm_hit_std": p.warm_hit_std,
                "cold_hit_mean": p.cold_hit_mean,
                "cold_hit_source": p.cold_hit_source,
                "n_warm_obs": p.n_warm_obs,
                "n_cold_obs": p.n_cold_obs,
                "cold_ttft_penalty_s": p.cold_ttft_penalty_s,
                "cache_discount": CACHE_DISCOUNT,
                "cache_ttl_s": CACHE_TTL_S,
            },
            "cost": {
                "input_usd_per_mtok": p.input_rate * 1e6,
                "output_usd_per_mtok": p.output_rate * 1e6,
                "uncached_cost_per_task": p.uncached_cost_per_task,
                "cost_source": p.cost_source,
                "median_in_total_tokens": p.median_in_total,
                "median_out_tokens": p.median_out,
            },
            "quality": {
                "calibration_filter": (
                    "role in project-coding/fast-task; exit ok/ok_extended; outcome clean/rework/"
                    "takeover/fail; outcome_source != auto-exit"
                ),
                "raw_clean_rate": p.raw_clean_rate,
                "shrunk_clean_rate": p.shrunk_clean_rate,
                "raw_claimed_clean_rate": p.raw_claim_clean_rate,
                "shrunk_claimed_clean_rate": p.shrunk_claim_clean_rate,
                "shrinkage_kappa": SHRINKAGE_KAPPA,
                "n_reviewed": p.n_reviewed,
                "n_clean": p.n_clean,
                "specialty_claimed_clean_rates": p.specialty_claim_clean,
                "specialty_clean_rates": p.specialty_clean,
            },
            "quota": {
                "unit": "api_eq_usd" if "no_cost_field" not in p.cost_source else "weighted_mtok_eq",
                "burst_5h_limit": p.burst_5h_limit,
                "weekly_limit": p.weekly_limit,
                "usage_share": p.usage_share,
                "median_task_cost": p.median_task_cost,
                "burst_headroom_mult": BURST_HEADROOM_MULT,
                "weekly_headroom_mult": WEEKLY_HEADROOM_MULT,
                "empirical_peak_5h": p.empirical_peak_5h,
                "empirical_weekly_rate": p.empirical_weekly_rate,
                "concurrency_slots": p.concurrency,
                "observed_max_overlap": p.observed_max_overlap,
                "source": p.quota_source,
            },
        }
    return {
        "n_traces_total": calib.n_traces_total,
        "n_traces_used_active_pools": calib.n_traces_used,
        "is_fallback_fixture": calib.is_fallback_fixture,
        "excluded_pools": calib.excluded_pools,
        "global": {
            "clean_rate": calib.global_clean_rate,
            "claimed_clean_rate": calib.global_claim_clean_rate,
            "stall_rate": calib.global_stall_rate,
            "overclaim_rate": calib.overclaim_rate,
            "overclaim_conditioning": "P(defective | claimed_clean)",
            "overclaim_source": calib.overclaim_source,
            "orchestrator_stricter_rate": calib.orchestrator_stricter_rate,
            "orchestrator_stricter_conditioning": "P(true_clean | claimed_not_clean)",
            "orchestrator_stricter_source": "summary_all_time_7/(84-62)",
            "cross_family_catch_rate": calib.cross_family_catch_rate,
            "catch_source": calib.catch_source,
            "complexity_tier_multipliers": calib.tier_multipliers,
            "complexity_tier_frequencies": calib.tier_frequencies,
            "token_model": {
                "per_turn_context_median": quantile(calib.in_total_samples, 0.50),
                "per_turn_context_mean": mean(calib.in_total_samples),
                "per_turn_output_median": quantile(calib.out_samples, 0.50),
                "per_turn_output_mean": mean(calib.out_samples),
                "raw_run_in_total_median": calib.raw_run_in_total_median,
                "median_internal_steps_per_run": calib.median_steps_per_run,
            },
            "peak_utc_hours": calib.peak_utc_hours,
            "peak_latency_multiplier": PEAK_LATENCY_MULT,
            "hourly_duration_factors": {str(h): f for h, f in sorted(calib.hour_factors.items())},
        },
        "pools": pools_out,
        "notes": calib.notes,
    }


def round_floats(obj: Any, ndigits: int = 6) -> Any:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None
        r = round(obj, ndigits)
        return 0.0 if r == 0.0 else r
    if isinstance(obj, dict):
        return {k: round_floats(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [round_floats(v, ndigits) for v in obj]
    return obj


def build_output_document(
    calib: FleetCalibration,
    harness: Dict[str, Any],
    traces_path: str,
    trace_sha256: str,
    seeds: int,
    tasks: int,
) -> Dict[str, Any]:
    doc = {
        "schema_version": "1.0",
        "config": {
            "traces_path": traces_path,
            "trace_sha256": trace_sha256,
            "is_fallback_fixture": calib.is_fallback_fixture,
            "seeds": seeds,
            "tasks": tasks,
            "horizon_h": HORIZON_S / 3600.0,
            "first_weekly_reset_h": FIRST_RESET_S / 3600.0,
            "weekly_window_h": WEEKLY_WINDOW_S / 3600.0,
            "policies": list(POLICIES),
            "policy_descriptions": {
                "api_price_greedy": "Cheapest-available with price-ordered quota failover.",
                "round_robin_fixed": "Cyclic-next-available; advances past quota-exhausted pools.",
                "static_best_pool": "Single-best-quality-pool negative control (no failover).",
                "quota_fixed_tmo": "Quota/survival/cost routing with fixed 300s timeout.",
                "fleet_no_cache_affinity": "Full dynamic routing without warm-session affinity.",
                "agy_fleet_full": "Full dynamic routing with warm affinity and urgency bonus.",
            },
            "headline_task_metric_rule": "Only arrivals at or after 48h are measured; burn-in arrivals still consume pool/quota state.",
            "dynamic_mode_assumption": DYNAMIC_MODE_ASSUMPTION,
            "constants": {
                "min_pool_n": MIN_POOL_N,
                "shrinkage_kappa": SHRINKAGE_KAPPA,
                "cache_discount": CACHE_DISCOUNT,
                "default_warm_hit": DEFAULT_WARM_HIT,
                "default_cold_hit": DEFAULT_COLD_HIT,
                "default_overclaim_rate": DEFAULT_OVERCLAIM_RATE,
                "default_orchestrator_stricter_rate": DEFAULT_ORCHESTRATOR_STRICTER_RATE,
                "default_cross_family_catch_rate": DEFAULT_CROSS_FAMILY_CATCH,
                "fixed_timeout_s": FIXED_TIMEOUT_S,
                "dynamic_base_timeout_s": DYNAMIC_BASE_TIMEOUT_S,
                "dynamic_max_timeout_s": DYNAMIC_MAX_TIMEOUT_S,
                "timeout_sweep_fixed": list(TIMEOUT_SWEEP_FIXED),
                "stall_progress_age_kill_s": STALL_PROGRESS_AGE_KILL_S,
                "cache_ttl_s": CACHE_TTL_S,
                "peak_latency_multiplier": PEAK_LATENCY_MULT,
                "max_quota_wait_s": MAX_QUOTA_WAIT_S,
                "burst_headroom_mult": BURST_HEADROOM_MULT,
                "weekly_headroom_mult": WEEKLY_HEADROOM_MULT,
                "min_tasks_per_5h": MIN_TASKS_PER_5H,
                "cold_prefill_tokens_per_s": COLD_PREFILL_TOKENS_PER_S,
                "burn_in_h": FIRST_RESET_S / 3600.0,
                "utility_v2": {
                    "formula": "clamp[0,100](Q * (100 - 100*0.09*t/(t+600) - 100*0.06*c/(c+5)))",
                    "q_r1": 1.0,
                    "q_r2": 0.85,
                    "q_r3": 0.70,
                    "q_fail": 0.0,
                    "t_unit": "seconds",
                    "c_unit": "api_eq_usd",
                },
            },
        },
        "calibration": serialize_calibration(calib),
        "results": harness["results"],
        "sensitivity": harness["sensitivity"],
    }
    return round_floats(doc, 6)


# ---------------------------------------------------------------------------
# Markdown reporting
# ---------------------------------------------------------------------------


def format_markdown_table(doc: Dict[str, Any]) -> str:
    res = doc["results"]
    cols = [
        ("Completion % (<=2R)", "completion_rate_pct", 2),
        ("Active Kills %", "active_timeout_kill_pct", 2),
        ("Quota Stall %", "quota_stall_pct", 2),
        ("Surplus Used %", "expiring_surplus_utilized_pct", 2),
        ("Surplus Num $", "surplus_numerator_usd", 2),
        ("Surplus Den $", "surplus_denominator_usd", 2),
        ("Cache Hit %", "effective_cache_hit_pct", 2),
        ("Mean Wall s", "mean_wall_s", 1),
        ("P90 Wall s", "p90_wall_s", 1),
        ("API-eq $/Task", "effective_api_eq_usd_per_task", 4),
        ("Utility v2", "engineering_utility_v2", 2),
    ]
    header = "| Policy | " + " | ".join(c[0] for c in cols) + " |"
    sep = "|---|" + "|".join("---:" for _ in cols) + "|"
    lines = [header, sep]
    for pol in POLICIES:
        if pol not in res:
            continue
        m = res[pol]["metrics"]
        cells = []
        for _label, key, digits in cols:
            mu = m[key]["mean"]
            ci = m[key]["ci95_half"]
            cells.append(f"{mu:.{digits}f} ± {ci:.{digits}f}")
        lines.append(f"| `{pol}` | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Self-test suite (uses built-in fallback fixture ONLY here)
# ---------------------------------------------------------------------------


def run_self_test(seeds: int, tasks: int) -> int:
    checks: List[Tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))

    print("Running fleet_sim self-test (built-in fallback fixture)...")

    # 1. Hand-computed Kaplan-Meier with right-censoring.
    km_toy = kaplan_meier([(10.0, 1), (20.0, 0), (30.0, 1), (40.0, 1)])
    expected = [(0.0, 1.0), (10.0, 0.75), (20.0, 0.75), (30.0, 0.375), (40.0, 0.0)]
    km_ok = (
        len(km_toy.times) == len(expected)
        and all(abs(t - et) < 1e-12 and abs(s - es) < 1e-12 for (t, s), (et, es) in zip(zip(km_toy.times, km_toy.surv), expected))
    )
    check("km_hand_computed_with_censoring", km_ok, f"curve={list(zip(km_toy.times, km_toy.surv))}")

    km_competing = kaplan_meier([(10.0, 1), (20.0, 2), (30.0, 0), (40.0, 1)])
    competing_ok = (
        km_competing.n_events == 2
        and km_competing.n_competing == 1
        and km_competing.n_censored == 1
        and all(abs(a - b) < 1e-12 for a, b in zip(km_competing.surv, [1.0, 0.75, 0.5, 0.5, 0.0]))
    )
    check("km_operational_failures_are_competing_events", competing_ok)

    tail_toy = KMSurvival(
        times=[0.0, 100.0, 300.0],
        surv=[1.0, 0.8, 0.5],
        n_events=1,
        n_censored=1,
        mu=math.log(300.0),
        sigma=0.8,
    )
    s600, s900 = tail_toy.s_at(600.0), tail_toy.s_at(900.0)
    tail_ok = (
        s600 > s900
        and abs(tail_toy.sample(1.0 - s600) - 600.0) < 1e-4
        and abs(tail_toy.quantile_s(1.0 - s900) - 900.0) < 1e-4
    )
    check("km_lognormal_tail_declines_and_inverse_matches_s_at", tail_ok, f"S600={s600:.6f}, S900={s900:.6f}")

    # 2. Utility v2 exact spot checks.
    util_cases = [
        ((0.0, 300.0, 1.0), 0.0),
        ((1.0, 0.0, 0.0), 100.0),
        ((1.0, 600.0, 5.0), 92.5),
        ((0.85, 600.0, 5.0), 78.625),
        ((0.70, 0.0, 0.0), 70.0),
        ((0.70, 600.0, 5.0), 64.75),
    ]
    util_ok = all(abs(engineering_utility_v2(*args) - exp) < 1e-9 for args, exp in util_cases)
    util_clamp_ok = engineering_utility_v2(1.0, 1e12, 1e12) >= 0.0 and engineering_utility_v2(0.0, 10.0, 0.1) == 0.0
    check("engineering_utility_v2_exact_spot_checks", util_ok and util_clamp_ok,
          f"U(1,600,5)={engineering_utility_v2(1.0, 600.0, 5.0):.4f}")

    # 3. Standard 90% cached-input discount.
    c_full = effective_input_tokens(100_000.0, 0.0)
    c_warm = effective_input_tokens(100_000.0, 0.90)
    c_cold = effective_input_tokens(100_000.0, 0.15)
    disc_ok = abs(c_full - 100_000.0) < 1e-9 and abs(c_warm - 19_000.0) < 1e-9 and abs(c_cold - 86_500.0) < 1e-9
    check("cache_discount_90pct_exact", disc_ok, f"warm/cold effective input ratio={c_warm / c_cold:.4f}")

    # 4. Inverse-normal CDF sanity.
    ppf_ok = abs(normal_ppf(0.5)) < 1e-9 and abs(normal_ppf(0.975) - 1.9599639845) < 1e-6
    check("normal_ppf_accuracy", ppf_ok)

    # Calibrate on built-in fixture.
    fixture = build_fallback_fixture()
    calib = calibrate_fleet([parse_run(r) for r in fixture if parse_run(r) is not None], is_fallback_fixture=True)

    # 5. Active pool min-n filter.
    check(
        "min_pool_n_filter",
        "tiny-fallback" in calib.excluded_pools and "tiny-fallback" not in calib.pools and len(calib.pools) == 7,
        f"active={calib.pool_names}, excluded={list(calib.excluded_pools)}",
    )

    # 6. KM monotonicity, S(0)=1, and bounds on all calibrated pools.
    mono_ok = True
    grid = [0.0, 30.0, 60.0, 120.0, 180.0, 240.0, 300.0, 450.0, 600.0, 900.0, 1800.0]
    for p in calib.pools.values():
        vals = [p.km.s_at(t) for t in grid]
        if abs(p.km.surv[0] - 1.0) > 1e-12 or any(v < -1e-12 or v > 1.0 + 1e-12 for v in vals):
            mono_ok = False
        if any(vals[i + 1] > vals[i] + 1e-12 for i in range(len(vals) - 1)):
            mono_ok = False
        if any(p.km.surv[i + 1] > p.km.surv[i] + 1e-12 for i in range(len(p.km.surv) - 1)):
            mono_ok = False
    check("km_monotonicity_all_pools_S0_eq_1", mono_ok, f"checked {len(calib.pools)} pools")

    # 7. Censoring classification: active timeouts censored, ok events, stalls separate.
    gpt = calib.pools["gpt-pi"]
    n_ok = sum(gpt.exit_counts.get(c, 0) for c in COMPLETION_EXIT_CLASSES)
    n_active_to = sum(gpt.exit_counts.get(c, 0) for c in ACTIVE_TIMEOUT_CLASSES)
    n_expected_censored = sum(gpt.exit_counts.get(c, 0) for c in CENSORED_EXIT_CLASSES)
    censor_ok = (
        gpt.km.n_events == n_ok
        and gpt.km.n_censored == n_expected_censored
        and gpt.km.n_competing == gpt.n_runs - n_ok - n_expected_censored
        and gpt.exit_counts.get("timeout_stalled", 0) > 0
        and 0.0 < gpt.p_stall < 0.5
        and n_active_to > 0
    )
    check("km_active_timeout_censoring_and_separate_stall", censor_ok,
          f"events={gpt.km.n_events}, competing={gpt.km.n_competing}, censored={gpt.km.n_censored}, p_stall={gpt.p_stall:.4f}")

    quality_base = {
        "pool": "gpt-pi", "role": "project-coding", "exit_class": "ok",
        "outcome": "clean", "outcome_source": "orchestrator", "duration_s": 10.0,
    }
    quality_filter_ok = (
        is_quality_calibration_run(parse_run(quality_base))
        and is_quality_calibration_run(parse_run({**quality_base, "role": "fast-task", "exit_class": "ok_extended"}))
        and not is_quality_calibration_run(parse_run({**quality_base, "role": "review"}))
        and not is_quality_calibration_run(parse_run({**quality_base, "outcome_source": "auto-exit"}))
        and not is_quality_calibration_run(parse_run({**quality_base, "exit_class": "error"}))
    )
    check("quality_filter_excludes_reviews_auto_exit_and_operational_failures", quality_filter_ok)

    q_true, p_claim_clean, p_claim_defect = calib.quality_draw_probabilities(gpt, "backend", 1.0)
    implied_c = q_true * p_claim_clean + (1.0 - q_true) * p_claim_defect
    implied_overclaim = (1.0 - q_true) * p_claim_defect / max(implied_c, 1e-12)
    bayes_ok = abs(implied_overclaim - calib.overclaim_rate) < 1e-9 and all(
        0.0 <= x <= 1.0 for x in (q_true, p_claim_clean, p_claim_defect, implied_c)
    )
    check("overclaim_bayes_conditioning_direction", bayes_ok, f"P(defective|claimed_clean)={implied_overclaim:.6f}")

    quota_rt = PoolRuntime(model=gpt, slots_free=[0.0])
    quota_rt.burst_dq.append([0.0, gpt.burst_5h_limit])
    burst_ready, burst_feasible = quota_ready_ts(quota_rt, 100.0, 1e-4, FIRST_RESET_S)
    quota_rt.burst_dq.clear()
    quota_rt.week_used = gpt.weekly_limit
    weekly_ready, weekly_feasible = quota_ready_ts(quota_rt, 100.0, 1e-4, 1000.0)
    _oversized_ready, oversized_feasible = quota_ready_ts(
        quota_rt, 100.0, gpt.burst_5h_limit * 2.0, 1000.0
    )
    dispatch_rejected = False
    try:
        assert_dispatch_quota(quota_rt, 100.0, 1e-4)
    except AssertionError:
        dispatch_rejected = True
    quota_wait_ok = (
        burst_feasible and math.isfinite(burst_ready) and burst_ready > 100.0
        and weekly_feasible and abs(weekly_ready - 1000.001) < 1e-8
        and not oversized_feasible and dispatch_rejected
    )
    check("quota_wait_returns_actual_timestamp_and_rejects_bypass", quota_wait_ok,
          f"burst_ready={burst_ready:.3f}, weekly_ready={weekly_ready:.3f}")

    rr_names = ["a", "b", "c"]
    rr_next = cyclic_next_available(rr_names, [False, True, True], 0)
    rr_skip_two = cyclic_next_available(rr_names, [False, False, True], 1)
    check("cyclic_round_robin_skips_exhausted_pools", rr_next == 1 and rr_skip_two == 2)

    day_repeat_delta = diurnal_arrival_ts(0.1 + 1.0 / 9.0, 0.2) - diurnal_arrival_ts(0.1, 0.2)
    check("diurnal_24h_weights_repeat_daily", abs(day_repeat_delta - 86400.0) < 1e-8)

    # 8. No silent fallback outside --self-test.
    refused = False
    try:
        calibrate_fleet([], is_fallback_fixture=False)
    except ValueError:
        refused = True
    check("refuses_empty_traces_without_fallback", refused)

    # Full harness twice for bitwise reproducibility.
    h1 = run_harness(calib, seeds=seeds, tasks=tasks)
    h2 = run_harness(calib, seeds=seeds, tasks=tasks)
    doc1 = build_output_document(calib, h1, "<self-test-fixture>", "fixture", seeds, tasks)
    doc2 = build_output_document(calib, h2, "<self-test-fixture>", "fixture", seeds, tasks)
    s1 = json.dumps(doc1, sort_keys=True, separators=(",", ":"))
    s2 = json.dumps(doc2, sort_keys=True, separators=(",", ":"))
    check("bitwise_json_determinism_same_seed", s1 == s2, f"json_bytes={len(s1)}")

    res = doc1["results"]
    # 9. Required policies, metrics, and bounds.
    req_metrics = (
        "completion_rate_pct",
        "active_timeout_kill_pct",
        "quota_stall_pct",
        "expiring_surplus_utilized_pct",
        "surplus_numerator_usd",
        "surplus_denominator_usd",
        "effective_cache_hit_pct",
        "mean_wall_s",
        "p90_wall_s",
        "effective_api_eq_usd_per_task",
        "engineering_utility_v2",
    )
    bounds_ok = set(res.keys()) == set(POLICIES)
    for pol in POLICIES:
        for m in req_metrics:
            st = res[pol]["metrics"].get(m, {})
            if not all(k in st for k in ("mean", "std", "ci95_half")):
                bounds_ok = False
                break
            if m.endswith("_pct") and not (0.0 <= st["mean"] <= 100.0):
                bounds_ok = False
            if m == "engineering_utility_v2" and not (0.0 <= st["mean"] <= 100.0):
                bounds_ok = False
    check("all_6_policies_and_metric_bounds", bounds_ok)

    # 10. Invariant: dynamic timeout reduces active-timeout kills vs fixed 300s.
    kills_full = res["agy_fleet_full"]["metrics"]["active_timeout_kill_pct"]["mean"]
    kills_quota_fixed = res["quota_fixed_tmo"]["metrics"]["active_timeout_kill_pct"]["mean"]
    kills_nocache = res["fleet_no_cache_affinity"]["metrics"]["active_timeout_kill_pct"]["mean"]
    check(
        "dynamic_timeout_reduces_active_kills_vs_fixed_300s",
        kills_full < kills_quota_fixed and kills_nocache < kills_quota_fixed,
        f"dynamic_full={kills_full:.2f}% vs fixed_quota={kills_quota_fixed:.2f}%",
    )

    # 11. Invariant: warm session cache affinity increases effective cache hit %.
    hit_full = res["agy_fleet_full"]["metrics"]["effective_cache_hit_pct"]["mean"]
    hit_nocache = res["fleet_no_cache_affinity"]["metrics"]["effective_cache_hit_pct"]["mean"]
    check(
        "cache_affinity_increases_effective_cache_hit_pct",
        hit_full > hit_nocache,
        f"full={hit_full:.2f}% vs no_affinity={hit_nocache:.2f}%",
    )

    # 12. Paired CRN deltas & sensitivity sweeps.
    paired = res["agy_fleet_full"].get("paired_vs_quota_fixed_tmo", {})
    paired_ok = all(
        len(paired[m]["values"]) == seeds and abs(mean(paired[m]["values"]) - paired[m]["mean_diff"]) < 1e-5
        for m in req_metrics
    )
    ts = doc1["sensitivity"]["timeout_sweep"]["points"]
    qs = doc1["sensitivity"]["quota_pressure_sweep"]["points"]
    sweeps_ok = (
        [p["timeout"] for p in ts] == [f"fixed_{t}" for t in TIMEOUT_SWEEP_FIXED] + ["dynamic_300_900"]
        and any(p["timeout"] == "fixed_900" for p in ts)
        and "dynamic_mode_assumption" in doc1["sensitivity"]["timeout_sweep"]
        and [p["multiplier"] for p in qs] == list(QUOTA_SWEEP_MULTIPLIERS)
        and all(set(p["policies"].keys()) == set(SWEEP_POLICIES) for p in qs)
    )
    # Dynamic timeout must also strictly beat fixed 300s active kills in the sweep.
    sweep_dyn_kills = ts[-1]["metrics"]["active_timeout_kill_pct"]["mean"]
    sweep_fix_kills = [p for p in ts if p["timeout"] == "fixed_300"][0]["metrics"]["active_timeout_kill_pct"]["mean"]
    sweeps_ok = sweeps_ok and sweep_dyn_kills < sweep_fix_kills
    check("paired_crn_deltas_and_sensitivity_sweeps", paired_ok and sweeps_ok,
          f"sweep_kills_300s={sweep_fix_kills:.2f}% -> dynamic={sweep_dyn_kills:.2f}%")

    probe_stream = build_task_stream(calib, 0, tasks)
    probe = simulate_policy(calib, "agy_fleet_full", probe_stream, 0, timeout_mode="dynamic")
    expected_measured = sum(1 for spec in probe_stream if spec.arrival_ts >= FIRST_RESET_S)
    warmup_ok = (
        probe.n_tasks == expected_measured
        and probe.metrics["measured_task_count"] == expected_measured
        and probe.metrics["warmup_tasks_excluded"] == len(probe_stream) - expected_measured
        and probe.n_tasks < len(probe_stream)
        and probe.metrics["warmup_tasks_excluded"] > 0
    )
    check("warmup_arrivals_excluded_from_headline_counts", warmup_ok,
          f"measured={probe.n_tasks}, warmup_excluded={probe.metrics['warmup_tasks_excluded']:.0f}")

    surplus_pairs = zip(
        res["agy_fleet_full"]["metrics"]["surplus_numerator_usd"]["values"],
        res["agy_fleet_full"]["metrics"]["surplus_denominator_usd"]["values"],
    )
    surplus_ok = (
        probe.diagnostics["urgency_events_scheduled"] == 1.0
        and probe.diagnostics["weekly_resets_scheduled"] == 2.0
        and probe.diagnostics["duplicate_periodic_events"] == 0.0
        and all(-1e-8 <= num <= den + 1e-6 for num, den in surplus_pairs)
    )
    check("surplus_events_once_and_zero_le_numerator_le_denominator", surplus_ok)

    no_urgency = doc1["sensitivity"].get("no_urgency_ablation", {})
    no_urgency_ok = (
        set(no_urgency.get("policies", {})) == {"agy_fleet_full", "fleet_no_urgency"}
        and len(no_urgency.get("paired_full_minus_no_urgency", {}).get("surplus_numerator_usd", {}).get("values", [])) == seeds
    )
    check("direct_no_urgency_paired_ablation_present", no_urgency_ok)

    n_pass = sum(1 for _, ok, _ in checks if ok)
    print(f"\nSelf-test summary: {n_pass}/{len(checks)} checks passed (seeds={seeds}, tasks={tasks}).")
    if n_pass != len(checks):
        for name, ok, detail in checks:
            if not ok:
                print(f"  FAILED: {name} {detail}", file=sys.stderr)
        return 1
    return 0


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description="Deterministic trace-calibrated simulator & ablation harness for T131 agy-fleet."
    )
    parser.add_argument("--traces", default="data/anonymized_runs.jsonl", help="Input JSONL trace path.")
    parser.add_argument("--out", default="data/sim_results.json", help="Output JSON results path.")
    parser.add_argument("--seeds", type=int, default=20, help="Number of paired seeds (default: 20).")
    parser.add_argument("--tasks", type=int, default=500, help="Tasks per seed at 1.0x intensity (default: 500).")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run unit checks, determinism, and policy invariants on the built-in fallback fixture.",
    )
    args = parser.parse_args(raw_argv)

    if args.seeds < 1 or args.tasks < 1:
        parser.error("--seeds and --tasks must be positive integers.")

    if args.self_test:
        explicit_scale = any(a == "--seeds" or a.startswith("--seeds=") or a == "--tasks" or a.startswith("--tasks=") for a in raw_argv)
        st_seeds = args.seeds if explicit_scale else min(args.seeds, 4)
        st_tasks = args.tasks if explicit_scale else min(args.tasks, 150)
        return run_self_test(st_seeds, st_tasks)

    # Real-trace mode: NEVER fall back to synthetic fixtures.
    records = load_traces(args.traces)
    calib = calibrate_fleet(records, is_fallback_fixture=False)
    harness = run_harness(calib, seeds=args.seeds, tasks=args.tasks)
    doc = build_output_document(
        calib=calib,
        harness=harness,
        traces_path=args.traces,
        trace_sha256=sha256_file(args.traces),
        seeds=args.seeds,
        tasks=args.tasks,
    )
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2, sort_keys=True, allow_nan=False)
        fh.write("\n")

    print(f"Calibrated {len(calib.pools)} active pools from {calib.n_traces_used}/{calib.n_traces_total} runs "
          f"(excluded {len(calib.excluded_pools)} pools with n < {MIN_POOL_N}).")
    print(f"Wrote deterministic results to {args.out} (seeds={args.seeds}, tasks={args.tasks}).\n")
    print(format_markdown_table(doc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
