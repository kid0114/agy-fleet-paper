#!/usr/bin/env python3
"""Evaluate Empirical-Bayes Expected-Cost (EC) and Quota-Aware EC routers on CodeRouterBench.

Dataset: Lance1573/CodeRouterBench (public Hugging Face dataset).
Splits:
  - ood176  (176 agentic repo-level tasks, 8 models; B = 3.0 USD bad-outcome cost)
  - id_test (2919 single-turn coding tasks, 8 models; B = 1.0 USD bad-outcome cost)

All routing simulation, statistics and metrics use ONLY the Python standard
library. Matplotlib is imported lazily inside ``plot_figure`` solely to render
Figure 5. Zero API calls are made when the four dataset files exist locally.

Usage:
    python3 scripts/eval_coderouterbench.py [--data-dir data/external/coderouterbench]
                                           [--download] [--seeds 20] [--self-test]
"""

from __future__ import annotations

import argparse
import csv
import functools
import json
import math
import os
import random
import statistics
import sys
import tempfile
import urllib.request
from pathlib import Path

# Matplotlib cache directory (under AGY_SCRATCH or system tempdir) before any import.
_SCRATCH = os.environ.get("AGY_SCRATCH") or tempfile.gettempdir()
_MPL_DIR = Path(_SCRATCH) / "mplconfig_coderouterbench"
try:
    _MPL_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(_MPL_DIR))
except OSError:
    pass

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = Path("data/external/coderouterbench")
HF_BASE_URL = "https://huggingface.co/datasets/Lance1573/CodeRouterBench/resolve/main/"
DATA_FILES = (
    "models.json",
    "summary.json",
    "ood176_results_long.csv",
    "id_test_results_long.csv",
)

RESULTS_JSON_PATH = ROOT / "data" / "coderouterbench_results.json"
TABLES_MD_PATH = ROOT / "paper" / "tables_external.md"
FIG_PNG_PATH = ROOT / "figures" / "fig5_coderouterbench.png"
FIG_PDF_PATH = ROOT / "figures" / "fig5_coderouterbench.pdf"

# Expected-cost bad-outcome weights per split (USD).
BAD_OUTCOME_B = {"ood176": 3.0, "id_test": 1.0}
B_SENSITIVITY_VALUES = [0.5, 1.0, 3.0, 10.0]

# Empirical-Bayes hyperparameters.
ALPHA0 = 2.0
BETA0 = 2.0
PRIOR_CONC = ALPHA0 + BETA0  # 4.0 pseudo-observations centered at prior mean p0_m.
SHRINKAGE_KAPPA = 5.0
TRIAL_MAX_N = 5  # auto_trial-style cold start: models with global n < 5 get trial credit.
TRIAL_CREDIT_B_FRAC = 0.10  # trial credit (USD) subtracted from EC_hat = 0.10 * B.

# Multi-subscription quota regime hyperparameters.
QUOTA_TASK_FRACTION = 0.35  # each pool budget = 0.35 * N * mean per-task USD cost in pool.
EXPIRING_POOL_NAME = "Zhipu"  # secondary pool with expiring-surplus tranche in window 1.
URGENCY_PACE_GAIN = 10.0  # proportional gain on surplus burn pace deficit (surplus_frac - time_frac).
URGENCY_MAX_DISCOUNT_FRAC = 0.5  # max fractional discount on estimated EC (<= 50%).

# Okabe-Ito palette (colorblind-safe), used only by matplotlib plotting.
OI = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermillion": "#D55E00",
    "pink": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#000000",
    "grey": "#7F7F7F",
}

EXP1_POLICIES = [
    "oracle",
    "static_opus",
    "static_gpt54",
    "static_cheapest",
    "round_robin",
    "online_ec_global",
    "fleet_ec_hierarchical",
]
OUR_EXP1_POLICY = "fleet_ec_hierarchical"

EXP2_POLICIES = [
    "static_opus_quota",
    "static_gpt54_quota",
    "static_priority_fallback",
    "fleet_ec_oblivious",
    "round_robin_quota_skip",
    "fleet_quota_ec_no_urgency",
    "fleet_quota_ec",
]
EXP2_COMPARISON_BASELINES = [
    "fleet_ec_oblivious",
    "static_gpt54_quota",
    "round_robin_quota_skip",
    "static_priority_fallback",
    "fleet_quota_ec_no_urgency",
]
OUR_EXP2_POLICY = "fleet_quota_ec"

# Fixed quality-priority ladder across the 8 models / 6 provider pools.
STATIC_PRIORITY_LADDER = [
    "gpt-5.4",
    "claude-opus-4-6",
    "claude-sonnet-4-6",
    "glm-5",
    "MiniMax-M2.7",
    "Qwen3-Max",
    "qwen3.5-plus",
    "kimi-k2.5",
]

POLICY_LABELS = {
    "oracle": "Oracle (hindsight EC)",
    "static_opus": "Static Opus 4.6",
    "static_gpt54": "Static GPT-5.4",
    "static_cheapest": "Static Cheapest",
    "round_robin": "Round Robin",
    "online_ec_global": "Online EC (Global EB)",
    "fleet_ec_hierarchical": "Hierarchical EC (Ours)",
    "static_opus_quota": "Static Opus (quota-oblivious)",
    "static_gpt54_quota": "Static GPT-5.4 (quota-oblivious)",
    "static_priority_fallback": "Static Priority Fallback",
    "fleet_ec_oblivious": "Fleet EC (quota-oblivious)",
    "round_robin_quota_skip": "Round Robin (quota skip)",
    "fleet_quota_ec_no_urgency": "Fleet Quota-EC (no urgency)",
    "fleet_quota_ec": "Fleet Quota-EC (Ours)",
}

SHORT_MODEL_LABELS = {
    "claude-opus-4-6": "Claude Opus 4.6",
    "claude-sonnet-4-6": "Claude Sonnet 4.6",
    "gpt-5.4": "GPT-5.4",
    "glm-5": "GLM-5",
    "kimi-k2.5": "Kimi K2.5",
    "MiniMax-M2.7": "MiniMax M2.7",
    "Qwen3-Max": "Qwen3-Max",
    "qwen3.5-plus": "Qwen3.5-Plus",
}

# Tier-based prior pass rate from models.json metadata (before observing stream).
TIER_PRIOR_PASS = {"premium": 0.68, "high": 0.62, "mid": 0.55, "low": 0.48}


# ---------------------------------------------------------------------------
# Statistics helpers (pure stdlib)
# ---------------------------------------------------------------------------

def _betacf(a: float, b: float, x: float) -> float:
    max_iter, eps, fpmin = 300, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


@functools.lru_cache(maxsize=64)
def t_critical_95(df: int) -> float:
    """Two-sided 95% Student-t critical value via bisection on exact CDF."""
    if df <= 0:
        return 1.96
    lo, hi = 0.0, 100.0
    target = 0.975
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        cdf = 1.0 - 0.5 * betainc(0.5 * df, 0.5, df / (df + mid * mid))
        if cdf < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def mean_ci(values) -> dict:
    vals = list(values)
    n = len(vals)
    mean = statistics.fmean(vals) if vals else 0.0
    if n < 2:
        return {"mean": mean, "sd": 0.0, "ci95": 0.0, "n": n}
    sd = statistics.stdev(vals)
    half = t_critical_95(n - 1) * sd / math.sqrt(n)
    return {"mean": mean, "sd": sd, "ci95": half, "n": n}


def paired_ttest_vs_ours(ours_vals, other_vals) -> dict:
    """Paired two-sided t-test on (ours - other) per-seed differences."""
    a = list(ours_vals)
    b = list(other_vals)
    if len(a) != len(b) or not a:
        raise ValueError("paired samples must be non-empty and equal length")
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    mean_d = statistics.fmean(diffs)
    summary = mean_ci(diffs)
    if n < 2:
        return {"mean_diff": mean_d, "ci95_diff": 0.0, "t": None, "df": 0,
                "p": 1.0, "degenerate_zero_var": True}
    sd = statistics.stdev(diffs)
    df = n - 1
    if sd == 0.0:
        # Degenerate all-equal paired differences: t statistic undefined (not 0).
        return {
            "mean_diff": mean_d,
            "ci95_diff": 0.0,
            "t": None,
            "df": df,
            "p": 1.0 if mean_d == 0.0 else 0.0,
            "degenerate_zero_var": True,
        }
    t_stat = mean_d / (sd / math.sqrt(n))
    p_val = min(1.0, max(0.0, betainc(0.5 * df, 0.5, df / (df + t_stat * t_stat))))
    return {
        "mean_diff": mean_d,
        "ci95_diff": summary["ci95"],
        "t": t_stat,
        "df": df,
        "p": p_val,
        "degenerate_zero_var": False,
    }


# ---------------------------------------------------------------------------
# Data loading and EC math
# ---------------------------------------------------------------------------

def expected_cost(cost: float, score: float, b_weight: float) -> float:
    return cost + (1.0 - score) * b_weight


def oracle_choice_index(costs, scores, b_weight: float) -> int:
    """Per-task argmin_m EC(t, m) (ties broken by canonical model index)."""
    best_m = 0
    best_ec = expected_cost(costs[0], scores[0], b_weight)
    for m in range(1, len(costs)):
        ec = expected_cost(costs[m], scores[m], b_weight)
        if ec < best_ec - 1e-15:
            best_ec = ec
            best_m = m
    return best_m


def ensure_data(data_dir: Path, download: bool) -> None:
    missing = [name for name in DATA_FILES if not (data_dir / name).is_file()]
    if missing and not download:
        raise FileNotFoundError(
            f"Missing dataset files {missing} under {data_dir}. Re-run with --download."
        )
    if missing and download:
        data_dir.mkdir(parents=True, exist_ok=True)
        for name in missing:
            url = HF_BASE_URL + name
            dest = data_dir / name
            print(f"Downloading {url} -> {dest}")
            req = urllib.request.Request(url, headers={"User-Agent": "coderouterbench-eval/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                payload = resp.read()
            dest.write_bytes(payload)


def compute_prior_pass_rates(model_specs) -> dict:
    """Prior mean pass rate p0_m from models.json tier and relative blended token price."""
    prices = []
    for spec in model_specs:
        blended = 0.75 * float(spec["input_per_1m"]) + 0.25 * float(spec["output_per_1m"])
        prices.append(blended)
    mean_price = statistics.fmean(prices) if prices else 1.0
    priors = {}
    for spec, blended in zip(model_specs, prices):
        tier = spec.get("tier", "mid")
        base = TIER_PRIOR_PASS.get(tier, 0.55)
        rel_price = max(blended / max(mean_price, 1e-12), 1e-6)
        p0 = base - 0.02 * math.log(rel_price)
        priors[spec["model"]] = min(0.85, max(0.20, p0))
    return priors


def load_benchmark(data_dir: Path) -> dict:
    models_meta = json.loads((data_dir / "models.json").read_text(encoding="utf-8"))
    summary_meta = json.loads((data_dir / "summary.json").read_text(encoding="utf-8"))
    id_missing_tokens = int(summary_meta.get("id", {}).get("splits", {}).get("id_test", {}).get("missing_token_records", 42))
    model_specs = models_meta["models"]
    model_names = [m["model"] for m in model_specs]
    model_index = {m: i for i, m in enumerate(model_names)}
    prior_pass = compute_prior_pass_rates(model_specs)
    blended_prices = {
        m["model"]: 0.75 * float(m["input_per_1m"]) + 0.25 * float(m["output_per_1m"])
        for m in model_specs
    }
    mean_blended = statistics.fmean(blended_prices.values())
    rel_price = {m: blended_prices[m] / mean_blended for m in model_names}

    # Real provider subscription pools from models.json.
    pools = {}
    for spec in model_specs:
        pools.setdefault(spec["provider"], []).append(spec["model"])
    pool_of_model = {m: p for p, ms in pools.items() for m in ms}

    splits = {}
    for split, filename in (
        ("ood176", "ood176_results_long.csv"),
        ("id_test", "id_test_results_long.csv"),
    ):
        b_weight = BAD_OUTCOME_B[split]
        raw = {}
        dims = set()
        zero_cost_cells = 0
        with (data_dir / filename).open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                m = row["model"]
                if m not in model_index:
                    continue
                tid = row["task_id"]
                dim = row["dimension"]
                if split == "ood176":
                    score = float(row["resolved"])
                else:
                    score = float(row["score"])
                cost = max(0.0, float(row["cost_usd"]))
                if cost == 0.0:
                    zero_cost_cells += 1
                entry = raw.setdefault(tid, {"dimension": dim, "scores": {}, "costs": {}})
                entry["scores"][m] = score
                entry["costs"][m] = cost
                dims.add(dim)
        dims_sorted = sorted(dims)
        dim_index = {d: i for i, d in enumerate(dims_sorted)}
        task_ids = sorted(raw.keys())
        tasks = []
        skipped = 0
        for tid in task_ids:
            entry = raw[tid]
            if len(entry["scores"]) != len(model_names):
                skipped += 1
                continue
            scores = tuple(entry["scores"][m] for m in model_names)
            costs = tuple(entry["costs"][m] for m in model_names)
            tasks.append((dim_index[entry["dimension"]], scores, costs))
        mean_costs = [statistics.fmean(t[2][m] for t in tasks) for m in range(len(model_names))]
        mean_scores = [statistics.fmean(t[1][m] for t in tasks) for m in range(len(model_names))]
        cheapest_idx = min(range(len(model_names)), key=lambda m: (mean_costs[m], m))
        opus_idx = model_names.index("claude-opus-4-6")
        gpt_idx = model_names.index("gpt-5.4")
        splits[split] = {
            "b_weight": b_weight,
            "n_tasks": len(tasks),
            "n_skipped_incomplete": skipped,
            "zero_cost_model_cells": zero_cost_cells,
            "dims": dims_sorted,
            "tasks": tasks,
            "mean_costs": mean_costs,
            "mean_scores": mean_scores,
            "cheapest_idx": cheapest_idx,
            "cheapest_model": model_names[cheapest_idx],
            "opus_idx": opus_idx,
            "gpt_idx": gpt_idx,
            "static_mean_cost_model_cost": {m: mean_costs[m] for m in range(len(model_names))},
        }

    return {
        "model_names": model_names,
        "model_index": model_index,
        "model_specs": model_specs,
        "prior_pass": prior_pass,
        "rel_price": rel_price,
        "pools": pools,
        "pool_of_model": pool_of_model,
        "id_missing_token_records": id_missing_tokens,
        "splits": splits,
    }


# ---------------------------------------------------------------------------
# Hierarchical / Global Empirical-Bayes state and selection
# ---------------------------------------------------------------------------

class EBState:
    """Online Beta-Bernoulli pass posterior + running mean cost (global and per-dimension)."""

    def __init__(self, n_models: int, n_dims: int, prior_means, prior_conc=PRIOR_CONC, rel_price=None):
        self.m = n_models
        self.prior_conc = prior_conc
        self.alpha0 = [prior_conc * p for p in prior_means]
        self.rel_price = rel_price or [1.0] * n_models
        self.n_glob = [0] * n_models
        self.s_glob = [0.0] * n_models
        self.c_glob = [0.0] * n_models
        self.cell_n = [[0] * n_models for _ in range(n_dims)]
        self.cell_s = [[0.0] * n_models for _ in range(n_dims)]
        self.cell_c = [[0.0] * n_models for _ in range(n_dims)]

    def update(self, dim: int, m: int, score: float, cost: float) -> None:
        self.n_glob[m] += 1
        self.s_glob[m] += score
        self.c_glob[m] += cost
        self.cell_n[dim][m] += 1
        self.cell_s[dim][m] += score
        self.cell_c[dim][m] += cost

    def global_pass(self, m: int) -> float:
        return (self.s_glob[m] + self.alpha0[m]) / (self.n_glob[m] + self.prior_conc)

    def global_cost(self, m: int) -> float:
        if self.n_glob[m] > 0:
            return self.c_glob[m] / self.n_glob[m]
        observed = [self.c_glob[j] / self.n_glob[j] for j in range(self.m) if self.n_glob[j] > 0]
        base = statistics.fmean(observed) if observed else 0.01
        return base * self.rel_price[m]

    def estimates(self, dim: int, m: int, kappa: float, hierarchical: bool):
        """Return (shrunk_pass_rate, shrunk_mean_cost, cell_count)."""
        p_glob = self.global_pass(m)
        c_glob = self.global_cost(m)
        if not hierarchical:
            return p_glob, c_glob, self.n_glob[m]
        n_dm = self.cell_n[dim][m]
        p_hat = (self.cell_s[dim][m] + kappa * p_glob) / (n_dm + kappa)
        c_hat = (self.cell_c[dim][m] + kappa * c_glob) / (n_dm + kappa)
        return p_hat, c_hat, n_dm


def ec_select(
    state: EBState,
    dim: int,
    b_weight: float,
    kappa: float,
    hierarchical: bool,
    trial_credit: float,
    allowed_indices=None,
    exp_pool_indices=None,
    urgency_discount_frac: float = 0.0,
):
    """Argmin estimated quota-adjusted EC among candidate model indices."""
    candidates = range(state.m) if allowed_indices is None else allowed_indices
    best_m = None
    best_val = float("inf")
    exp_set = set(exp_pool_indices) if exp_pool_indices is not None else set()
    for m in candidates:
        p_hat, c_hat, _ = state.estimates(dim, m, kappa, hierarchical)
        est_ec = c_hat + (1.0 - p_hat) * b_weight
        val = est_ec
        if m in exp_set and urgency_discount_frac > 0.0:
            val = est_ec * (1.0 - urgency_discount_frac)
        if state.n_glob[m] < TRIAL_MAX_N:
            val -= trial_credit
        if val < best_val - 1e-15:
            best_val = val
            best_m = m
    return best_m


# ---------------------------------------------------------------------------
# Experiment 1: Unconstrained streaming regime
# ---------------------------------------------------------------------------

def compute_oracle_tables(split_data: dict, b_weight: float):
    tasks = split_data["tasks"]
    choices = []
    oracle_ecs = []
    for _, scores, costs in tasks:
        m_star = oracle_choice_index(costs, scores, b_weight)
        choices.append(m_star)
        oracle_ecs.append(expected_cost(costs[m_star], scores[m_star], b_weight))
    return choices, oracle_ecs


def run_stream_one(split_data: dict, model_names: list, prior_means: list, rel_prices: list,
                   policy: str, order, b_weight: float, oracle_choices, oracle_ecs) -> dict:
    n_models = len(model_names)
    n_dims = len(split_data["dims"])
    tasks = split_data["tasks"]
    state = None
    if policy in ("online_ec_global", "fleet_ec_hierarchical"):
        state = EBState(n_models, n_dims, prior_means, PRIOR_CONC, rel_prices)
    hierarchical = policy == "fleet_ec_hierarchical"
    trial_credit = TRIAL_CREDIT_B_FRAC * b_weight
    cheapest_idx = split_data["cheapest_idx"]
    opus_idx = split_data["opus_idx"]
    gpt_idx = split_data["gpt_idx"]

    sum_score = 0.0
    sum_cost = 0.0
    sum_ec = 0.0
    sum_regret = 0.0
    n = len(order)
    for pos, ti in enumerate(order):
        dim, scores, costs = tasks[ti]
        if policy == "oracle":
            m = oracle_choices[ti]
        elif policy == "static_opus":
            m = opus_idx
        elif policy == "static_gpt54":
            m = gpt_idx
        elif policy == "static_cheapest":
            m = cheapest_idx
        elif policy == "round_robin":
            m = pos % n_models
        elif policy in ("online_ec_global", "fleet_ec_hierarchical"):
            m = ec_select(state, dim, b_weight, SHRINKAGE_KAPPA, hierarchical, trial_credit)
            score, cost = scores[m], costs[m]
            state.update(dim, m, score, cost)
        else:
            raise ValueError(f"unknown Exp 1 policy: {policy}")

        score, cost = scores[m], costs[m]
        ec = expected_cost(cost, score, b_weight)
        sum_score += score
        sum_cost += cost
        sum_ec += ec
        sum_regret += ec - oracle_ecs[ti]

    pass_pct = 100.0 * sum_score / n
    mean_ec = sum_ec / n
    return {
        "pass_pct": pass_pct,
        "total_cost_usd": sum_cost,
        "mean_ec": mean_ec,
        "cum_regret_usd": sum_regret,
        "resolved_per_usd": (sum_score / sum_cost) if sum_cost > 1e-15 else 0.0,
    }


def summarize_exp1_runs(per_seed: list, opus_costs: list) -> dict:
    metrics = ["pass_pct", "total_cost_usd", "mean_ec", "cum_regret_usd", "resolved_per_usd"]
    out = {}
    for k in metrics:
        out[k] = mean_ci([r[k] for r in per_seed])
    cost_vs_opus = [
        100.0 * (r["total_cost_usd"] / oc - 1.0) if oc > 0 else 0.0
        for r, oc in zip(per_seed, opus_costs)
    ]
    out["cost_vs_opus_pct"] = mean_ci(cost_vs_opus)
    return out


def run_experiment_1(split_data: dict, bench: dict, n_seeds: int, b_weight: float = None) -> dict:
    b_weight = split_data["b_weight"] if b_weight is None else b_weight
    n = split_data["n_tasks"]
    model_names = bench["model_names"]
    prior_means = [bench["prior_pass"][m] for m in model_names]
    rel_prices = [bench["rel_price"][m] for m in model_names]
    oracle_choices, oracle_ecs = compute_oracle_tables(split_data, b_weight)

    runs = {p: [] for p in EXP1_POLICIES}
    for seed in range(n_seeds):
        order = list(range(n))
        random.Random(seed).shuffle(order)
        for p in EXP1_POLICIES:
            runs[p].append(run_stream_one(
                split_data, model_names, prior_means, rel_prices, p, order,
                b_weight, oracle_choices, oracle_ecs,
            ))

    opus_costs = [r["total_cost_usd"] for r in runs["static_opus"]]
    summary = {p: summarize_exp1_runs(runs[p], opus_costs) for p in EXP1_POLICIES}
    ours = runs[OUR_EXP1_POLICY]
    paired = {}
    for p in EXP1_POLICIES:
        other = runs[p]
        paired[p] = {
            "mean_ec_vs_ours": paired_ttest_vs_ours(
                [r["mean_ec"] for r in ours], [r["mean_ec"] for r in other]
            ),
            "cum_regret_vs_ours": paired_ttest_vs_ours(
                [r["cum_regret_usd"] for r in ours], [r["cum_regret_usd"] for r in other]
            ),
            "pass_pct_vs_ours": paired_ttest_vs_ours(
                [r["pass_pct"] for r in ours], [r["pass_pct"] for r in other]
            ),
        }
    # Hindsight Pareto frontier for static models in (cost, pass %) space (lower cost, higher pass).
    static_pts = sorted(
        [(split_data["mean_costs"][m], 100.0 * split_data["mean_scores"][m], m)
         for m in range(len(model_names))],
        key=lambda x: (x[0], -x[1]),
    )
    pareto = []
    best_pass = -1.0
    for cost, pass_pct, m_idx in static_pts:
        if pass_pct > best_pass + 1e-9:
            pareto.append({"model": model_names[m_idx], "cost_usd": cost, "pass_pct": pass_pct})
            best_pass = pass_pct

    return {
        "b_weight": b_weight,
        "n_tasks": n,
        "n_seeds": n_seeds,
        "cheapest_model": split_data["cheapest_model"],
        "policies": summary,
        "paired_vs_ours": paired,
        "static_models": [
            {
                "model": model_names[m],
                "mean_cost_usd": split_data["mean_costs"][m],
                "pass_pct": 100.0 * split_data["mean_scores"][m],
            }
            for m in range(len(model_names))
        ],
        "static_pareto_frontier": pareto,
        "oracle_per_task_mean_cost": statistics.fmean(
            split_data["tasks"][ti][2][oracle_choices[ti]] for ti in range(n)
        ),
        "oracle_per_task_mean_pass_pct": statistics.fmean(
            100.0 * split_data["tasks"][ti][1][oracle_choices[ti]] for ti in range(n)
        ),
    }


# ---------------------------------------------------------------------------
# Experiment 2: Multi-subscription provider quota regime
# ---------------------------------------------------------------------------

def compute_pool_budgets(split_data: dict, pools: dict, model_index: dict,
                         fraction: float = QUOTA_TASK_FRACTION) -> dict:
    """Hindsight-normalized stress-test subscription envelopes in USD.

    Budget_p = fraction * N * mean_{m in pool}(mean task cost_usd of model m).
    Identical across all policies. Calibrated offline from split-average model
    costs purely to size the stress-test envelopes so no single pool can serve
    100% of the burst stream. Online routing NEVER uses these means or the
    current task's realized costs[m] to make routing decisions.
    """
    n = split_data["n_tasks"]
    mean_costs = split_data["mean_costs"]
    budgets = {}
    for pool, members in pools.items():
        avg_member_cost = statistics.fmean(mean_costs[model_index[m]] for m in members)
        budgets[pool] = fraction * n * avg_member_cost
    return budgets


def pool_is_eligible(pool: str, exp_pool: str, i: int, reset_idx: int,
                     remaining: dict, remaining_surplus: float) -> bool:
    """Cooldown eligibility using ONLY pool budget/surplus balances (no task cost)."""
    if pool == exp_pool and i < reset_idx:
        return remaining_surplus > 1e-12 or remaining[pool] > 1e-12
    return remaining[pool] > 1e-12


def select_exp2_action(
    policy: str,
    dim: int,
    state: EBState,
    eligible_indices: list,
    n_models: int,
    b_weight: float,
    trial_credit: float,
    rr_cursor: int,
    opus_m: int,
    gpt_m: int,
    priority_indices: list,
    exp_indices: set,
    remaining_surplus: float,
    surplus_initial: float,
    i: int,
    reset_idx: int,
):
    """Pure online routing decision. Intentionally has NO access to task costs[m].

    Uses only historical posterior estimates (p_hat, cost_hat), pool cooldown
    eligibility, remaining surplus headroom, and fixed policy state (cursor).
    Returns (chosen_model_index or None, next_rr_cursor).
    """
    elig_set = set(eligible_indices)
    if policy == "static_opus_quota":
        return (opus_m if opus_m in elig_set else None), rr_cursor
    if policy == "static_gpt54_quota":
        return (gpt_m if gpt_m in elig_set else None), rr_cursor
    if policy == "static_priority_fallback":
        for m in priority_indices:
            if m in elig_set:
                return m, rr_cursor
        return None, rr_cursor
    if policy == "fleet_ec_oblivious":
        preferred = ec_select(state, dim, b_weight, SHRINKAGE_KAPPA, True, trial_credit)
        return (preferred if preferred in elig_set else None), rr_cursor
    if policy == "round_robin_quota_skip":
        for offset in range(n_models):
            cand = (rr_cursor + offset) % n_models
            if cand in elig_set:
                return cand, (cand + 1) % n_models
        return None, rr_cursor
    if policy in ("fleet_quota_ec", "fleet_quota_ec_no_urgency"):
        healthy = list(eligible_indices)
        if not healthy:
            return None, rr_cursor
        discount_frac = 0.0
        if policy == "fleet_quota_ec" and i < reset_idx and surplus_initial > 1e-12:
            time_frac = max((reset_idx - i) / float(reset_idx), 1e-9)
            surplus_frac = max(remaining_surplus, 0.0) / surplus_initial
            # Proportional controller: discount activates ONLY when surplus burn lags linear schedule.
            pace_deficit = min(1.0, max(0.0, URGENCY_PACE_GAIN * (surplus_frac - time_frac)))
            discount_frac = URGENCY_MAX_DISCOUNT_FRAC * pace_deficit
        chosen = ec_select(
            state, dim, b_weight, SHRINKAGE_KAPPA, True, trial_credit,
            allowed_indices=healthy, exp_pool_indices=exp_indices,
            urgency_discount_frac=discount_frac,
        )
        return chosen, rr_cursor
    raise ValueError(f"unknown Exp 2 policy: {policy}")


def run_quota_one(split_data: dict, bench: dict, policy: str, order, budgets: dict,
                  expiring_pool: str, model_index: dict) -> dict:
    b_weight = split_data["b_weight"]
    tasks = split_data["tasks"]
    n = len(order)
    n_models = len(bench["model_names"])
    n_dims = len(split_data["dims"])
    prior_means = [bench["prior_pass"][m] for m in bench["model_names"]]
    rel_prices = [bench["rel_price"][m] for m in bench["model_names"]]
    model_names = bench["model_names"]
    pool_of_model = bench["pool_of_model"]
    pool_names = sorted(bench["pools"])
    exp_indices = {m for m in range(n_models)
                   if pool_of_model[model_names[m]] == expiring_pool}
    priority_indices = [model_index[m] for m in STATIC_PRIORITY_LADDER if m in model_index]

    remaining = {p: budgets[p] for p in pool_names}
    # Expiring surplus tranche on the expiring pool (active only in window 1).
    surplus_initial = budgets[expiring_pool]
    remaining_surplus = surplus_initial
    reset_idx = n // 2
    expired_surplus_usd = 0.0
    surplus_spent_window1 = 0.0
    overrun_usd = 0.0

    state = None
    if policy in ("fleet_ec_oblivious", "fleet_quota_ec", "fleet_quota_ec_no_urgency"):
        state = EBState(n_models, n_dims, prior_means, PRIOR_CONC, rel_prices)

    trial_credit = TRIAL_CREDIT_B_FRAC * b_weight
    opus_m = model_index["claude-opus-4-6"]
    gpt_m = model_index["gpt-5.4"]

    sum_score = 0.0
    sum_cost = 0.0
    sum_ec = 0.0
    blocked = 0
    rr_cursor = 0
    chosen_trace = []

    for i, ti in enumerate(order):
        dim, scores, costs = tasks[ti]
        if i == reset_idx:
            expired_surplus_usd = remaining_surplus
            remaining_surplus = 0.0

        # Cooldown eligibility depends ONLY on pool balances, never costs[m].
        eligible = [
            m for m in range(n_models)
            if pool_is_eligible(pool_of_model[model_names[m]], expiring_pool, i, reset_idx,
                               remaining, remaining_surplus)
        ]

        chosen, rr_cursor = select_exp2_action(
            policy, dim, state, eligible, n_models, b_weight, trial_credit,
            rr_cursor, opus_m, gpt_m, priority_indices, exp_indices,
            remaining_surplus, surplus_initial, i, reset_idx,
        )

        if chosen is None:
            blocked += 1
            chosen_trace.append(None)
            # Quota-blocked: no model call executes -> score = 0, incremental cost = 0.
            sum_ec += b_weight
        else:
            # In-flight settlement AFTER routing: realized cost settles against surplus
            # (if active) then normal budget, clamping balances at 0 and locking pool.
            pool = pool_of_model[model_names[chosen]]
            score = scores[chosen]
            cost = costs[chosen]
            residual = cost
            if pool == expiring_pool and i < reset_idx:
                from_surplus = min(remaining_surplus, cost)
                remaining_surplus = max(0.0, remaining_surplus - cost)
                surplus_spent_window1 += from_surplus
                residual = cost - from_surplus
            avail_normal = remaining[pool]
            remaining[pool] = max(0.0, avail_normal - residual)
            overrun_usd += max(0.0, residual - avail_normal)

            sum_score += score
            sum_cost += cost
            sum_ec += expected_cost(cost, score, b_weight)
            if state is not None:
                state.update(dim, chosen, score, cost)
            chosen_trace.append(chosen)

    utilized_pct = 100.0 * surplus_spent_window1 / max(surplus_initial, 1e-15)
    return {
        "effective_resolve_pct": 100.0 * sum_score / n,
        "quota_blocked_pct": 100.0 * blocked / n,
        "total_effective_cost_usd": sum_cost,
        "expiring_surplus_utilized_pct": utilized_pct,
        "effective_mean_ec": sum_ec / n,
        "overrun_usd": overrun_usd,
        "expired_surplus_usd": expired_surplus_usd,
        "chosen_trace": chosen_trace,
    }


def run_experiment_2(split_data: dict, bench: dict, n_seeds: int) -> dict:
    pools = bench["pools"]
    pool_names = sorted(pools)
    exp_pool = EXPIRING_POOL_NAME if EXPIRING_POOL_NAME in pools else pool_names[0]
    budgets = compute_pool_budgets(split_data, pools, bench["model_index"])
    pool_avg_costs = {
        p: budgets[p] / (QUOTA_TASK_FRACTION * split_data["n_tasks"]) for p in pool_names
    }

    runs = {p: [] for p in EXP2_POLICIES}
    for seed in range(n_seeds):
        order = list(range(split_data["n_tasks"]))
        random.Random(seed).shuffle(order)
        for p in EXP2_POLICIES:
            runs[p].append(run_quota_one(
                split_data, bench, p, order, budgets, exp_pool, bench["model_index"]
            ))

    summary = {}
    for p in EXP2_POLICIES:
        entry = {}
        for k in (
            "effective_resolve_pct",
            "quota_blocked_pct",
            "total_effective_cost_usd",
            "expiring_surplus_utilized_pct",
            "effective_mean_ec",
            "overrun_usd",
        ):
            entry[k] = mean_ci([r[k] for r in runs[p]])
        summary[p] = entry

    ours_res = [r["effective_resolve_pct"] for r in runs[OUR_EXP2_POLICY]]
    ours_ec = [r["effective_mean_ec"] for r in runs[OUR_EXP2_POLICY]]
    deltas = {}
    for baseline in EXP2_COMPARISON_BASELINES:
        base_res = [r["effective_resolve_pct"] for r in runs[baseline]]
        base_ec = [r["effective_mean_ec"] for r in runs[baseline]]
        deltas[baseline] = {
            "delta_effective_resolve_pp": paired_ttest_vs_ours(ours_res, base_res),
            "delta_effective_mean_ec": paired_ttest_vs_ours(ours_ec, base_ec),
        }

    pool_doc = {
        p: {
            "models": pools[p],
            "avg_member_task_cost_usd": pool_avg_costs[p],
            "burst_budget_usd": budgets[p],
            "expiring_surplus_tranche_usd": budgets[p] if p == exp_pool else 0.0,
            "approx_tasks_at_pool_avg_cost": budgets[p] / max(pool_avg_costs[p], 1e-15),
        }
        for p in pool_names
    }
    return {
        "n_tasks": split_data["n_tasks"],
        "b_weight": split_data["b_weight"],
        "quota_fraction_per_pool": QUOTA_TASK_FRACTION,
        "budget_nature": (
            "Hindsight-normalized stress-test budgets: pool envelopes are calibrated offline "
            "from split-average model costs and are identical for all policies."
        ),
        "quota_budget_formula": (
            "Budget_p = 0.35 * N * mean_{m in pool}(mean cost_usd of model m). "
            "Cooldown eligibility: remaining_budget[p] > 0 (or active remaining_surplus > 0 pre-reset). "
            "Eligibility and routing NEVER inspect current-task realized costs[m]."
        ),
        "settlement_rule": (
            "In-flight call executes after routing and settles realized cost c against active "
            "remaining_surplus first (pre-reset on expiring pool), then remaining_budget[p]; balances "
            "clamped at 0.0 so crossing the cap triggers cooldown for subsequent tasks. "
            "overrun_usd = sum of max(0, residual_cost - available_budget_before_settlement) across in-flight settlements."
        ),
        "expiring_pool": exp_pool,
        "expiring_window": (
            "Expiring surplus tranche (= Budget_exp) active in first half [0, floor(N/2)); "
            "unused surplus expires to 0 at reset. Normal remaining_budget remains available afterwards "
            "if not depleted by in-flight overflow."
        ),
        "static_priority_ladder": STATIC_PRIORITY_LADDER,
        "urgency_formula": (
            "discount_frac = URGENCY_MAX_DISCOUNT_FRAC * clamp(URGENCY_PACE_GAIN * (surplus_frac - time_frac), 0, 1), "
            "EC_adjusted = est_EC * (1 - discount_frac); active ONLY when surplus burn lags linear window schedule"
        ),
        "urgency_pace_gain": URGENCY_PACE_GAIN,
        "urgency_max_discount_frac": URGENCY_MAX_DISCOUNT_FRAC,
        "delta_sign_convention": (
            "Paired differences are Fleet Quota-EC (Full) minus baseline per seed: positive delta Effective "
            "Resolve (pp) favors Ours; negative delta Effective Mean EC favors Ours (lower EC is better)."
        ),
        "pool_budgets": pool_doc,
        "policies": summary,
        "paired_deltas_vs_ours": deltas,
    }


# ---------------------------------------------------------------------------
# Output formatting: Markdown + LaTeX booktabs tables and JSON
# ---------------------------------------------------------------------------

def fmt_pm(stats: dict, digits: int = 2, scale: float = 1.0) -> str:
    m = stats["mean"] * scale
    h = stats["ci95"] * scale
    return f"{m:.{digits}f} ± {h:.{digits}f}"


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.4f}"


def fmt_p_tex(p: float) -> str:
    if p < 1e-4:
        mant, exp_part = f"{p:.1e}".split("e")
        return f"${mant}\\times 10^{{{int(exp_part)}}}$"
    return f"{p:.4f}"


def latex_escape(text: str) -> str:
    out = (text.replace("\\", "\\textbackslash{}").replace("&", "\\&")
           .replace("%", "\\%").replace("_", "\\_").replace("$", "\\$"))
    return (out.replace("±", "$\\pm$").replace("Δ", "$\\Delta$")
            .replace("−", "$-$").replace("—", "---"))


def fmt_pm_tex(stats: dict, digits: int = 2) -> str:
    return f"{stats['mean']:.{digits}f} $\\pm$ {stats['ci95']:.{digits}f}"


def find_latex_issues(md_text: str) -> list:
    """Return list of unescaped-underscore / raw Unicode Delta issues in latex blocks."""
    issues = []
    parts = md_text.split("```latex\n")
    for idx, chunk in enumerate(parts[1:], 1):
        body = chunk.split("\n```", 1)[0]
        stripped = body.replace("\\_", "")
        if "_" in stripped:
            issues.append(f"block {idx}: unescaped underscore")
        if "Δ" in body:
            issues.append(f"block {idx}: raw Unicode Delta")
        if "±" in body:
            issues.append(f"block {idx}: raw Unicode plus-minus")
    return issues


def md_table_only(headers: list, align: list, rows: list) -> str:
    sep_cells = ["---" if a == "l" else "---:" for a in align]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(sep_cells) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def latex_table_only(caption: str, label: str, headers: list, rows: list, note: str = "",
                     n_left: int = 1) -> str:
    col_spec = "l" * n_left + "r" * (len(headers) - n_left)
    tex = ["\\begin{table}[t]", "\\centering",
           f"\\caption{{{latex_escape(caption)}}}", f"\\label{{{label}}}",
           f"\\begin{{tabular}}{{{col_spec}}}", "\\toprule",
           " & ".join(latex_escape(h) for h in headers) + " \\\\",
           "\\midrule"]
    for row in rows:
        tex.append(" & ".join(str(c) for c in row) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    if note:
        tex += [f"% {latex_escape(note)}"]
    tex.append("\\end{table}")
    return "```latex\n" + "\n".join(tex) + "\n```"


def generate_tables_md(results: dict) -> str:
    n_seeds = results["n_seeds"]
    prov = results.get("provenance", {})
    n_zero = prov.get("id_test_zero_cost_model_cells", 42)
    n_miss = prov.get("id_test_missing_token_records", 42)
    out = [
        "# External Benchmark Tables: CodeRouterBench",
        "",
        "All entries are generated programmatically by `scripts/eval_coderouterbench.py` from "
        "the public Hugging Face dataset `Lance1573/CodeRouterBench` (`ood176` and `id_test`), "
        f"with **zero API calls** and {n_seeds} paired shuffled task-order seeds "
        f"(seeds 0–{max(0, n_seeds - 1)}, common random numbers).",
        "",
        "**Provenance and benchmark caveats.** Model names are Lance1573/CodeRouterBench "
        "benchmark-canonical model labels (including upstream `new64` canonical model mappings in "
        f"`ood176`; per-row `source_model` strings are not substituted), and costs are dataset-reported "
        f"`cost_usd` values (`token_log_pricing`). The upstream release reports {n_miss} missing-token "
        f"records in `id_test`, which appear in the long CSV as {n_zero} zero-cost (`cost_usd = 0`) model "
        "cells (all with score 0.0); we retain these dataset-reported costs as published. "
        "`static_cheapest` is **hindsight-selected on the split** (minimum split-mean cost model: "
        "`kimi-k2.5` on `ood176`, `Qwen3-Max` on `id_test`) and therefore uses test-set cost hindsight.",
        "",
        "**Expected cost (EC).** `EC(t, m) = cost_usd(t, m) + (1 - score(t, m)) * B`, where `B = $3.0` "
        "for `ood176` (agentic repo-level tasks; matches `bad_outcome_usd = 3.0`) and `B = $1.0` for "
        "`id_test` (single-turn coding; matches `bad_outcome_usd = 1.0`). `score` is binary `resolved` "
        "for `ood176` and the dataset `score` for `id_test`. Resolve/Pass % is the mean score over all "
        "stream tasks (×100). Cumulative Regret is `Σ_t [EC(t, m_t) - EC(t, m*_t)]` against the hindsight "
        "per-task EC oracle `m*_t = argmin_m EC(t, m)`.",
        "",
        f"**Uncertainty and tests.** Cells show mean ± 95% Student-t CI across the {n_seeds} seeds. "
        "These intervals quantify **stream-order permutation uncertainty conditional on the fixed "
        "benchmark tasks** (they do NOT capture task-sampling generalization to new benchmarks; "
        "consequently static non-adaptive policies have 0.00 CI width). Paired tests use identical "
        "task permutations per seed and paired two-sided Student t-tests on per-seed differences "
        "(degenerate zero-variance differences report `t = null` with explicit p and "
        "`degenerate_zero_var = true` in JSON). `p (EC vs ours)` is the paired p-value on Mean EC "
        "against `Hierarchical EC (Ours)`. `Cost vs Opus` is `100 × (Cost_policy / Cost_static_opus - 1)` "
        "(negative = cheaper than always Opus).",
        "",
        "**Online router hyperparameters.** Beta prior concentration `alpha0 + beta0 = 4` "
        "(`alpha0 = beta0 = 2` strength) centered at a prior mean pass rate derived from `models.json` "
        "tier and relative blended token price; running mean cost per model; hierarchical shrinkage "
        "`p_hat(d, m) = (S_{d,m} + kappa * p_glob_m) / (N_{d,m} + kappa)` with `kappa = 5.0` "
        "(analogous shrinkage for cost); cold-start trial credit `0.10 * B` USD subtracted from EC_hat "
        "for models with global `n < 5` (matching agy-fleet `auto_trial` `trial_credit` for `max_n = 5`). "
        "Zero neural training.",
        "",
    ]

    for split, tab_num, label in (("ood176", "E1", "tab:crb-exp1-ood"), ("id_test", "E2", "tab:crb-exp1-id")):
        exp = results["exp1_unconstrained"][split]
        b_w = exp["b_weight"]
        caption = (
            f"Table {tab_num}. Experiment 1 — Unconstrained Pay-Per-Token Streaming on {split} "
            f"(N = {exp['n_tasks']} tasks, B = ${b_w:.1f}, {n_seeds} seeds). "
            f"Cheapest static model: {exp['cheapest_model']}."
        )
        headers = [
            "Policy", "Pass % (mean ± 95% CI)", "Total Cost USD", "Cost vs Opus",
            "Mean EC (USD)", "Cum. Regret (USD)", "Resolved / USD", "p (EC vs ours)",
        ]
        align = ["l", "r", "r", "r", "r", "r", "r", "r"]
        md_rows, tex_rows = [], []
        for p in EXP1_POLICIES:
            s = exp["policies"][p]
            pv = exp["paired_vs_ours"][p]["mean_ec_vs_ours"]["p"]
            label_txt = POLICY_LABELS[p]
            if p == "static_cheapest":
                label_txt += f" ({exp['cheapest_model']})"
            md_cells = [
                f"**{label_txt}**" if p == OUR_EXP1_POLICY else label_txt,
                fmt_pm(s["pass_pct"], 2),
                f"{s['total_cost_usd']['mean']:.2f} ± {s['total_cost_usd']['ci95']:.2f}",
                f"{s['cost_vs_opus_pct']['mean']:+.1f}%",
                f"{s['mean_ec']['mean']:.4f} ± {s['mean_ec']['ci95']:.4f}",
                f"{s['cum_regret_usd']['mean']:.2f} ± {s['cum_regret_usd']['ci95']:.2f}",
                f"{s['resolved_per_usd']['mean']:.3f}",
                "—" if p == OUR_EXP1_POLICY else fmt_p(pv),
            ]
            tex_cells = [
                ("\\textbf{" + latex_escape(label_txt) + "}") if p == OUR_EXP1_POLICY
                else latex_escape(label_txt),
                fmt_pm(s["pass_pct"], 2).replace("±", "$\\pm$"),
                f"{s['total_cost_usd']['mean']:.2f} $\\pm$ {s['total_cost_usd']['ci95']:.2f}",
                f"{s['cost_vs_opus_pct']['mean']:+.1f}\\%",
                f"{s['mean_ec']['mean']:.4f} $\\pm$ {s['mean_ec']['ci95']:.4f}",
                f"{s['cum_regret_usd']['mean']:.2f} $\\pm$ {s['cum_regret_usd']['ci95']:.2f}",
                f"{s['resolved_per_usd']['mean']:.3f}",
                "--" if p == OUR_EXP1_POLICY else fmt_p(pv),
            ]
            if p != OUR_EXP1_POLICY:
                tex_cells[-1] = fmt_p_tex(pv)
            md_rows.append(md_cells)
            tex_rows.append(tex_cells)
        out += [
            f"## {caption}",
            "",
            md_table_only(headers, align, md_rows),
            "",
            latex_table_only(caption, label, headers, tex_rows,
                             note=f"N={exp['n_tasks']}, B=${b_w:.1f}; {n_seeds} paired seeds."),
            "",
        ]

    # Experiment 2 quota table covering both splits (7 policies).
    exp_pool_name = results["exp2_quota"]["ood176"]["expiring_pool"]
    out += [
        f"## Table E3a. Experiment 2 — Multi-Subscription Provider Quota Regime ({n_seeds} paired seeds)",
        "",
        "**Hindsight-normalized stress-test envelopes.** The 8 models map to their 6 real provider pools "
        "from `models.json` (Anthropic: Opus 4.6 + Sonnet 4.6; OpenAI: GPT-5.4; Moonshot: Kimi K2.5; "
        "Zhipu: GLM-5; MiniMax: M2.7; Alibaba: Qwen3-Max + Qwen3.5-Plus). Exp 2 pool envelopes are "
        "**hindsight-normalized stress-test budgets**: `Budget_p = 0.35 * N * mean_{m in pool}(mean cost_usd "
        "of m)`, computed once from split-average model costs and **identical for all policies**. "
        "They are used solely to size a stress test where no single pool can serve 100% of the burst — "
        "online policies never access these split means for routing.",
        "",
        "**Zero cost lookahead: cooldown eligibility + in-flight settlement.** A pool `p` is eligible "
        "(not in cooldown) iff `remaining_budget[p] > 0` (or, for the expiring pool pre-reset, "
        "`remaining_surplus > 0 or remaining_budget[p] > 0`). Eligibility checks and model selection use "
        "**only** online historical estimates (`p_hat`, `cost_hat`), pool cooldown status, and remaining "
        "surplus headroom — **never the current task's realized `costs[m]`**. After routing, the in-flight "
        "request executes and settles its realized cost `c` against `remaining_surplus` first (if active) "
        "and then `remaining_budget[p]`, clamping balances at 0.0; crossing the cap locks the pool into "
        "cooldown for subsequent tasks (matching real subscription 5h windows). `overrun_usd` records the "
        "sum of `max(0, residual_cost - available_budget_before_settlement)` over in-flight settlements. "
        "If no pool is eligible (or a quota-oblivious router's chosen pool is in cooldown), the task is "
        "quota-blocked (`score = 0`, `cost = 0`, Effective EC = `B`).",
        "",
        f"**Expiring surplus and policies.** `{exp_pool_name}` (GLM-5) additionally holds an expiring "
        f"surplus tranche (`Surplus_exp = Budget_{exp_pool_name}`) active only in the first half "
        f"`[0, floor(N/2))` and settled before normal pool budget; unused surplus expires to 0 at the "
        f"midpoint reset (its normal `remaining_budget` remains for the second half). Expiring Surplus "
        f"Utilized % = `100 × surplus_burned_before_reset / Surplus_exp`. `Static Priority Fallback` uses "
        "the static ladder `gpt-5.4 → claude-opus-4-6 → claude-sonnet-4-6 → glm-5 → MiniMax-M2.7 → Qwen3-Max "
        "→ qwen3.5-plus → kimi-k2.5` restricted to non-cooldown pools. `Fleet Quota-EC (no urgency)` is the "
        "exact paired ablation of `Fleet Quota-EC` with the expiring-surplus urgency discount set to 0. "
        "`Fleet Quota-EC` applies a self-stabilizing proportional urgency discount to estimated EC of "
        f"expiring-pool models in window 1: `discount_frac = {URGENCY_MAX_DISCOUNT_FRAC} * clamp({URGENCY_PACE_GAIN} "
        "* (surplus_frac - time_frac), 0, 1)` (active only when surplus burn lags linear schedule)."
        "",
    ]
    headers3 = [
        "Split", "Policy", "Eff. Resolve %", "Quota-Blocked %", "Total Eff. Cost USD",
        "Expiring Used %", "Eff. Mean EC", "Overrun USD",
    ]
    align3 = ["l", "l", "r", "r", "r", "r", "r", "r"]
    md_rows3, tex_rows3 = [], []
    for split in ("ood176", "id_test"):
        exp2 = results["exp2_quota"][split]
        for p in EXP2_POLICIES:
            s = exp2["policies"][p]
            lbl = POLICY_LABELS[p]
            is_ours = p == OUR_EXP2_POLICY
            md_rows3.append([
                split, f"**{lbl}**" if is_ours else lbl,
                fmt_pm(s["effective_resolve_pct"], 2),
                fmt_pm(s["quota_blocked_pct"], 2),
                f"{s['total_effective_cost_usd']['mean']:.2f} ± {s['total_effective_cost_usd']['ci95']:.2f}",
                fmt_pm(s["expiring_surplus_utilized_pct"], 1),
                f"{s['effective_mean_ec']['mean']:.4f} ± {s['effective_mean_ec']['ci95']:.4f}",
                f"{s['overrun_usd']['mean']:.4f}",
            ])
            lbl_tex = "\\textbf{" + latex_escape(lbl) + "}" if is_ours else latex_escape(lbl)
            tex_rows3.append([
                latex_escape(split), lbl_tex,
                fmt_pm_tex(s["effective_resolve_pct"], 2),
                fmt_pm_tex(s["quota_blocked_pct"], 2),
                f"{s['total_effective_cost_usd']['mean']:.2f} $\\pm$ {s['total_effective_cost_usd']['ci95']:.2f}",
                fmt_pm_tex(s["expiring_surplus_utilized_pct"], 1),
                f"{s['effective_mean_ec']['mean']:.4f} $\\pm$ {s['effective_mean_ec']['ci95']:.4f}",
                f"{s['overrun_usd']['mean']:.4f}",
            ])
    out += [
        md_table_only(headers3, align3, md_rows3),
        "",
        latex_table_only(
            f"Experiment 2 — Multi-Subscription Provider Quota Regime ({n_seeds} paired seeds). "
            "Hindsight-normalized 35% burst envelopes identical for all policies. "
            "Cooldown eligibility uses pool budget balances only (zero realized task-cost lookahead).",
            "tab:crb-exp2-quota", headers3, tex_rows3,
            n_left=2,
        ),
        "",
        f"## Table E3b. Paired Comparisons: Fleet Quota-EC (Full) vs Baselines ({n_seeds} paired seeds)",
        "",
        "Each cell reports the paired per-seed difference `Ours − Baseline` (mean ± 95% CI) and paired "
        "two-sided t-test p-value. Positive `Δ Effective Resolve` (percentage points) and negative "
        "`Δ Effective Mean EC` favor `Fleet Quota-EC (Full)`. All comparisons use identical task "
        "permutations per seed.",
        "",
    ]
    headers3b = [
        "Split", "Baseline", "Δ Eff. Resolve (pp): Ours - Baseline", "p (Resolve)",
        "Δ Eff. Mean EC: Ours - Baseline", "p (Mean EC)",
    ]
    align3b = ["l", "l", "r", "r", "r", "r"]
    md_rows3b, tex_rows3b = [], []
    for split in ("ood176", "id_test"):
        deltas = results["exp2_quota"][split]["paired_deltas_vs_ours"]
        for b in EXP2_COMPARISON_BASELINES:
            d_r = deltas[b]["delta_effective_resolve_pp"]
            d_e = deltas[b]["delta_effective_mean_ec"]
            md_rows3b.append([
                split, POLICY_LABELS[b],
                f"{d_r['mean_diff']:+.2f} ± {d_r['ci95_diff']:.2f}", fmt_p(d_r["p"]),
                f"{d_e['mean_diff']:+.4f} ± {d_e['ci95_diff']:.4f}", fmt_p(d_e["p"]),
            ])
            tex_rows3b.append([
                latex_escape(split), latex_escape(POLICY_LABELS[b]),
                f"{d_r['mean_diff']:+.2f} $\\pm$ {d_r['ci95_diff']:.2f}", fmt_p_tex(d_r["p"]),
                f"{d_e['mean_diff']:+.4f} $\\pm$ {d_e['ci95_diff']:.4f}", fmt_p_tex(d_e["p"]),
            ])
    out += [
        md_table_only(headers3b, align3b, md_rows3b),
        "",
        latex_table_only(
            f"Paired comparisons of Fleet Quota-EC (Full) against baselines ({n_seeds} paired seeds). "
            "Deltas are Ours minus Baseline: positive Δ Effective Resolve and negative Δ Effective Mean EC favor Ours.",
            "tab:crb-exp2-paired", headers3b, tex_rows3b,
            n_left=2,
        ),
        "",
    ]

    # B-sensitivity tables (Mean EC and Cumulative Regret).
    out += [
        f"## Table E4. Quality-Cost Weight Sensitivity (`B` ∈ {{0.5, 1.0, 3.0, 10.0}} USD, {n_seeds} paired seeds)",
        "",
        f"Both splits evaluated across four bad-outcome weights `B`. Unconstrained streaming regime; "
        f"online routers re-adapt their objective `cost + (1 - score) * B` to each `B` (hindsight oracle "
        f"also recomputed per `B`). Mean values across {n_seeds} seeds are shown (95% CIs in JSON).",
        "",
    ]
    headers4 = [
        "Split", "Policy", "Mean EC @ B=0.5", "Mean EC @ B=1.0", "Mean EC @ B=3.0", "Mean EC @ B=10.0",
        "Regret @ B=0.5", "Regret @ B=3.0", "Regret @ B=10.0",
    ]
    align4 = ["l", "l"] + ["r"] * 7
    md_rows4, tex_rows4 = [], []
    for split in ("ood176", "id_test"):
        for p in EXP1_POLICIES:
            sens = [results["b_sensitivity"][split][str(b)]["policies"][p] for b in B_SENSITIVITY_VALUES]
            lbl = POLICY_LABELS[p]
            md_rows4.append([split, f"**{lbl}**" if p == OUR_EXP1_POLICY else lbl] + [
                f"{sens[idx]['mean_ec']['mean']:.4f}" for idx in range(4)
            ] + [f"{sens[0]['cum_regret_usd']['mean']:.2f}",
                 f"{sens[2]['cum_regret_usd']['mean']:.2f}",
                 f"{sens[3]['cum_regret_usd']['mean']:.2f}"])
            lbl_tex = "\\textbf{" + latex_escape(lbl) + "}" if p == OUR_EXP1_POLICY else latex_escape(lbl)
            tex_rows4.append([latex_escape(split), lbl_tex] + [
                f"{sens[idx]['mean_ec']['mean']:.4f}" for idx in range(4)
            ] + [f"{sens[0]['cum_regret_usd']['mean']:.2f}",
                 f"{sens[2]['cum_regret_usd']['mean']:.2f}",
                 f"{sens[3]['cum_regret_usd']['mean']:.2f}"])
    out += [
        md_table_only(headers4, align4, md_rows4),
        "",
        latex_table_only(
            "Sensitivity of Mean Expected Cost and Cumulative Regret to the bad-outcome weight B on CodeRouterBench.",
            "tab:crb-b-sensitivity", headers4, tex_rows4,
            note="Columns 1-4: Mean EC at B=0.5, 1.0, 3.0, 10.0. Columns 5-7: Cumulative Regret (USD) at B=0.5, 3.0, 10.0.",
            n_left=2,
        ),
        "",
    ]
    text = "\n".join(out) + "\n"
    issues = find_latex_issues(text)
    if issues:
        raise RuntimeError(f"LaTeX hygiene check failed: {issues}")
    return text


# ---------------------------------------------------------------------------
# Publication Figure 5 (matplotlib only here)
# ---------------------------------------------------------------------------

def plot_figure(results: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 7.2,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.6, 4.5), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Panel A: ood176 Cost vs Resolve %.
    exp_ood = results["exp1_unconstrained"]["ood176"]
    color_cycle = [OI["blue"], OI["orange"], OI["green"], OI["vermillion"], OI["sky"], OI["pink"], OI["grey"], OI["black"]]
    for idx, st in enumerate(exp_ood["static_models"]):
        ax_a.scatter(st["mean_cost_usd"], st["pass_pct"], s=34, color=color_cycle[idx % len(color_cycle)],
                     zorder=3, edgecolor="white", linewidth=0.5)
        short = SHORT_MODEL_LABELS.get(st["model"], st["model"])
        offsets = {
            "claude-opus-4-6": (-6, -13),
            "claude-sonnet-4-6": (6, -11),
            "gpt-5.4": (7, 4),
            "glm-5": (6, 3),
            "kimi-k2.5": (5, -3),
            "MiniMax-M2.7": (9, 5),
            "Qwen3-Max": (6, -13),
            "qwen3.5-plus": (8, -4),
        }
        dx, dy = offsets.get(st["model"], (5, 4))
        ax_a.annotate(short, (st["mean_cost_usd"], st["pass_pct"]),
                      xytext=(dx, dy), textcoords="offset points", fontsize=6.8, color="#222222")

    frontier = exp_ood["static_pareto_frontier"]
    if len(frontier) >= 2:
        ax_a.plot([p["cost_usd"] for p in frontier], [p["pass_pct"] for p in frontier],
                  linestyle="--", color=OI["grey"], linewidth=1.0, zorder=2, label="Static Pareto frontier")

    h_s = exp_ood["policies"]["fleet_ec_hierarchical"]
    g_s = exp_ood["policies"]["online_ec_global"]
    ax_a.errorbar(h_s["total_cost_usd"]["mean"] / exp_ood["n_tasks"], h_s["pass_pct"]["mean"],
                  xerr=h_s["total_cost_usd"]["ci95"] / exp_ood["n_tasks"],
                  yerr=h_s["pass_pct"]["ci95"], fmt="*", markersize=12, color=OI["blue"],
                  markeredgecolor="white", markeredgewidth=0.7, zorder=5,
                  label="Hierarchical EC (Ours)")
    ax_a.scatter(g_s["total_cost_usd"]["mean"] / exp_ood["n_tasks"], g_s["pass_pct"]["mean"],
                 marker="s", s=34, color=OI["green"], edgecolor="white", linewidth=0.6, zorder=4,
                 label="Online EC (Global EB)")

    ax_a.scatter(exp_ood["oracle_per_task_mean_cost"], exp_ood["oracle_per_task_mean_pass_pct"],
                 marker="D", s=44, color=OI["vermillion"], edgecolor="black", linewidth=0.6, zorder=5,
                 label="Oracle (per-task min EC)")

    ax_a.set_xlabel("Mean API cost per task (USD)")
    ax_a.set_ylabel("Pass / Resolve rate (%)")
    ax_a.set_title("A. Unconstrained Streaming Frontier (ood176, B = $3)", loc="left", fontweight="bold")
    ax_a.grid(True, linestyle=":", alpha=0.4, linewidth=0.6)
    ax_a.set_xlim(left=0.0)
    ax_a.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.95)

    # Panel B: Multi-subscription quota regime grouped bars on ood176 & id_test.
    panel_b_policies = [
        "static_priority_fallback",
        "round_robin_quota_skip",
        "fleet_ec_oblivious",
        "fleet_quota_ec_no_urgency",
        "fleet_quota_ec",
    ]
    short_pol = {
        "static_priority_fallback": "Static\nPriority",
        "round_robin_quota_skip": "RR\nSkip",
        "fleet_ec_oblivious": "EC\nObliv.",
        "fleet_quota_ec_no_urgency": "No-Urg\n(ablat.)",
        "fleet_quota_ec": "Full\n(Ours)",
    }
    n_pol = len(panel_b_policies)
    cluster_width = n_pol * 2 + 1.6
    bar_w = 0.82
    for s_idx, split in enumerate(("ood176", "id_test")):
        exp_q = results["exp2_quota"][split]["policies"]
        base = s_idx * cluster_width
        for p_idx, p in enumerate(panel_b_policies):
            center = base + p_idx * 2.0 + 1.0
            res = exp_q[p]["effective_resolve_pct"]
            blk = exp_q[p]["quota_blocked_pct"]
            x1 = center - bar_w / 2 - 0.02
            x2 = center + bar_w / 2 + 0.02
            is_ours = p == OUR_EXP2_POLICY
            is_ablation = p == "fleet_quota_ec_no_urgency"
            res_color = OI["blue"] if is_ours else (OI["green"] if is_ablation else OI["sky"])
            blk_color = OI["vermillion"] if is_ours else ("#F4B183" if is_ablation else "#F2D7CC")
            ax_b.bar(x1, res["mean"], width=bar_w, color=res_color,
                     edgecolor=OI["blue"] if is_ours else "none", linewidth=0.8, zorder=3,
                     yerr=res["ci95"], error_kw={"linewidth": 0.7, "ecolor": "#333333", "capsize": 1.5})
            ax_b.bar(x2, blk["mean"], width=bar_w, color=blk_color,
                     edgecolor="none", linewidth=0.4, zorder=3)
        n_split = results["exp2_quota"][split]["n_tasks"]
        ax_b.text(base + n_pol, 105.0, f"{split} (N = {n_split})",
                  ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    ax_b.axvline(cluster_width - 0.8, color="#BBBBBB", linestyle="--", linewidth=0.8, zorder=1)

    tick_pos = []
    tick_labels = []
    for s_idx in range(2):
        base = s_idx * cluster_width
        for p_idx, p in enumerate(panel_b_policies):
            tick_pos.append(base + p_idx * 2.0 + 1.0)
            tick_labels.append(short_pol[p])
    ax_b.set_xticks(tick_pos)
    ax_b.set_xticklabels(tick_labels, fontsize=7.2)
    ax_b.set_ylabel("Percentage of stream tasks (%)")
    ax_b.set_ylim(0, 114)
    ax_b.set_title("B. Multi-Subscription Quota Stress Test (35% envelopes)", loc="left", fontweight="bold")
    ax_b.grid(True, axis="y", linestyle=":", alpha=0.4, linewidth=0.6, zorder=0)

    legend_items = [
        Patch(facecolor=OI["sky"], label="Resolve (baselines)"),
        Patch(facecolor=OI["green"], label="Resolve (No-Urg)"),
        Patch(facecolor=OI["blue"], label="Resolve (Full)"),
        Patch(facecolor="#F2D7CC", label="Blocked (baselines)"),
        Patch(facecolor="#F4B183", label="Blocked (No-Urg)"),
        Patch(facecolor=OI["vermillion"], label="Blocked (Full)"),
    ]
    ax_b.legend(handles=legend_items, loc="upper center", bbox_to_anchor=(0.5, 0.91),
                ncol=3, frameon=True, facecolor="white", edgecolor="#DDDDDD",
                framealpha=0.96, fontsize=6.4, handlelength=1.1, handletextpad=0.4,
                columnspacing=0.9, borderpad=0.45)

    fig.tight_layout(w_pad=2.2)
    FIG_PNG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PNG_PATH, dpi=300)
    fig.savefig(FIG_PDF_PATH)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Self-test on deterministic synthetic fixtures
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    checks = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        ok = bool(condition)
        checks.append((name, ok, detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail and not ok else ""))

    # 1. EC and cumulative regret math + oracle optimality.
    b = 3.0
    costs = [1.0, 0.1, 0.5]
    scores = [0.9, 0.2, 0.5]
    ecs = [expected_cost(c, s, b) for c, s in zip(costs, scores)]
    check("EC formula exact", abs(ecs[0] - (1.0 + 0.1 * 3)) < 1e-12 and abs(ecs[1] - (0.1 + 0.8 * 3)) < 1e-12)
    m_star = oracle_choice_index(costs, scores, b)
    check("Oracle picks min EC (not min cost)", m_star == 0, f"picked {m_star}")
    regret_static1 = sum(expected_cost(costs[1], scores[1], b) - ecs[m_star] for _ in range(10))
    check("Cumulative regret sums EC gap vs oracle", regret_static1 > 0 and abs(regret_static1 - 10 * (ecs[1] - ecs[m_star])) < 1e-12)
    # Oracle regret is identically zero on synthetic stream.
    syn_tasks = []
    rng = random.Random(123)
    for i in range(120):
        d = i % 2
        sc = tuple(rng.choice([0.0, 1.0]) if j != 2 else 0.5 for j in range(4))
        co = tuple(round(rng.uniform(0.01, 0.5), 4) for _ in range(4))
        syn_tasks.append((d, sc, co))
    syn_split = {
        "b_weight": 3.0, "n_tasks": len(syn_tasks), "dims": ["d0", "d1"], "tasks": syn_tasks,
        "cheapest_idx": 1, "opus_idx": 0, "gpt_idx": 2,
        "mean_costs": [0.2, 0.1, 0.3, 0.15], "mean_scores": [0.5, 0.5, 0.5, 0.5],
    }
    oc, oec = compute_oracle_tables(syn_split, 3.0)
    order = list(range(len(syn_tasks)))
    random.Random(0).shuffle(order)
    oracle_run = run_stream_one(syn_split, ["m0", "m1", "m2", "m3"], [0.5] * 4, [1.0] * 4,
                                "oracle", order, 3.0, oc, oec)
    rr_run = run_stream_one(syn_split, ["m0", "m1", "m2", "m3"], [0.5] * 4, [1.0] * 4,
                            "round_robin", order, 3.0, oc, oec)
    check("Oracle cumulative regret == 0 and optimal mean EC",
          abs(oracle_run["cum_regret_usd"]) < 1e-9 and oracle_run["mean_ec"] <= rr_run["mean_ec"] + 1e-12)

    # 2. Hierarchical shrinkage toward global posterior (kappa = 5.0).
    st = EBState(2, 2, [0.5, 0.5])
    for _ in range(20):
        st.update(0, 0, 1.0, 0.1)  # global model 0 strong in dim 0
    for _ in range(20):
        st.update(1, 0, 0.0, 0.1)  # but weak in dim 1
    p_glob0 = st.global_pass(0)
    p_unseen_cell, _, _ = st.estimates(0, 1, kappa=5.0, hierarchical=True)
    check("Zero cell observations shrink exactly to global posterior", abs(p_unseen_cell - p_glob0) < 1e-12)
    p_dim0, _, _ = st.estimates(0, 0, kappa=5.0, hierarchical=True)
    p_dim1, _, _ = st.estimates(1, 0, kappa=5.0, hierarchical=True)
    expected_dim0 = (20.0 + 5.0 * p_glob0) / (20.0 + 5.0)
    check("Cell posterior matches (S + kappa*p_glob)/(N + kappa)", abs(p_dim0 - expected_dim0) < 1e-12)
    check("Conditioning separates strong and weak dimensions", p_dim0 > p_dim1 + 0.2)
    p_kappa_big, _, _ = st.estimates(1, 0, kappa=1000.0, hierarchical=True)
    check("Larger kappa increases shrinkage toward global posterior", abs(p_kappa_big - p_glob0) < abs(p_dim1 - p_glob0))

    # 3. Paired t-test and CI sanity.
    t_same = paired_ttest_vs_ours([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    t_diff = paired_ttest_vs_ours([10.0 + i for i in range(20)], [1.0 * i for i in range(20)])
    t_zero_var = paired_ttest_vs_ours([2.0, 2.0, 2.0, 2.0], [1.0, 1.0, 1.0, 1.0])
    check("Paired t-test handles identical and strongly separated samples",
          t_same["p"] == 1.0 and 0.0 <= t_diff["p"] < 1e-10)
    check("Zero-variance nonzero-difference t-test reports t=None, p=0.0, degenerate flag",
          t_zero_var["t"] is None and t_zero_var["p"] == 0.0
          and t_zero_var["degenerate_zero_var"] is True and t_same["t"] is None
          and json.loads(json.dumps(t_zero_var, allow_nan=False))["t"] is None)
    # Known reference: t=2.093024054 for df=19 -> two-sided p = 0.05.
    p_ref = betainc(19 / 2.0, 0.5, 19 / (19 + 2.093024054 ** 2))
    check("Student-t p-value matches known critical value", abs(p_ref - 0.05) < 1e-7, f"p={p_ref}")
    check("t critical df=19 matches 2.093024", abs(t_critical_95(19) - 2.093024) < 1e-5)

    # 4. Quota exhaustion blocking vs quota-aware spillover + expiring surplus burning.
    model_names = ["claude-opus-4-6", "gpt-5.4", "glm-5", "kimi-k2.5"]
    model_index = {m: i for i, m in enumerate(model_names)}
    pools = {"Anthropic": ["claude-opus-4-6"], "OpenAI": ["gpt-5.4"], "Zhipu": ["glm-5"], "Moonshot": ["kimi-k2.5"]}
    # Tasks: glm-5 is best EC, gpt-5.4 second, opus worst -> oblivious loves glm-5 (Zhipu) and burns it out.
    q_tasks = []
    for i in range(200):
        scores = (0.4, 0.6, 0.75, 0.3)
        costs = (0.5, 0.2, 0.05, 0.02)
        q_tasks.append((0, scores, costs))
    q_split = {
        "b_weight": 3.0, "n_tasks": len(q_tasks), "dims": ["d0"], "tasks": q_tasks,
        "cheapest_idx": 3, "opus_idx": 0, "gpt_idx": 1,
    }
    q_bench = {
        "model_names": model_names, "model_index": model_index, "pools": pools,
        "pool_of_model": {m: p for p, ms in pools.items() for m in ms},
        "prior_pass": {m: 0.5 for m in model_names}, "rel_price": {m: 1.0 for m in model_names},
    }
    # Zhipu holds 20 tasks of budget as surplus (+ equal normal budget); other pools have ample room.
    budgets = {"Anthropic": 80 * 0.5, "OpenAI": 100 * 0.2, "Zhipu": 20 * 0.05, "Moonshot": 100 * 0.02}
    ord_q = list(range(200))
    random.Random(7).shuffle(ord_q)
    r_static_opus = run_quota_one(q_split, q_bench, "static_opus_quota", ord_q, budgets, "Zhipu", model_index)
    r_obliv = run_quota_one(q_split, q_bench, "fleet_ec_oblivious", ord_q, budgets, "Zhipu", model_index)
    r_quota = run_quota_one(q_split, q_bench, "fleet_quota_ec", ord_q, budgets, "Zhipu", model_index)
    r_no_urg = run_quota_one(q_split, q_bench, "fleet_quota_ec_no_urgency", ord_q, budgets, "Zhipu", model_index)
    check("Static quota-oblivious exhausts pool and gets blocked",
          r_static_opus["quota_blocked_pct"] > 50.0 and r_static_opus["effective_resolve_pct"] < 25.0)
    check("Fleet quota-oblivious hits cooldown blocks on exhausted favorite pool",
          r_obliv["quota_blocked_pct"] > 30.0)
    check("Fleet Quota-EC spills over to healthy pools with zero blocking",
          r_quota["quota_blocked_pct"] == 0.0 and r_quota["effective_resolve_pct"] > r_obliv["effective_resolve_pct"] + 20.0)
    r_rr = run_quota_one(q_split, q_bench, "round_robin_quota_skip", ord_q, budgets, "Zhipu", model_index)
    check("Expiring-surplus urgency burns expiring pool allowance before reset",
          r_quota["expiring_surplus_utilized_pct"] > r_no_urg["expiring_surplus_utilized_pct"] + 20.0,
          f"full={r_quota['expiring_surplus_utilized_pct']:.1f} no_urg={r_no_urg['expiring_surplus_utilized_pct']:.1f} rr={r_rr['expiring_surplus_utilized_pct']:.1f}")
    check("Expiring surplus unused portion expires and resets cleanly",
          abs(r_quota["expiring_surplus_utilized_pct"] + 100.0 * r_quota["expired_surplus_usd"] / budgets["Zhipu"] - 100.0) < 1e-6)

    # 4b. ZERO COST LOOKAHEAD test: mutating unselected candidates' realized costs at step k
    # must NOT change chosen model at step k (and prior prefix) for online policies.
    la_bench = q_bench
    # Use generous budgets so pools stay eligible throughout the test horizon.
    la_budgets = {"Anthropic": 500.0, "OpenAI": 500.0, "Zhipu": 500.0, "Moonshot": 500.0}
    rng_la = random.Random(99)
    la_tasks = []
    for i in range(60):
        sc = (rng_la.random(), rng_la.random(), rng_la.random(), rng_la.random())
        co = (0.5 + rng_la.random(), 0.1 + rng_la.random(), 0.05 + rng_la.random(), 0.01 + rng_la.random())
        la_tasks.append((0, sc, co))
    la_split = dict(q_split, tasks=la_tasks, n_tasks=len(la_tasks))
    la_order = list(range(len(la_tasks)))
    random.Random(11).shuffle(la_order)
    k_target = 13
    for pol_la in ("fleet_quota_ec", "round_robin_quota_skip", "static_priority_fallback"):
        base_run = run_quota_one(la_split, la_bench, pol_la, la_order, la_budgets, "Zhipu", model_index)
        chosen_at_k = base_run["chosen_trace"][k_target]
        ti_k = la_order[k_target]
        d_k, sc_k, co_k = la_tasks[ti_k]
        # Mutate ONLY unselected candidates' realized costs (extreme 1000x inflation and deflation variants).
        mut_co = tuple(co_k[j] if j == chosen_at_k else co_k[j] * (1e6 if j % 2 == 0 else 1e-6)
                       for j in range(len(co_k)))
        mut_tasks = list(la_tasks)
        mut_tasks[ti_k] = (d_k, sc_k, mut_co)
        mut_split = dict(la_split, tasks=mut_tasks)
        mut_run = run_quota_one(mut_split, la_bench, pol_la, la_order, la_budgets, "Zhipu", model_index)
        check(f"Zero cost lookahead ({pol_la}): unselected candidate cost mutation leaves choice unchanged",
              chosen_at_k is not None
              and base_run["chosen_trace"][:k_target + 1] == mut_run["chosen_trace"][:k_target + 1])
    # Also mutate ALL candidate costs at step k (chosen model included): pre-settlement choice unchanged.
    ti_k = la_order[k_target]
    d_k, sc_k, _ = la_tasks[ti_k]
    la_all_mut = list(la_tasks)
    la_all_mut[ti_k] = (d_k, sc_k, tuple(777.0 * (j + 1) for j in range(4)))
    for pol_la in ("fleet_quota_ec", "round_robin_quota_skip"):
        b_tr = run_quota_one(la_split, la_bench, pol_la, la_order, la_budgets, "Zhipu", model_index)["chosen_trace"]
        m_tr = run_quota_one(dict(la_split, tasks=la_all_mut), la_bench, pol_la, la_order, la_budgets, "Zhipu", model_index)["chosen_trace"]
        check(f"Decision step has zero dependence on any current-task cost ({pol_la})", b_tr[:k_target + 1] == m_tr[:k_target + 1])

    # 5. Full synthetic JSON strictness (allow_nan=False, no non-finite floats).
    def assert_finite(obj):
        if isinstance(obj, float):
            assert math.isfinite(obj), f"non-finite float {obj}"
        elif isinstance(obj, dict):
            for v in obj.values():
                assert_finite(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                assert_finite(v)

    try:
        payload = {"test": t_diff, "mean": mean_ci([1.0, 2.0, 3.0]), "zero_div_guard": r_quota}
        assert_finite(payload)
        blob = json.dumps(payload, allow_nan=False)
        check("Strict JSON serialization (allow_nan=False, finite values)", len(blob) > 10)
    except Exception as exc:  # pragma: no cover
        check("Strict JSON serialization (allow_nan=False, finite values)", False, str(exc))

    n_fail = sum(1 for _, ok, _ in checks if not ok)
    print(f"\nSelf-test: {len(checks) - n_fail}/{len(checks)} passed, {n_fail} failures.")
    return n_fail


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate EC routers on CodeRouterBench.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="Directory with CodeRouterBench JSON/CSV files.")
    parser.add_argument("--download", action="store_true",
                        help="Download missing dataset files from Hugging Face.")
    parser.add_argument("--seeds", type=int, default=20, help="Number of paired task-order seeds.")
    parser.add_argument("--self-test", action="store_true",
                        help="Run deterministic synthetic unit tests and exit.")
    args = parser.parse_args(argv)

    if args.self_test:
        return 1 if run_self_test() else 0

    ensure_data(args.data_dir, args.download)
    bench = load_benchmark(args.data_dir)
    n_seeds = args.seeds

    results = {
        "benchmark": "Lance1573/CodeRouterBench",
        "n_seeds": n_seeds,
        "seed_range": [0, n_seeds - 1],
        "common_random_numbers": "identical shuffled task order per seed shared by all policies and B values",
        "formulas": {
            "expected_cost": "EC(t, m) = cost_usd(t, m) + (1 - score(t, m)) * B",
            "bad_outcome_B": BAD_OUTCOME_B,
            "oracle": "m*_t = argmin_m EC(t, m); Cumulative Regret = sum_t (EC(t, m_t) - EC(t, m*_t))",
            "confidence_interval": "mean +/- t_{0.975, df=n_seeds-1} * sd / sqrt(n_seeds)",
            "paired_t_test": "two-sided Student t-test on per-seed paired differences via regularized incomplete beta",
            "cost_vs_opus_pct": "100 * (total_cost_policy / total_cost_static_opus - 1)",
            "prior": (
                f"Beta prior concentration alpha0+beta0={PRIOR_CONC} (alpha0={ALPHA0}, beta0={BETA0} strength) "
                "centered at tier/relative-price prior mean p0_m from models.json; running mean cost"
            ),
            "hierarchical": (
                f"p_hat(d,m) = (S_dm + kappa * p_glob_m)/(N_dm + kappa) with kappa={SHRINKAGE_KAPPA}; "
                "analogous for cost; trial credit "
                f"{TRIAL_CREDIT_B_FRAC}*B USD while global n_m < {TRIAL_MAX_N}"
            ),
        },
        "provenance": {
            "dataset_repo": "Lance1573/CodeRouterBench",
            "model_labels": (
                "Benchmark-canonical model labels from models.json and CSV model column, including "
                "upstream new64 canonical model mappings in ood176 (source_model column not substituted)"
            ),
            "cost_basis": "Dataset-reported cost_usd values (token_log_pricing) used as published",
            "id_test_zero_cost_model_cells": bench["splits"]["id_test"]["zero_cost_model_cells"],
            "ood176_zero_cost_model_cells": bench["splits"]["ood176"]["zero_cost_model_cells"],
            "id_test_missing_token_records": bench.get("id_missing_token_records", 42),
            "id_test_missing_token_records_note": (
                "Upstream summary.json reports missing_token_records for id_test; corresponding long-CSV "
                "rows carry cost_usd = 0 and score = 0.0 and are retained as published."
            ),
            "static_cheapest_is_hindsight_selected": True,
            "ci_interpretation": (
                "95% CIs quantify stream-order permutation uncertainty conditional on the fixed "
                "benchmark tasks, not sampling variability over unseen task populations."
            ),
        },
        "models": bench["model_specs"],
        "pools": bench["pools"],
        "exp1_unconstrained": {},
        "exp2_quota": {},
        "b_sensitivity": {},
    }

    for split in ("ood176", "id_test"):
        print(f"Running Experiment 1 (unconstrained streaming) on {split} ...", flush=True)
        results["exp1_unconstrained"][split] = run_experiment_1(
            bench["splits"][split], bench, n_seeds
        )
        print(f"Running Experiment 2 (multi-subscription quota) on {split} ...", flush=True)
        results["exp2_quota"][split] = run_experiment_2(
            bench["splits"][split], bench, n_seeds
        )
        results["b_sensitivity"][split] = {}
        for b_val in B_SENSITIVITY_VALUES:
            print(f"Running B-sensitivity (B={b_val}) on {split} ...", flush=True)
            results["b_sensitivity"][split][str(b_val)] = run_experiment_1(
                bench["splits"][split], bench, n_seeds, b_weight=b_val
            )

    # Strict JSON (refuses NaN/Infinity).
    RESULTS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON_PATH.write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    TABLES_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    TABLES_MD_PATH.write_text(generate_tables_md(results), encoding="utf-8")

    plot_figure(results)
    print(f"Wrote {RESULTS_JSON_PATH.relative_to(ROOT)}")
    print(f"Wrote {TABLES_MD_PATH.relative_to(ROOT)}")
    print(f"Wrote {FIG_PNG_PATH.relative_to(ROOT)} and {FIG_PDF_PATH.relative_to(ROOT)}")

    # Concise console summary.
    for split in ("ood176", "id_test"):
        e1 = results["exp1_unconstrained"][split]
        print(f"\n[{split}] Exp 1 — Hierarchical EC (Ours): "
              f"Pass {e1['policies'][OUR_EXP1_POLICY]['pass_pct']['mean']:.2f}%, "
              f"Cost ${e1['policies'][OUR_EXP1_POLICY]['total_cost_usd']['mean']:.2f}, "
              f"Mean EC {e1['policies'][OUR_EXP1_POLICY]['mean_ec']['mean']:.4f}, "
              f"Regret ${e1['policies'][OUR_EXP1_POLICY]['cum_regret_usd']['mean']:.2f}")
        e2 = results["exp2_quota"][split]
        print(f"[{split}] Exp 2 — Quota-EC (Ours): "
              f"Eff. Resolve {e2['policies'][OUR_EXP2_POLICY]['effective_resolve_pct']['mean']:.2f}%, "
              f"Blocked {e2['policies'][OUR_EXP2_POLICY]['quota_blocked_pct']['mean']:.2f}%, "
              f"Expiring Used {e2['policies'][OUR_EXP2_POLICY]['expiring_surplus_utilized_pct']['mean']:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
