#!/usr/bin/env python
"""Generate publication figures and tables from anonymized fleet data.

Every empirical value plotted or tabulated here is read at run time from
the JSON / JSONL sources under ``data/``.  This module contains no copied
measurements: formatting, aggregation and paired comparisons are all
computed from the loaded records so the outputs stay reproducible when
the underlying exports change.

Outputs
-------
figures/fig1_timeout_cutover.{pdf,png}
figures/fig2_overclaim_and_censoring.{pdf,png}
figures/fig3_cache_and_latency.{pdf,png}
figures/fig4_fleetsim_ablations.{pdf,png}
figures/fig5_coderouterbench.{pdf,png}  (from existing evaluation results)
paper/tables.md  (Markdown + LaTeX booktabs)

Usage
-----
python scripts/generate_figures.py              # build everything
python scripts/generate_figures.py --self-test  # build (if needed) + verify
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

# Matplotlib needs a writable config/cache directory in headless sandboxes.
_SCRATCH = os.environ.get("AGY_SCRATCH") or tempfile.gettempdir()
_MPL_DIR = Path(_SCRATCH) / "mplconfig_generate_figures"
try:
    _MPL_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(_MPL_DIR))
except OSError:
    pass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
PAPER_DIR = ROOT / "paper"
SUMMARY_PATH = DATA_DIR / "anonymized_summary.json"
RUNS_PATH = DATA_DIR / "anonymized_runs.jsonl"
SIM_PATH = DATA_DIR / "sim_results.json"
TABLES_PATH = PAPER_DIR / "tables.md"

DPI = 300
MIN_FIG_BYTES = 20 * 1024
TEXT_HALO = [patheffects.withStroke(linewidth=2.5, foreground="white")]

# Okabe-Ito colorblind-safe palette.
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

FAILURE_MODES = [
    ("timeout_generating", "Generating", OI["blue"]),
    ("timeout_working", "Working", OI["green"]),
    ("timeout_in_tool", "In tool", OI["orange"]),
    ("timeout_stalled", "Stalled", OI["vermillion"]),
    ("timeout_unclassified", "Unclassified", OI["grey"]),
]

POLICY_LABELS = {
    "api_price_greedy": "API-price greedy",
    "round_robin_fixed": "Round-robin (fixed)",
    "static_best_pool": "Static best pool",
    "quota_fixed_tmo": "Quota-aware (fixed tmo)",
    "fleet_no_cache_affinity": "Fleet, no cache affinity",
    "agy_fleet_full": "AGY Fleet (full)",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.labelcolor": "#111111",
            "text.color": "#111111",
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "axes.grid": True,
            "grid.color": "#999999",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.25,
            "axes.axisbelow": True,
        }
    )


def style_ax(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", linestyle="--", alpha=0.25)
    ax.grid(False, axis="x")


# --------------------------------------------------------------------------
# Loading and derivation (no empirical constants below this line either:
# thresholds that matter are read from the simulation config itself).
# --------------------------------------------------------------------------

def load_json(path: Path):
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def load_runs(path: Path) -> list[dict]:
    runs = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                runs.append(json.loads(line))
    return runs


def load_all():
    summary = load_json(SUMMARY_PATH)
    sim = load_json(SIM_PATH)
    runs = load_runs(RUNS_PATH)
    return summary, sim, runs


def derive_from_runs(runs: list[dict]) -> dict:
    """Aggregate run-level facts used for cross-checks and annotations."""
    by_date_saved: dict[str, int] = {}
    by_date_dynamic: dict[str, int] = {}
    ttft_by_pool: dict[str, list[float]] = {}
    for run in runs:
        timing = run.get("timing") or {}
        date = run.get("date")
        mode = timing.get("timeout_mode")
        elapsed = timing.get("execution_elapsed_s")
        base = timing.get("base_timeout_s")
        extended = timing.get("extended_s") or 0
        crossed = (
            elapsed is not None and base is not None and elapsed > base
        ) or extended > 0
        if mode == "dynamic" and date is not None:
            by_date_dynamic[date] = by_date_dynamic.get(date, 0) + 1
            if run.get("exit_class") == "ok" and crossed:
                by_date_saved[date] = by_date_saved.get(date, 0) + 1
        ttft = timing.get("ttft_ms")
        if ttft is not None:
            ttft_by_pool.setdefault(run.get("pool"), []).append(float(ttft))
    med_ttft_by_pool = {
        pool: float(np.median(vals))
        for pool, vals in ttft_by_pool.items()
        if vals
    }
    return {
        "n_runs": len(runs),
        "saved_by_date": by_date_saved,
        "dynamic_by_date": by_date_dynamic,
        "saved_total": int(sum(by_date_saved.values())),
        "dynamic_total": int(sum(by_date_dynamic.values())),
        "med_ttft_by_pool": med_ttft_by_pool,
    }


def cross_check(summary: dict, derived: dict) -> list[str]:
    notes = []
    total = summary["dataset"]["total_delegated_runs"]
    if derived["n_runs"] != total:
        notes.append(
            f"runs file has {derived['n_runs']} rows but summary reports {total}"
        )
    daily_saved = sum(d["saved_by_extension_n"] for d in summary["daily_timeouts"])
    if derived["saved_total"] != daily_saved:
        notes.append(
            f"run-derived rescued total {derived['saved_total']} != "
            f"summary daily total {daily_saved}"
        )
    cut = summary["timeout_cutover"]
    cut_saved = cut["pre"]["saved_by_extension_n"] + cut["post"]["saved_by_extension_n"]
    if cut_saved != daily_saved:
        notes.append("cutover rescued counts disagree with daily rescued counts")
    return notes


# --------------------------------------------------------------------------
# Formatting helpers (all values supplied by callers from loaded data).
# --------------------------------------------------------------------------

def fmt_pct(rate: float, digits: int = 1) -> str:
    return f"{rate * 100:.{digits}f}%"


def fmt_p(p_value: float) -> str:
    if p_value <= 0:
        return "0"
    if p_value < 0.001:
        mantissa, exponent = f"{p_value:.1e}".split("e")
        return f"{mantissa}e{int(exponent)}"
    return f"{p_value:.3f}"


def fmt_int(n) -> str:
    return f"{int(round(float(n))):,}"


def fmt_usd(v: float, digits: int = 2) -> str:
    return f"${v:,.{digits}f}"


def fmt_ttft(ms: float) -> str:
    if ms < 1000:
        return f"{ms:.1f} ms"
    return f"{ms / 1000:.1f} s"


def save_fig(fig, stem: str) -> list[Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    for ext in ("pdf", "png"):
        path = FIG_DIR / f"{stem}.{ext}"
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
        out.append(path)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------
# Figure 1 -- timeout cutover.
# --------------------------------------------------------------------------

def fig1_timeout_cutover(summary: dict, derived: dict) -> list[Path]:
    daily = summary["daily_timeouts"]
    cut = summary["timeout_cutover"]
    cutover = cut["cutover_date"]
    dates = [d["date"] for d in daily]
    short = [d[5:] for d in dates]
    x = np.arange(len(daily))
    rates = [d["timeout_rate"] * 100 for d in daily]

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(11, 4.2), constrained_layout=True,
        gridspec_kw={"width_ratios": [1.35, 1.0]},
    )

    # Panel A: stacked failure-mode counts + timeout-rate line.
    bottom = np.zeros(len(daily))
    for key, label, color in FAILURE_MODES:
        vals = np.array([d[key] for d in daily], dtype=float)
        if np.any(vals > 0):
            ax_a.bar(x, vals, bottom=bottom, color=color, label=label,
                     edgecolor="white", linewidth=0.4, width=0.72)
        bottom += vals
    ax_a.set_ylabel("Timeout runs per day (count)")
    ax_a.set_ylim(0, max(bottom.max() * 1.25, 1))
    ax_rate = ax_a.twinx()
    ax_rate.plot(x, rates, color=OI["black"], marker="o", markersize=3.5,
                 linewidth=1.4, label="Timeout rate")
    ax_rate.set_ylabel("Timeout rate (%)")
    ax_rate.set_ylim(0, max(rates) * 1.3 if rates else 1)
    ax_rate.spines["top"].set_visible(False)
    ax_rate.grid(False)
    cut_idx = dates.index(cutover) if cutover in dates else -1
    # Lift each label above both the curve and its stacked bar. A leader
    # preserves the association when the count and rate axes differ greatly.
    bar_rates = bottom / ax_a.get_ylim()[1] * ax_rate.get_ylim()[1]
    for xi, rate, bar_rate in zip(x, rates, bar_rates):
        neighbors = rates[max(0, xi - 1):min(len(rates), xi + 2)]
        # Account for the curve underneath the full label width, including
        # steep incoming segments, rather than clearing just the vertex.
        rise = max(neighbors) - rate
        label_y = max(rate + rise * 0.5, bar_rate) + 2.5
        dx, ha = 0, "center"
        if xi == cut_idx:
            dx, ha = 0.20, "left"
            label_y = max(label_y, rate + rise + 3)
        elif xi == cut_idx + 1:
            dx = 0.12
        ax_rate.annotate(
            f"{rate:.1f}%", (xi, rate), xytext=(xi + dx, label_y),
            ha=ha, va="bottom", fontsize=7, color="#111111",
            path_effects=TEXT_HALO,
            arrowprops=dict(arrowstyle="-", color="#555555", lw=0.6,
                            shrinkA=3, shrinkB=4),
        )
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(short, rotation=45, ha="right", fontsize=8)
    ax_a.set_xlabel("Date (2026-12)")
    ax_a.set_title("A. Daily timeouts by failure mode and rate", loc="left",
                   fontsize=10, fontweight="bold")
    style_ax(ax_a)

    if cutover in dates:
        cx = dates.index(cutover)
        ax_a.axvline(cx, color=OI["vermillion"], linestyle="--", linewidth=1.4)
        ax_rate.axvline(cx, color=OI["vermillion"], linestyle="--", linewidth=1.4)
        pre_r = cut["pre"]["rate"]
        post_r = cut["post"]["rate"]
        factor = cut["reduction_factor"]
        p_txt = fmt_p(cut["test"]["p_value"])
        label = (
            f"Dynamic-timeout cutover {cutover}\n"
            f"{fmt_pct(pre_r)} \u2192 {fmt_pct(post_r)} "
            f"({factor:.1f}\u00d7, p = {p_txt})"
        )
        ax_a.annotate(label, xy=(cx, ax_a.get_ylim()[1]),
                      xytext=(-8, -6), textcoords="offset points",
                      fontsize=7.5, color=OI["vermillion"], va="top", ha="right",
                      bbox=dict(boxstyle="round,pad=0.3", fc="white",
                                ec=OI["vermillion"], alpha=0.9))
    handles, labels = ax_a.get_legend_handles_labels()
    ax_a.legend(handles, labels, fontsize=8, loc="upper center",
                bbox_to_anchor=(0.5, -0.30), ncol=3,
                framealpha=0.95, title="Failure mode", title_fontsize=8)

    # Panel B: rescued runs and dynamic-mode coverage.
    saved = [d["saved_by_extension_n"] for d in daily]
    dynamic = [d["dynamic_mode_runs"] for d in daily]
    totals = [d["total"] for d in daily]
    total_saved = derived["saved_total"]
    bars = ax_b.bar(x, saved, color=OI["vermillion"], edgecolor="white",
                    linewidth=0.4, width=0.72, label="Rescued by extension")
    ax_b.plot(x, dynamic, color=OI["blue"], marker="o", markersize=3.5,
              linewidth=1.4, label="Dynamic-mode runs")
    for xi, s_val, d_val in zip(x, saved, dynamic):
        if s_val > 0:
            ax_b.annotate(f"{s_val}", (xi, s_val), textcoords="offset points",
                          xytext=(-7, 5) if xi == cut_idx else (0, 3),
                          ha="right" if xi == cut_idx else "center", fontsize=7,
                          path_effects=TEXT_HALO,
                          color=OI["vermillion"], fontweight="bold")
        if d_val > 0:
            valley = (0 < xi < len(dynamic) - 1
                      and d_val < min(dynamic[xi - 1], dynamic[xi + 1]))
            ax_b.annotate(f"{d_val}", (xi, d_val), textcoords="offset points",
                          xytext=(6, -12) if valley else (0, 5),
                          ha="left" if valley else "center", fontsize=7,
                          path_effects=TEXT_HALO, color=OI["blue"])
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(short, rotation=45, ha="right", fontsize=8)
    ax_b.set_xlabel("Date (2026-12)")
    ax_b.set_ylabel("Runs per day (count)")
    ax_b.set_ylim(0, max(max(dynamic) * 1.25, max(saved) * 1.6, 1))
    ax_b.set_title("B. Runs rescued by activity-aware extension", loc="left",
                   fontsize=10, fontweight="bold")
    style_ax(ax_b)
    if cutover in dates:
        ax_b.axvline(dates.index(cutover), color=OI["vermillion"],
                     linestyle="--", linewidth=1.2)
    ax_b.annotate(
        f"Total rescued: {fmt_int(total_saved)} runs crossed the base\n"
        "timeout and still finished ok under dynamic extension",
        xy=(0.02, 0.97), xycoords="axes fraction", va="top", ha="left",
        fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFF4E5",
                  ec=OI["vermillion"], alpha=0.95),
    )
    ax_b.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(0.01, 0.84),
                framealpha=0.95)
    _ = totals  # daily totals retained for audit symmetry with Panel A
    return save_fig(fig, "fig1_timeout_cutover")


# --------------------------------------------------------------------------
# Figure 2 -- overclaim and censoring (Manski bounds).
# --------------------------------------------------------------------------

def fig2_overclaim_and_censoring(summary: dict) -> list[Path]:
    oc = summary["overclaim"]
    basis = oc["basis_counts"]
    agreed = basis["reviewed_agreed"]
    downgraded = basis["reviewer_downgraded"]
    stricter = oc["orchestrator_stricter_n"]
    both = oc["reviewed_both_n"]
    claimed_clean = oc["reviewed_claimed_clean_n"]
    over_n = oc["orchestrator_overclaim_n"]
    over_rate = oc["orchestrator_overclaim_rate"]

    cov = oc["composition_coverage"]
    bounds = cov["fpcr_bounds"]
    unclosed = cov["unclosed_rate"]
    missing = cov["missing_r1_verdict_n"]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10.5, 4.2),
                                     constrained_layout=True)

    # Panel A: dual-verdict breakdown among runs judged by both tracks.
    cats = ["Agreed", "Reviewer\ndowngraded\n(overclaim)", "Orchestrator\nstricter"]
    vals = [agreed, downgraded, stricter]
    colors = [OI["green"], OI["vermillion"], OI["blue"]]
    bars = ax_a.bar(cats, vals, color=colors, edgecolor="white", width=0.62)
    for bar, v in zip(bars, vals):
        share = (v / both * 100) if both else 0
        ax_a.annotate(f"{v}\n({share:.1f}%)",
                      (bar.get_x() + bar.get_width() / 2, v),
                      textcoords="offset points", xytext=(0, 3),
                      ha="center", fontsize=8, fontweight="bold")
    ax_a.set_ylabel("Runs with both verdicts (count)")
    ax_a.set_ylim(0, max(vals) * 1.35)
    ax_a.set_title(f"A. Cross-family dual review (n = {both})", loc="left",
                   fontsize=10, fontweight="bold")
    style_ax(ax_a)
    ax_a.annotate(
        f"Orchestrator overclaim: {fmt_pct(over_rate)} "
        f"({over_n}/{claimed_clean} claimed-clean\nruns downgraded by reviewer)",
        xy=(0.5, 0.96), xycoords="axes fraction", ha="center", va="top",
        fontsize=8, color=OI["vermillion"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", fc="#FDECEA",
                  ec=OI["vermillion"], alpha=0.95),
    )

    # Panel B: Manski identification interval for FPCR.
    lower = bounds["lower"] * 100
    observed = bounds["observed"] * 100
    upper = bounds["upper"] * 100
    delivered = bounds["delivered_n"]
    eligible = bounds["eligible_n"]
    missing_b = bounds["missing_n"]
    y = 0
    ax_b.barh([y], [upper - lower], left=[lower], height=0.20,
              color=OI["sky"], alpha=0.55, edgecolor=OI["blue"])
    for val, lab, col in (
        (lower, "Lower\n(worst-case)", OI["blue"]),
        (observed, "Observed", OI["black"]),
        (upper, "Upper\n(best-case)", OI["vermillion"]),
    ):
        ax_b.plot([val], [y], marker="o", markersize=7, color=col,
                  markeredgecolor="white", markeredgewidth=0.8, zorder=5)
        # Data-coordinate placement keeps the complete bound labels above the
        # interval regardless of the panel's final physical height.
        ax_b.annotate(
            f"{lab}\n{val:.1f}%", (val, y),
            xytext=(val, 0.20 if lab != "Observed" else -0.20),
            ha="center", va="bottom" if lab != "Observed" else "top",
            fontsize=8, color=col, fontweight="bold",
            path_effects=TEXT_HALO,
        )
    ax_b.set_yticks([])
    ax_b.set_xlabel("First-pass completion rate, FPCR (%)")
    ax_b.set_title("B. Manski FPCR identification bounds", loc="left",
                   fontsize=10, fontweight="bold")
    style_ax(ax_b)
    ax_b.grid(True, axis="x", linestyle="--", alpha=0.25)
    ax_b.grid(False, axis="y")
    ax_b.set_ylim(-0.6, 0.8)
    pad = (upper - lower) * 0.35 + 2
    ax_b.set_xlim(max(0, lower - pad), upper + pad)
    ax_b.annotate(
        f"Delivered {delivered}, eligible {eligible}, "
        f"missing R1 verdicts {missing_b}\n"
        f"(coverage ledger: missing_r1_verdict_n = {missing}, "
        f"unclosed_rate = {fmt_pct(unclosed, 2)})",
        xy=(0.5, 0.06), xycoords="axes fraction", ha="center", va="bottom",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#666666",
                  alpha=0.95),
    )
    return save_fig(fig, "fig2_overclaim_and_censoring")


# --------------------------------------------------------------------------
# Figure 3 -- cache and latency.
# --------------------------------------------------------------------------

def fig3_cache_and_latency(summary: dict, sim: dict) -> list[Path]:
    pools = sorted(summary["by_pool"], key=lambda p: p["med_cache_hit_pct"])
    overall_med = summary["dataset"]["median_warm_cache_hit_pct"]
    min_pool_n = sim["config"]["constants"]["min_pool_n"]
    ttft_active = [p["med_ttft_ms"] for p in summary["by_pool"]
                   if p["n"] >= min_pool_n]
    ttft_lo, ttft_hi = min(ttft_active), max(ttft_active)

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11, 4.2),
                                     constrained_layout=True,
                                     gridspec_kw={"width_ratios": [1.05, 1.0]})

    # Panel A: warm-cache median dot + IQR whisker, sorted by median.
    y = np.arange(len(pools))
    meds = [p["med_cache_hit_pct"] for p in pools]
    p25s = [p["p25_cache_hit_pct"] for p in pools]
    p75s = [p["p75_cache_hit_pct"] for p in pools]
    names = [p["pool"] for p in pools]
    for yi, med, lo, hi in zip(y, meds, p25s, p75s):
        ax_a.plot([lo, hi], [yi, yi], color=OI["blue"], linewidth=5,
                  alpha=0.35, solid_capstyle="round", zorder=2)
        ax_a.plot([med], [yi], marker="o", markersize=6, color=OI["blue"],
                  markeredgecolor="white", markeredgewidth=0.9, zorder=4)
    ax_a.axvline(overall_med, color=OI["vermillion"], linestyle="--",
                 linewidth=1.3,
                 label=f"Overall median {overall_med:.1f}%")
    for yi, p in zip(y, pools):
        ax_a.annotate(f"{p['med_cache_hit_pct']:.1f}%  (n={p['cache_n']})",
                      (p["p75_cache_hit_pct"], yi),
                      textcoords="offset points", xytext=(5, 0),
                      va="center", fontsize=7.5)
    ax_a.set_yticks(y)
    ax_a.set_yticklabels(names, fontsize=8.5)
    ax_a.set_xlabel("Warm KV-cache hit (%)  [bar = P25\u2013P75, dot = median]")
    ax_a.set_title("A. Warm KV-cache hit by pool", loc="left", fontsize=10,
                   fontweight="bold")
    style_ax(ax_a)
    ax_a.grid(True, axis="x", linestyle="--", alpha=0.25)
    ax_a.grid(False, axis="y")
    ax_a.set_xlim(min(p25s) - 4, 105)
    ax_a.legend(fontsize=7.5, loc="upper left", framealpha=0.95)

    # Panel B: median vs P90 wall duration dumbbell-style grouped bars.
    by_dur = sorted(summary["by_pool"], key=lambda p: p["med_dur_s"])
    labels = [p["pool"] for p in by_dur]
    med_d = [p["med_dur_s"] for p in by_dur]
    p90_d = [p["p90_dur_s"] for p in by_dur]
    xb = np.arange(len(by_dur))
    w = 0.38
    ax_b.bar(xb - w / 2, med_d, width=w, color=OI["blue"],
             label="Median duration", edgecolor="white", linewidth=0.4)
    ax_b.bar(xb + w / 2, p90_d, width=w, color=OI["orange"],
             label="P90 duration", edgecolor="white", linewidth=0.4)
    for xi, m_val, p_val in zip(xb, med_d, p90_d):
        ax_b.annotate(f"{m_val:.0f}", (xi - w / 2, m_val),
                      textcoords="offset points", xytext=(0, 3),
                      ha="center", fontsize=6.5, color=OI["blue"])
        ax_b.annotate(f"{p_val:.0f}", (xi + w / 2, p_val),
                      textcoords="offset points", xytext=(0, 3),
                      ha="center", fontsize=6.5, color="#8A5A00")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax_b.set_ylabel("Wall duration (s)")
    ax_b.set_xlabel("Pool (sorted by median duration)")
    ax_b.set_title("B. Wall duration by pool: median vs P90", loc="left",
                   fontsize=10, fontweight="bold")
    style_ax(ax_b)
    ax_b.set_ylim(0, max(p90_d) * 1.38)
    ax_b.legend(fontsize=7.5, loc="upper left",
                bbox_to_anchor=(0, 0.86), framealpha=0.95)
    ax_b.annotate(
        f"Median TTFT spread (pools with n \u2265 {min_pool_n}): "
        f"{fmt_ttft(ttft_lo)} \u2013 {fmt_ttft(ttft_hi)}",
        xy=(0.98, 0.96), xycoords="axes fraction", ha="right", va="top",
        fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#666666",
                  alpha=0.95),
    )
    return save_fig(fig, "fig3_cache_and_latency")


# --------------------------------------------------------------------------
# Figure 4 -- fleet-sim ablations and timeout sweep.
# --------------------------------------------------------------------------

def _metric(res: dict, key: str):
    m = res["metrics"][key]
    return float(m["mean"]), float(m["ci95_half"])


def fig4_fleetsim_ablations(sim: dict) -> list[Path]:
    order = sim["config"]["policies"]
    seeds = sim["config"]["seeds"]
    results = sim["results"]
    labels = [POLICY_LABELS.get(p, p) for p in order]
    util = [_metric(results[p], "engineering_utility_v2") for p in order]
    comp = [_metric(results[p], "completion_rate_pct") for p in order]
    kills = [_metric(results[p], "active_timeout_kill_pct") for p in order]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.5, 4.5),
                                     constrained_layout=True,
                                     gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel A: grouped bars with error bars; kills annotated per policy.
    x = np.arange(len(order))
    w = 0.38
    ax_a.bar(x - w / 2, [u[0] for u in util], width=w, color=OI["blue"],
             label="Engineering Utility v2", edgecolor="white", linewidth=0.4)
    ax_a.errorbar(x - w / 2, [u[0] for u in util], yerr=[u[1] for u in util],
                  fmt="none", ecolor="#333333", capsize=3, linewidth=1.0)
    ax_a.bar(x + w / 2, [c[0] for c in comp], width=w, color=OI["green"],
             label="Completion % (<=2R)", edgecolor="white", linewidth=0.4)
    ax_a.errorbar(x + w / 2, [c[0] for c in comp], yerr=[c[1] for c in comp],
                  fmt="none", ecolor="#333333", capsize=3, linewidth=1.0)
    for xi, (u, c, k) in enumerate(zip(util, comp, kills)):
        ax_a.annotate(f"{u[0]:.1f}", (xi - w / 2, u[0] + u[1]),
                      textcoords="offset points", xytext=(0, 5),
                      ha="center", va="bottom", fontsize=7, color=OI["blue"])
        ax_a.annotate(f"{c[0]:.1f}", (xi + w / 2, c[0] + c[1]),
                      textcoords="offset points", xytext=(0, 5),
                      ha="center", va="bottom", fontsize=7, color="#00664D")
        top = max(u[0] + u[1], c[0] + c[1])
        ax_a.annotate(f"kills {k[0]:.1f}%", (xi, top),
                      textcoords="offset points", xytext=(0, 20),
                      ha="center", va="bottom", fontsize=7,
                      color=OI["vermillion"], fontweight="bold")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
    ax_a.set_ylabel("Score / completion (%)")
    ax_a.set_title(f"A. Policy ablations (mean \u00b1 95% CI, {seeds} seeds)",
                   loc="left", fontsize=10, fontweight="bold")
    style_ax(ax_a)
    ax_a.set_ylim(0, max(max(u[0] + u[1], c[0] + c[1])
                         for u, c in zip(util, comp)) * 1.38)
    ax_a.legend(fontsize=7.5, loc="upper left", framealpha=0.95)

    # Panel B: timeout sweep, dual axis.
    sweep = sim["sensitivity"]["timeout_sweep"]
    points = sweep["points"]
    fixed = [p for p in points if p["timeout_mode"] == "fixed"]
    dynamic_pts = [p for p in points if p["timeout_mode"] == "dynamic"]
    fixed.sort(key=lambda p: float(p["fixed_timeout_s"]))
    fx = [float(p["fixed_timeout_s"]) for p in fixed]
    f_kills = [_metric({"metrics": p["metrics"]}, "active_timeout_kill_pct")
               for p in fixed]
    f_util = [_metric({"metrics": p["metrics"]}, "engineering_utility_v2")
              for p in fixed]
    consts = sim["config"]["constants"]
    dyn_x = float(consts["dynamic_max_timeout_s"])
    dyn_label = (
        f"Dynamic {float(consts['dynamic_base_timeout_s']):.0f}"
        f"\u2192{dyn_x:.0f}s"
    )
    line_k, = ax_b.plot(fx, [k[0] for k in f_kills], color=OI["vermillion"],
                        marker="o", markersize=4, linewidth=1.5,
                        label="Active timeout kills (fixed)")
    ax_b.errorbar(fx, [k[0] for k in f_kills], yerr=[k[1] for k in f_kills],
                  fmt="none", ecolor=OI["vermillion"], capsize=3, alpha=0.7)
    ax_b.set_xlabel("Fixed timeout (s)  \u2192  dynamic point at max timeout")
    ax_b.set_ylabel("Active timeout kills (%)", color=OI["vermillion"])
    ax_b.tick_params(axis="y", labelcolor=OI["vermillion"])
    ax_b.set_title("B. Timeout sweep on full-fleet routing", loc="left",
                   fontsize=10, fontweight="bold")
    style_ax(ax_b)
    ax_util = ax_b.twinx()
    line_u, = ax_util.plot(fx, [u[0] for u in f_util], color=OI["blue"],
                           marker="s", markersize=4, linewidth=1.5,
                           label="Engineering Utility v2 (fixed)")
    ax_util.errorbar(fx, [u[0] for u in f_util],
                     yerr=[u[1] for u in f_util], fmt="none",
                     ecolor=OI["blue"], capsize=3, alpha=0.7)
    ax_util.set_ylabel("Engineering Utility v2", color=OI["blue"])
    ax_util.tick_params(axis="y", labelcolor=OI["blue"])
    ax_util.spines["top"].set_visible(False)
    ax_util.grid(False)
    if dynamic_pts:
        dp = dynamic_pts[0]
        dk = _metric({"metrics": dp["metrics"]}, "active_timeout_kill_pct")
        du = _metric({"metrics": dp["metrics"]}, "engineering_utility_v2")
        ax_b.plot([dyn_x], [dk[0]], marker="*", markersize=16,
                  color=OI["vermillion"], markeredgecolor="white",
                  markeredgewidth=0.8, linestyle="none", zorder=6)
        ax_util.plot([dyn_x], [du[0]], marker="*", markersize=16,
                     color=OI["blue"], markeredgecolor="white",
                     markeredgewidth=0.8, linestyle="none", zorder=6)
        ax_b.annotate(f"{dyn_label}\nkills {dk[0]:.1f}%",
                      (dyn_x, dk[0]), textcoords="offset points",
                      xytext=(-16, 18), fontsize=8, color=OI["vermillion"],
                      fontweight="bold", ha="right", va="bottom",
                      bbox=dict(boxstyle="round,pad=0.3", fc="white",
                                ec=OI["vermillion"], alpha=0.95),
                      arrowprops=dict(arrowstyle="-", color=OI["vermillion"],
                                      lw=0.8))
        ax_util.annotate(f"utility {du[0]:.1f}", (dyn_x, du[0]),
                         textcoords="offset points", xytext=(-64, -18),
                         fontsize=8, color=OI["blue"], fontweight="bold",
                         bbox=dict(boxstyle="round,pad=0.3", fc="white",
                                   ec=OI["blue"], alpha=0.95))
    # A fixed sweep point can share the dynamic maximum; draw one tick there.
    all_x = sorted(set(fx + ([dyn_x] if dynamic_pts else [])))
    ax_b.set_xlim(min(all_x) - 40, max(all_x) + 60)
    ax_b.set_xticks(all_x)
    ax_b.set_xticklabels([f"{v:.0f}" for v in all_x],
                         fontsize=8, rotation=55, ha="right")
    # Reserve a clear band for the legend above every fixed-point CI.
    ax_b.set_ylim(0, max(k[0] + k[1] for k in f_kills) * 1.25)
    u_low = min(u[0] - u[1] for u in f_util)
    u_high = max(u[0] + u[1] for u in f_util)
    ax_util.set_ylim(u_low - 2, u_high + (u_high - u_low) * 0.30)
    handles = [line_k, line_u]
    ax_b.legend(handles, [h.get_label() for h in handles], fontsize=8,
                loc="upper center", bbox_to_anchor=(0.40, 1.0),
                framealpha=0.95)
    return save_fig(fig, "fig4_fleetsim_ablations")


# --------------------------------------------------------------------------
# Figure 5 -- render the existing CodeRouterBench evaluation, without rerunning
# policies or rewriting external tables.
# --------------------------------------------------------------------------

def fig5_coderouterbench(results: dict) -> list[Path]:
    from eval_coderouterbench import OUR_EXP2_POLICY, SHORT_MODEL_LABELS

    # Native paper width keeps every label >=8pt after inclusion at 6.8in.
    # Stacking the panels leaves room for ten policy ticks and six legend items.
    with plt.rc_context({
        "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 9,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    }):
        fig, (ax_a, ax_b) = plt.subplots(
            2, 1, figsize=(6.8, 6.8), constrained_layout=True,
        )
        exp = results["exp1_unconstrained"]["ood176"]
        colors = [OI[c] for c in (
            "blue", "orange", "green", "vermillion",
            "sky", "pink", "grey", "black",
        )]
        offsets = {
            "claude-opus-4-6": (-6, -14),
            "claude-sonnet-4-6": (6, -12),
            "gpt-5.4": (7, 5),
            "glm-5": (6, 4),
            "kimi-k2.5": (6, 1),
            "MiniMax-M2.7": (9, 6),
            "Qwen3-Max": (16, -8),
            "qwen3.5-plus": (8, -6),
        }
        for idx, model in enumerate(exp["static_models"]):
            point = (model["mean_cost_usd"], model["pass_pct"])
            ax_a.scatter(*point, s=34, color=colors[idx % len(colors)],
                         edgecolor="white", linewidth=0.5, zorder=3)
            ax_a.annotate(
                SHORT_MODEL_LABELS.get(model["model"], model["model"]), point,
                xytext=offsets.get(model["model"], (6, 4)),
                textcoords="offset points", fontsize=8.5,
                ha="right" if model["model"] == "claude-opus-4-6" else "left",
                path_effects=TEXT_HALO,
                arrowprops=(dict(arrowstyle="-", color=OI["grey"], lw=0.6,
                                 shrinkA=3, shrinkB=4)
                            if model["model"] == "Qwen3-Max" else None),
            )
        frontier = exp["static_pareto_frontier"]
        if len(frontier) >= 2:
            ax_a.plot(
                [p["cost_usd"] for p in frontier],
                [p["pass_pct"] for p in frontier],
                "--", color=OI["grey"], lw=1, zorder=2,
                label="Static Pareto frontier",
            )
        hierarchical = exp["policies"]["fleet_ec_hierarchical"]
        global_ec = exp["policies"]["online_ec_global"]
        n = exp["n_tasks"]
        ax_a.errorbar(
            hierarchical["total_cost_usd"]["mean"] / n,
            hierarchical["pass_pct"]["mean"],
            xerr=hierarchical["total_cost_usd"]["ci95"] / n,
            yerr=hierarchical["pass_pct"]["ci95"],
            fmt="*", markersize=12, color=OI["blue"],
            markeredgecolor="white", markeredgewidth=0.7, zorder=5,
            label="Hierarchical EC (Ours)",
        )
        ax_a.scatter(
            global_ec["total_cost_usd"]["mean"] / n,
            global_ec["pass_pct"]["mean"], marker="s", s=34,
            color=OI["green"], edgecolor="white", linewidth=0.6, zorder=4,
            label="Online EC (Global EB)",
        )
        ax_a.scatter(
            exp["oracle_per_task_mean_cost"], exp["oracle_per_task_mean_pass_pct"],
            marker="D", s=44, color=OI["vermillion"], edgecolor="black",
            linewidth=0.6, zorder=5, label="Oracle (per-task min EC)",
        )
        ax_a.set(
            xlabel="Mean API cost per task (USD)",
            ylabel="Pass / Resolve rate (%)", xlim=(0, None),
        )
        ax_a.set_title(
            "A. Unconstrained Streaming Frontier (ood176, B = $3)",
            loc="left", fontweight="bold",
        )
        style_ax(ax_a)
        ax_a.grid(True, linestyle=":", alpha=0.4, linewidth=0.6)
        ax_a.legend(loc="lower right", framealpha=0.95)

        policies = [
            ("static_priority_fallback", "Static\nPriority"),
            ("round_robin_quota_skip", "RR\nSkip"),
            ("fleet_ec_oblivious", "EC\nObliv."),
            ("fleet_quota_ec_no_urgency", "No-Urg\n(ablat.)"),
            (OUR_EXP2_POLICY, "Full\n(Ours)"),
        ]
        cluster_width = len(policies) * 2 + 1.6
        width = 0.82
        ticks, tick_labels = [], []
        for s_idx, split in enumerate(("ood176", "id_test")):
            quota = results["exp2_quota"][split]
            base = s_idx * cluster_width
            for p_idx, (policy, label) in enumerate(policies):
                center = base + p_idx * 2 + 1
                metric = quota["policies"][policy]
                res, blocked = metric["effective_resolve_pct"], metric["quota_blocked_pct"]
                ours = policy == OUR_EXP2_POLICY
                ablation = policy == "fleet_quota_ec_no_urgency"
                res_color = OI["blue"] if ours else OI["green"] if ablation else OI["sky"]
                blk_color = OI["vermillion"] if ours else "#F4B183" if ablation else "#F2D7CC"
                ax_b.bar(
                    center - width / 2 - 0.02, res["mean"], width=width,
                    color=res_color, edgecolor=OI["blue"] if ours else "none",
                    linewidth=0.8, zorder=3, yerr=res["ci95"],
                    error_kw={"linewidth": 0.7, "ecolor": "#333333", "capsize": 1.5},
                )
                ax_b.bar(
                    center + width / 2 + 0.02, blocked["mean"], width=width,
                    color=blk_color, edgecolor="none", zorder=3,
                )
                ticks.append(center)
                tick_labels.append(label)
            ax_b.text(
                base + len(policies), 105,
                f"{split} (N = {quota['n_tasks']})",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold",
            )
        ax_b.axvline(cluster_width - 0.8, color="#BBBBBB", ls="--", lw=0.8)
        ax_b.set_xticks(ticks, tick_labels, fontsize=8.5)
        ax_b.set(ylabel="Percentage of stream tasks (%)", ylim=(0, 116))
        ax_b.set_title(
            "B. Multi-Subscription Quota Stress Test (35% envelopes)",
            loc="left", fontweight="bold",
        )
        style_ax(ax_b)
        legend_items = [
            Patch(facecolor=OI["sky"], label="Resolve (baselines)"),
            Patch(facecolor=OI["green"], label="Resolve (No-Urg)"),
            Patch(facecolor=OI["blue"], label="Resolve (Full)"),
            Patch(facecolor="#F2D7CC", label="Blocked (baselines)"),
            Patch(facecolor="#F4B183", label="Blocked (No-Urg)"),
            Patch(facecolor=OI["vermillion"], label="Blocked (Full)"),
        ]
        ax_b.legend(
            handles=legend_items, loc="upper center", bbox_to_anchor=(0.5, 0.91),
            ncol=3, framealpha=0.96, fontsize=8.5, handlelength=1.1,
            handletextpad=0.4, columnspacing=0.9, borderpad=0.45,
        )
        return save_fig(fig, "fig5_coderouterbench")


# --------------------------------------------------------------------------
# Tables (Markdown + LaTeX booktabs).
# --------------------------------------------------------------------------

def _paired_vs_full(sim: dict, policy: str, metric: str, full: str):
    """Paired per-seed difference of ``policy`` minus the full fleet."""
    a = sim["results"][policy]["metrics"][metric]["values"]
    b = sim["results"][full]["metrics"][metric]["values"]
    diffs = np.array(a, dtype=float) - np.array(b, dtype=float)
    mean_diff = float(np.mean(diffs))
    n = len(diffs)
    if n < 2 or float(np.std(diffs, ddof=1)) == 0:
        return mean_diff, 0.0, 1.0 if mean_diff == 0 else 0.0
    try:
        from scipy import stats

        t_stat, p_value = stats.ttest_rel(np.array(a, dtype=float),
                                          np.array(b, dtype=float))
        half = float(stats.t.ppf(0.975, n - 1)
                     * np.std(diffs, ddof=1) / math.sqrt(n))
        return mean_diff, half, float(p_value)
    except Exception:
        sd = float(np.std(diffs, ddof=1))
        half = 1.96 * sd / math.sqrt(n)
        z = mean_diff / (sd / math.sqrt(n)) if sd else 0.0
        p_value = math.erfc(abs(z) / math.sqrt(2))
        return mean_diff, half, float(p_value)


def build_tables(summary: dict, sim: dict, derived: dict) -> str:
    ds = summary["dataset"]
    cut = summary["timeout_cutover"]
    oc = summary["overclaim"]
    cov = oc["composition_coverage"]
    bounds = cov["fpcr_bounds"]
    cli = summary["cli_history_totals"]
    grand = cli["grand_total"]
    tokens_b = grand["tokens_m"] / 1000.0
    seeds = sim["config"]["seeds"]
    tasks = sim["config"]["tasks"]
    horizon = sim["config"]["horizon_h"]
    order = sim["config"]["policies"]
    full_policy = "agy_fleet_full" if "agy_fleet_full" in sim["results"] else order[-1]

    lines: list[str] = []
    lines.append("# Supplementary Tables")
    lines.append("")
    lines.append(
        "All values are generated programmatically from "
        "`data/anonymized_summary.json`, `data/anonymized_runs.jsonl`, and "
        "`data/sim_results.json` by `scripts/generate_figures.py`. "
        "No table entry is typed by hand."
    )
    lines.append("")
    lines.append(
        f"Sources cross-check: delegated runs in summary = "
        f"{fmt_int(ds['total_delegated_runs'])}; rows in runs file = "
        f"{fmt_int(derived['n_runs'])}; run-derived rescued total = "
        f"{fmt_int(derived['saved_total'])}; run-derived dynamic-mode runs = "
        f"{fmt_int(derived['dynamic_total'])}."
    )
    lines.append("")

    # ---- Table 1 -------------------------------------------------------
    lines.append("## Table 1. Deployment dataset and multi-provider CLI history")
    lines.append("")
    lines.append(
        f"Delegated deployment window {ds['date_range']['start']} to "
        f"{ds['date_range']['end']} ({fmt_int(ds['total_delegated_runs'])} "
        f"delegated runs across {ds['pools_n']} pools; "
        f"{fmt_int(ds['priced_runs_n'])} priced runs totalling "
        f"{fmt_usd(ds['total_api_eq_usd'])} API-equivalent). "
        f"Cache telemetry covers {fmt_int(ds['cache_telemetry_runs_n'])} runs "
        f"with median warm-cache hit {ds['median_warm_cache_hit_pct']:.1f}% "
        f"(P25 {ds['p25_warm_cache_hit_pct']:.1f}%, "
        f"P75 {ds['p75_warm_cache_hit_pct']:.1f}%). The multi-provider CLI "
        f"history below totals {fmt_int(grand['turns'])} turns and "
        f"{tokens_b:.2f} B tokens ({grand['tokens_m']:,.1f} M) at "
        f"{fmt_usd(grand['api_eq_usd'])} API-equivalent."
    )
    lines.append("")
    lines.append("| Provider | Turns | Tokens (M) | Tokens (B) | API-eq USD |")
    lines.append("|---|---:|---:|---:|---:|")
    for row in cli["by_provider"]:
        lines.append(
            f"| {row['provider']} | {fmt_int(row['turns'])} | "
            f"{row['tokens_m']:,.1f} | {row['tokens_m'] / 1000:.3f} | "
            f"{fmt_usd(row['api_eq_usd'])} |"
        )
    lines.append(
        f"| **Grand total** | **{fmt_int(grand['turns'])}** | "
        f"**{grand['tokens_m']:,.1f}** | **{tokens_b:.3f}** | "
        f"**{fmt_usd(grand['api_eq_usd'])}** |"
    )
    lines.append("")
    lines.append("```latex")
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(
        r"\caption{Deployment dataset and multi-provider CLI history. "
        r"Delegated runs: " + fmt_int(ds["total_delegated_runs"]) +
        r"; CLI history: " + fmt_int(grand["turns"]) + r" turns, "
        + f"{tokens_b:.2f}" + r" B tokens.}"
    )
    lines.append(r"\label{tab:dataset}")
    lines.append(r"\begin{tabular}{lrrrr}")
    lines.append(r"\toprule")
    lines.append(r"Provider & Turns & Tokens (M) & Tokens (B) & API-eq USD \\")
    lines.append(r"\midrule")
    for row in cli["by_provider"]:
        prov = row["provider"].replace("_", r"\_")
        lines.append(
            f"{prov} & {fmt_int(row['turns'])} & {row['tokens_m']:,.1f} & "
            f"{row['tokens_m'] / 1000:.3f} & {row['api_eq_usd']:,.2f} \\\\"
        )
    lines.append(r"\midrule")
    lines.append(
        f"Grand total & {fmt_int(grand['turns'])} & "
        f"{grand['tokens_m']:,.1f} & {tokens_b:.3f} & "
        f"{grand['api_eq_usd']:,.2f} \\\\"
    )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    lines.append("```")
    lines.append("")

    # ---- Table 2 -------------------------------------------------------
    pre, post = cut["pre"], cut["post"]
    test = cut["test"]
    lines.append("## Table 2. Activity-aware dynamic timeout cutover")
    lines.append("")
    lines.append(
        f"Cutover on {cut['cutover_date']}. Timeout rate fell from "
        f"{fmt_pct(pre['rate'])} ({pre['timeouts']}/{pre['n']}) before the "
        f"cutover to {fmt_pct(post['rate'])} ({post['timeouts']}/{post['n']}) "
        f"after it, a {cut['reduction_factor']:.1f}\u00d7 reduction "
        f"({test['method']}: z = {test['z_stat']:.3f}, "
        f"p = {fmt_p(test['p_value'])}). Rescued runs are dynamic-mode runs "
        f"that crossed the base timeout yet finished ok "
        f"(total {fmt_int(derived['saved_total'])}; run-file derivation agrees "
        f"with the daily ledger)."
    )
    lines.append("")
    lines.append("| Period | n | Timeouts | Timeout rate | Rescued by extension |")
    lines.append("|---|---:|---:|---:|---:|")
    lines.append(
        f"| Pre-cutover (< {cut['cutover_date']}) | {fmt_int(pre['n'])} | "
        f"{fmt_int(pre['timeouts'])} | {fmt_pct(pre['rate'], 2)} | "
        f"{fmt_int(pre['saved_by_extension_n'])} |"
    )
    lines.append(
        f"| Post-cutover (\u2265 {cut['cutover_date']}) | {fmt_int(post['n'])} | "
        f"{fmt_int(post['timeouts'])} | {fmt_pct(post['rate'], 2)} | "
        f"{fmt_int(post['saved_by_extension_n'])} |"
    )
    lines.append(
        f"| **Contrast** | \u2014 | \u2014 | "
        f"**{cut['reduction_factor']:.2f}\u00d7 reduction; "
        f"z = {test['z_stat']:.3f}; p = {fmt_p(test['p_value'])}** | "
        f"**Total rescued = {fmt_int(derived['saved_total'])}** |"
    )
    lines.append("")
    lines.append("```latex")
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(
        r"\caption{Pre vs.\ post activity-aware dynamic timeout cutover ("
        + cut["cutover_date"] + r"). Test: " + test["method"].replace("_", r"\_")
        + f"; $z = {test['z_stat']:.3f}$, $p = {fmt_p(test['p_value'])}$; "
        + f"reduction {cut['reduction_factor']:.2f}" + r"$\times$.}"
    )
    lines.append(r"\label{tab:cutover}")
    lines.append(r"\begin{tabular}{lrrrr}")
    lines.append(r"\toprule")
    lines.append(r"Period & $n$ & Timeouts & Timeout rate & Rescued \\")
    lines.append(r"\midrule")
    lines.append(
        f"Pre-cutover & {fmt_int(pre['n'])} & {fmt_int(pre['timeouts'])} & "
        f"{pre['rate'] * 100:.2f}\\% & {fmt_int(pre['saved_by_extension_n'])} \\\\"
    )
    lines.append(
        f"Post-cutover & {fmt_int(post['n'])} & {fmt_int(post['timeouts'])} & "
        f"{post['rate'] * 100:.2f}\\% & {fmt_int(post['saved_by_extension_n'])} \\\\"
    )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    lines.append("```")
    lines.append("")

    # ---- Table 3 -------------------------------------------------------
    lines.append("## Table 3. Per-pool telemetry profile")
    lines.append("")
    lines.append(
        "Ok% and timeout% use each pool's delegated run count as denominator. "
        "Warm-cache columns report the median with the P25\u2013P75 interval. "
        "Duration columns are wall-clock seconds; TTFT is the per-pool median."
    )
    lines.append("")
    lines.append(
        "| Pool | n | Ok% | Timeout% | Warm cache median [P25, P75] (%) "
        "| Median dur. (s) | P90 dur. (s) | Median TTFT | API-eq USD |"
    )
    lines.append("|---|---:|---:|---:|---|---:|---:|---|---:|")
    for p in sorted(summary["by_pool"], key=lambda q: -q["n"]):
        ok_pct = (p["ok_n"] / p["n"] * 100) if p["n"] else 0
        lines.append(
            f"| {p['pool']} | {fmt_int(p['n'])} | {ok_pct:.1f}% | "
            f"{p['timeout_rate'] * 100:.1f}% | "
            f"{p['med_cache_hit_pct']:.1f} "
            f"[{p['p25_cache_hit_pct']:.1f}, {p['p75_cache_hit_pct']:.1f}] "
            f"(cache n={p['cache_n']}) | {p['med_dur_s']:.0f} | "
            f"{p['p90_dur_s']:.0f} | {fmt_ttft(p['med_ttft_ms'])} | "
            f"{fmt_usd(p['api_eq_usd'])} |"
        )
    lines.append("")
    lines.append("```latex")
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Per-pool telemetry profile.}")
    lines.append(r"\label{tab:pools}")
    lines.append(r"\begin{tabular}{lrrrrrrrr}")
    lines.append(r"\toprule")
    lines.append(
        r"Pool & $n$ & Ok\% & Timeout\% & Cache med.\ [P25, P75] (\%) "
        r"& Med.\ dur.\ (s) & P90 dur.\ (s) & Med.\ TTFT & API-eq USD \\"
    )
    lines.append(r"\midrule")
    for p in sorted(summary["by_pool"], key=lambda q: -q["n"]):
        ok_pct = (p["ok_n"] / p["n"] * 100) if p["n"] else 0
        prov = p["pool"].replace("_", r"\_")
        lines.append(
            f"{prov} & {fmt_int(p['n'])} & {ok_pct:.1f} & "
            f"{p['timeout_rate'] * 100:.1f} & "
            f"{p['med_cache_hit_pct']:.1f} "
            f"[{p['p25_cache_hit_pct']:.1f}, {p['p75_cache_hit_pct']:.1f}] & "
            f"{p['med_dur_s']:.0f} & {p['p90_dur_s']:.0f} & "
            f"{fmt_ttft(p['med_ttft_ms'])} & {p['api_eq_usd']:,.2f} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    lines.append("```")
    lines.append("")

    # ---- Table 4 -------------------------------------------------------
    lines.append("## Table 4. fleet-sim policy ablations")
    lines.append("")
    lines.append(
        f"Discrete-event simulation calibrated on the delegated traces "
        f"({fmt_int(tasks)} tasks per seed, {seeds} seeds, "
        f"{horizon:.0f} h horizon). Entries are mean \u00b1 95% CI across "
        f"seeds. Paired deltas compare each policy with "
        f"{POLICY_LABELS.get(full_policy, full_policy)} on the same seeds "
        f"(paired t-test on per-seed differences)."
    )
    lines.append("")
    lines.append(
        "| Policy | Timeout mode | Utility v2 (mean \u00b1 95% CI) "
        "| Completion % (<=2R) (mean \u00b1 95% CI) "
        "| Active kills % (mean \u00b1 95% CI) "
        "| Paired \u0394Utility vs full (mean \u00b1 95% CI) | Paired p (Utility) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    tex_rows = []
    for pol in order:
        res = sim["results"][pol]
        u_m, u_c = _metric(res, "engineering_utility_v2")
        c_m, c_c = _metric(res, "completion_rate_pct")
        k_m, k_c = _metric(res, "active_timeout_kill_pct")
        label = POLICY_LABELS.get(pol, pol)
        mode = res.get("timeout_mode", "")
        if pol == full_policy:
            delta_txt, p_txt = "\u2014 (reference)", "\u2014"
            tex_delta, tex_p = "--- (reference)", "---"
        else:
            d_mean, d_half, d_p = _paired_vs_full(
                sim, pol, "engineering_utility_v2", full_policy)
            delta_txt = f"{d_mean:+.2f} \u00b1 {d_half:.2f}"
            p_txt = fmt_p(d_p)
            tex_delta = f"{d_mean:+.2f} \\pm {d_half:.2f}"
            tex_p = fmt_p(d_p)
        lines.append(
            f"| {label} (`{pol}`) | {mode} | {u_m:.2f} \u00b1 {u_c:.2f} | "
            f"{c_m:.2f} \u00b1 {c_c:.2f} | {k_m:.2f} \u00b1 {k_c:.2f} | "
            f"{delta_txt} | {p_txt} |"
        )
        tex_label = label.replace("&", r"\&")
        tex_mode = mode.replace("_", r"\_")
        tex_rows.append(
            f"{tex_label} & {tex_mode} & {u_m:.2f} \\pm {u_c:.2f} & "
            f"{c_m:.2f} \\pm {c_c:.2f} & {k_m:.2f} \\pm {k_c:.2f} & "
            f"{tex_delta} & {tex_p} \\\\"
        )
    lines.append("")
    lines.append(
        f"Review and censoring audit (for cross-reference with Figure 2): "
        f"cross-family overclaim {fmt_pct(oc['orchestrator_overclaim_rate'])} "
        f"({oc['orchestrator_overclaim_n']}/{oc['reviewed_claimed_clean_n']}); "
        f"Manski FPCR bounds lower {bounds['lower'] * 100:.2f}%, observed "
        f"{bounds['observed'] * 100:.2f}%, upper {bounds['upper'] * 100:.2f}% "
        f"(delivered {bounds['delivered_n']}, eligible {bounds['eligible_n']}, "
        f"missing {bounds['missing_n']}); "
        f"missing_r1_verdict_n = {cov['missing_r1_verdict_n']}, "
        f"unclosed_rate = {fmt_pct(cov['unclosed_rate'], 2)}."
    )
    lines.append("")
    lines.append("```latex")
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(
        r"\caption{fleet-sim policy ablations (mean $\pm$ 95\% CI across "
        + str(seeds) + r" seeds; paired $\Delta$ vs.\ full fleet).}"
    )
    lines.append(r"\label{tab:ablations}")
    lines.append(r"\begin{tabular}{llrrrrr}")
    lines.append(r"\toprule")
    lines.append(
        r"Policy & Timeout mode & Utility v2 & Completion \% ($<=$2R) "
        r"& Active kills \% & Paired $\Delta$Utility & Paired $p$ \\"
    )
    lines.append(r"\midrule")
    lines.extend(tex_rows)
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    lines.append("```")
    lines.append("")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Self-test.
# --------------------------------------------------------------------------

FIGURE_STEMS = [
    "fig1_timeout_cutover",
    "fig2_overclaim_and_censoring",
    "fig3_cache_and_latency",
    "fig4_fleetsim_ablations",
    "fig5_coderouterbench",
]
EXPECTED_SIZE_IN = {
    "fig1_timeout_cutover": (11.0, 4.2),
    "fig2_overclaim_and_censoring": (10.5, 4.2),
    "fig3_cache_and_latency": (11.0, 4.2),
    "fig4_fleetsim_ablations": (11.5, 4.5),
    "fig5_coderouterbench": (6.8, 6.8),
}


def run_self_test() -> int:
    summary, sim, runs = load_all()
    derived = derive_from_runs(runs)
    failures: list[str] = []
    passes: list[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        (passes if ok else failures).append(f"{name} {detail}".strip())
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

    # Source cross-checks (runs file vs summary ledger).
    for note in cross_check(summary, derived):
        check("source cross-check", False, note)
    if not cross_check(summary, derived):
        check("source cross-check runs-vs-summary", True,
              f"n_runs={derived['n_runs']} rescued={derived['saved_total']} "
              f"dynamic={derived['dynamic_total']}")

    # Figure files: existence, size, headers, pixel geometry.
    try:
        from PIL import Image
    except Exception:
        Image = None  # type: ignore
    for stem in FIGURE_STEMS:
        exp_w, exp_h = EXPECTED_SIZE_IN[stem]
        for ext in ("pdf", "png"):
            path = FIG_DIR / f"{stem}.{ext}"
            if not path.exists():
                check(f"{stem}.{ext} exists", False, "missing")
                continue
            size = path.stat().st_size
            check(f"{stem}.{ext} size>{MIN_FIG_BYTES // 1024}KB",
                  size > MIN_FIG_BYTES, f"{size} bytes")
            raw = path.read_bytes()[:8]
            if ext == "pdf":
                check(f"{stem}.pdf header", raw.startswith(b"%PDF"),
                      raw[:5].decode("ascii", "replace"))
            else:
                check(f"{stem}.png header", raw.startswith(b"\x89PNG"),
                      "png signature")
                if Image is not None:
                    with Image.open(path) as im:
                        w_px, h_px = im.size
                    # bbox_inches='tight' may only enlarge the canvas.
                    ok_dim = (
                        w_px >= exp_w * DPI * 0.9
                        and h_px >= exp_h * DPI * 0.85
                        and w_px <= exp_w * DPI * 1.6
                        and h_px <= exp_h * DPI * 1.8
                    )
                    check(f"{stem}.png dimensions ~{exp_w}x{exp_h}in@{DPI}dpi",
                          ok_dim, f"{w_px}x{h_px}px")

    # Tables: regenerate in memory and require byte-exact agreement, then
    # spot-check that headline values derived from the JSON sources appear.
    if not TABLES_PATH.exists():
        check("paper/tables.md exists", False, "missing")
    else:
        on_disk = TABLES_PATH.read_text(encoding="utf-8")
        expected = build_tables(summary, sim, derived)
        check("paper/tables.md byte-exact vs regenerated",
              on_disk == expected,
              f"{len(on_disk)} chars on disk, {len(expected)} regenerated")
        ds = summary["dataset"]
        cut = summary["timeout_cutover"]
        oc = summary["overclaim"]
        grand = summary["cli_history_totals"]["grand_total"]
        probes = {
            "total delegated runs": fmt_int(ds["total_delegated_runs"]),
            "CLI turns": fmt_int(grand["turns"]),
            "CLI tokens B": f"{grand['tokens_m'] / 1000:.2f} B",
            "pre rate": fmt_pct(cut["pre"]["rate"]),
            "post rate": fmt_pct(cut["post"]["rate"]),
            "cutover p": fmt_p(cut["test"]["p_value"]),
            "rescued total": fmt_int(derived["saved_total"]),
            "overclaim rate": fmt_pct(oc["orchestrator_overclaim_rate"]),
            "overall cache median": f"{ds['median_warm_cache_hit_pct']:.1f}%",
        }
        for name, needle in probes.items():
            check(f"tables.md contains {name}", needle in on_disk,
                  repr(needle))
        for p in summary["by_pool"]:
            needle = f"{p['med_cache_hit_pct']:.1f}"
            check(f"tables.md pool {p['pool']} cache median",
                  needle in on_disk, needle)
            needle_u = fmt_usd(p["api_eq_usd"])
            check(f"tables.md pool {p['pool']} USD", needle_u in on_disk,
                  needle_u)
        for pol in sim["config"]["policies"]:
            u_m, u_c = _metric(sim["results"][pol], "engineering_utility_v2")
            needle = f"{u_m:.2f} \u00b1 {u_c:.2f}"
            check(f"tables.md policy {pol} utility", needle in on_disk,
                  needle)
        for token in (r"\toprule", r"\midrule", r"\bottomrule",
                      r"\begin{table}", r"\end{table}"):
            check(f"tables.md booktabs {token}", token in on_disk, "")

    print(f"\nSelf-test: {len(passes)} passed, {len(failures)} failed")
    if failures:
        print("Failures:")
        for item in failures:
            print(f"  - {item}")
    return 1 if failures else 0


# --------------------------------------------------------------------------
# Entry point.
# --------------------------------------------------------------------------

def build_all() -> list[Path]:
    setup_style()
    summary, sim, runs = load_all()
    derived = derive_from_runs(runs)
    for note in cross_check(summary, derived):
        print(f"warning: {note}", file=sys.stderr)
    written: list[Path] = []
    written += fig1_timeout_cutover(summary, derived)
    written += fig2_overclaim_and_censoring(summary)
    written += fig3_cache_and_latency(summary, sim)
    written += fig4_fleetsim_ablations(sim)
    written += fig5_coderouterbench(load_json(DATA_DIR / "coderouterbench_results.json"))
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_PATH.write_text(build_tables(summary, sim, derived),
                           encoding="utf-8")
    written.append(TABLES_PATH)
    return written


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true",
                        help="verify outputs against data sources and exit")
    args = parser.parse_args(argv)
    if args.self_test:
        missing = [FIG_DIR / f"{s}.{e}" for s in FIGURE_STEMS
                   for e in ("pdf", "png") if not (FIG_DIR / f"{s}.{e}").exists()]
        if missing or not TABLES_PATH.exists():
            print("Self-test: outputs missing, building first ...")
            for path in build_all():
                print(f"  wrote {path.relative_to(ROOT)} "
                      f"({path.stat().st_size} bytes)")
        return run_self_test()
    for path in build_all():
        print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



