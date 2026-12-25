# External Benchmark Tables: CodeRouterBench

All entries are generated programmatically by `scripts/eval_coderouterbench.py` from the public Hugging Face dataset `Lance1573/CodeRouterBench` (`ood176` and `id_test`), with **zero API calls** and 20 paired shuffled task-order seeds (seeds 0–19, common random numbers).

**Provenance and benchmark caveats.** Model names are Lance1573/CodeRouterBench benchmark-canonical model labels (including upstream `new64` canonical model mappings in `ood176`; per-row `source_model` strings are not substituted), and costs are dataset-reported `cost_usd` values (`token_log_pricing`). The upstream release reports 42 missing-token records in `id_test`, which appear in the long CSV as 42 zero-cost (`cost_usd = 0`) model cells (all with score 0.0); we retain these dataset-reported costs as published. `static_cheapest` is **hindsight-selected on the split** (minimum split-mean cost model: `kimi-k2.5` on `ood176`, `Qwen3-Max` on `id_test`) and therefore uses test-set cost hindsight.

**Expected cost (EC).** `EC(t, m) = cost_usd(t, m) + (1 - score(t, m)) * B`, where `B = $3.0` for `ood176` (agentic repo-level tasks; matches `bad_outcome_usd = 3.0`) and `B = $1.0` for `id_test` (single-turn coding; matches `bad_outcome_usd = 1.0`). `score` is binary `resolved` for `ood176` and the dataset `score` for `id_test`. Resolve/Pass % is the mean score over all stream tasks (×100). Cumulative Regret is `Σ_t [EC(t, m_t) - EC(t, m*_t)]` against the hindsight per-task EC oracle `m*_t = argmin_m EC(t, m)`.

**Uncertainty and tests.** Cells show mean ± 95% Student-t CI across the 20 seeds. These intervals quantify **stream-order permutation uncertainty conditional on the fixed benchmark tasks** (they do NOT capture task-sampling generalization to new benchmarks; consequently static non-adaptive policies have 0.00 CI width). Paired tests use identical task permutations per seed and paired two-sided Student t-tests on per-seed differences (degenerate zero-variance differences report `t = null` with explicit p and `degenerate_zero_var = true` in JSON). `p (EC vs ours)` is the paired p-value on Mean EC against `Hierarchical EC (Ours)`. `Cost vs Opus` is `100 × (Cost_policy / Cost_static_opus - 1)` (negative = cheaper than always Opus).

**Online router hyperparameters.** Beta prior concentration `alpha0 + beta0 = 4` (`alpha0 = beta0 = 2` strength) centered at a prior mean pass rate derived from `models.json` tier and relative blended token price; running mean cost per model; hierarchical shrinkage `p_hat(d, m) = (S_{d,m} + kappa * p_glob_m) / (N_{d,m} + kappa)` with `kappa = 5.0` (analogous shrinkage for cost); cold-start trial credit `0.10 * B` USD subtracted from EC_hat for models with global `n < 5` (matching agy-fleet `auto_trial` `trial_credit` for `max_n = 5`). Zero neural training.

## Table E1. Experiment 1 — Unconstrained Pay-Per-Token Streaming on ood176 (N = 176 tasks, B = $3.0, 20 seeds). Cheapest static model: kimi-k2.5.

| Policy | Pass % (mean ± 95% CI) | Total Cost USD | Cost vs Opus | Mean EC (USD) | Cum. Regret (USD) | Resolved / USD | p (EC vs ours) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Oracle (hindsight EC) | 77.84 ± 0.00 | 20.59 ± 0.00 | -89.4% | 0.7817 ± 0.0000 | 0.00 ± 0.00 | 6.655 | 9.0e-11 |
| Static Opus 4.6 | 63.64 ± 0.00 | 194.91 ± 0.00 | +0.0% | 2.1983 ± 0.0000 | 249.32 ± 0.00 | 0.575 | 3.2e-14 |
| Static GPT-5.4 | 64.20 ± 0.00 | 18.27 ± 0.00 | -90.6% | 1.1777 ± 0.0000 | 69.68 ± 0.00 | 6.186 | 0.0019 |
| Static Cheapest (kimi-k2.5) | 19.89 ± 0.00 | 1.46 ± 0.00 | -99.2% | 2.4117 ± 0.0000 | 286.88 ± 0.00 | 23.933 | 5.6e-16 |
| Round Robin | 41.99 ± 1.22 | 52.29 ± 2.95 | -73.2% | 2.0375 ± 0.0397 | 221.00 ± 6.99 | 1.433 | 2.9e-12 |
| Online EC (Global EB) | 58.41 ± 3.51 | 21.97 ± 1.92 | -88.7% | 1.3726 ± 0.1048 | 103.99 ± 18.44 | 4.802 | 0.0806 |
| **Hierarchical EC (Ours)** | 59.60 ± 3.15 | 21.44 ± 1.74 | -89.0% | 1.3338 ± 0.0905 | 97.16 ± 15.93 | 4.966 | — |

```latex
\begin{table}[t]
\centering
\caption{Table E1. Experiment 1 --- Unconstrained Pay-Per-Token Streaming on ood176 (N = 176 tasks, B = \$3.0, 20 seeds). Cheapest static model: kimi-k2.5.}
\label{tab:crb-exp1-ood}
\begin{tabular}{lrrrrrrr}
\toprule
Policy & Pass \% (mean $\pm$ 95\% CI) & Total Cost USD & Cost vs Opus & Mean EC (USD) & Cum. Regret (USD) & Resolved / USD & p (EC vs ours) \\
\midrule
Oracle (hindsight EC) & 77.84 $\pm$ 0.00 & 20.59 $\pm$ 0.00 & -89.4\% & 0.7817 $\pm$ 0.0000 & 0.00 $\pm$ 0.00 & 6.655 & $9.0\times 10^{-11}$ \\
Static Opus 4.6 & 63.64 $\pm$ 0.00 & 194.91 $\pm$ 0.00 & +0.0\% & 2.1983 $\pm$ 0.0000 & 249.32 $\pm$ 0.00 & 0.575 & $3.2\times 10^{-14}$ \\
Static GPT-5.4 & 64.20 $\pm$ 0.00 & 18.27 $\pm$ 0.00 & -90.6\% & 1.1777 $\pm$ 0.0000 & 69.68 $\pm$ 0.00 & 6.186 & 0.0019 \\
Static Cheapest (kimi-k2.5) & 19.89 $\pm$ 0.00 & 1.46 $\pm$ 0.00 & -99.2\% & 2.4117 $\pm$ 0.0000 & 286.88 $\pm$ 0.00 & 23.933 & $5.6\times 10^{-16}$ \\
Round Robin & 41.99 $\pm$ 1.22 & 52.29 $\pm$ 2.95 & -73.2\% & 2.0375 $\pm$ 0.0397 & 221.00 $\pm$ 6.99 & 1.433 & $2.9\times 10^{-12}$ \\
Online EC (Global EB) & 58.41 $\pm$ 3.51 & 21.97 $\pm$ 1.92 & -88.7\% & 1.3726 $\pm$ 0.1048 & 103.99 $\pm$ 18.44 & 4.802 & 0.0806 \\
\textbf{Hierarchical EC (Ours)} & 59.60 $\pm$ 3.15 & 21.44 $\pm$ 1.74 & -89.0\% & 1.3338 $\pm$ 0.0905 & 97.16 $\pm$ 15.93 & 4.966 & -- \\
\bottomrule
\end{tabular}
% N=176, B=\$3.0; 20 paired seeds.
\end{table}
```

## Table E2. Experiment 1 — Unconstrained Pay-Per-Token Streaming on id_test (N = 2919 tasks, B = $1.0, 20 seeds). Cheapest static model: Qwen3-Max.

| Policy | Pass % (mean ± 95% CI) | Total Cost USD | Cost vs Opus | Mean EC (USD) | Cum. Regret (USD) | Resolved / USD | p (EC vs ours) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Oracle (hindsight EC) | 60.02 ± 0.00 | 5.43 ± 0.00 | -84.0% | 0.4017 ± 0.0000 | 0.00 ± 0.00 | 322.783 | 1.3e-18 |
| Static Opus 4.6 | 43.83 ± 0.00 | 34.02 ± 0.00 | +0.0% | 0.5733 ± 0.0000 | 501.14 ± 0.00 | 37.609 | 0.0012 |
| Static GPT-5.4 | 42.21 ± 0.00 | 16.57 ± 0.00 | -51.3% | 0.5835 ± 0.0000 | 530.96 ± 0.00 | 74.357 | 7.8e-06 |
| Static Cheapest (Qwen3-Max) | 39.67 ± 0.00 | 1.53 ± 0.00 | -95.5% | 0.6038 ± 0.0000 | 590.16 ± 0.00 | 755.836 | 2.1e-09 |
| Round Robin | 39.31 ± 0.22 | 14.57 ± 0.14 | -57.2% | 0.6119 ± 0.0022 | 613.78 ± 6.32 | 78.772 | 3.2e-10 |
| Online EC (Global EB) | 41.90 ± 0.76 | 23.27 ± 4.51 | -31.6% | 0.5890 ± 0.0063 | 546.85 ± 18.53 | 81.831 | 1.4e-05 |
| **Hierarchical EC (Ours)** | 44.87 ± 0.95 | 14.88 ± 2.67 | -56.3% | 0.5564 ± 0.0094 | 451.59 ± 27.38 | 107.768 | — |

```latex
\begin{table}[t]
\centering
\caption{Table E2. Experiment 1 --- Unconstrained Pay-Per-Token Streaming on id\_test (N = 2919 tasks, B = \$1.0, 20 seeds). Cheapest static model: Qwen3-Max.}
\label{tab:crb-exp1-id}
\begin{tabular}{lrrrrrrr}
\toprule
Policy & Pass \% (mean $\pm$ 95\% CI) & Total Cost USD & Cost vs Opus & Mean EC (USD) & Cum. Regret (USD) & Resolved / USD & p (EC vs ours) \\
\midrule
Oracle (hindsight EC) & 60.02 $\pm$ 0.00 & 5.43 $\pm$ 0.00 & -84.0\% & 0.4017 $\pm$ 0.0000 & 0.00 $\pm$ 0.00 & 322.783 & $1.3\times 10^{-18}$ \\
Static Opus 4.6 & 43.83 $\pm$ 0.00 & 34.02 $\pm$ 0.00 & +0.0\% & 0.5733 $\pm$ 0.0000 & 501.14 $\pm$ 0.00 & 37.609 & 0.0012 \\
Static GPT-5.4 & 42.21 $\pm$ 0.00 & 16.57 $\pm$ 0.00 & -51.3\% & 0.5835 $\pm$ 0.0000 & 530.96 $\pm$ 0.00 & 74.357 & $7.8\times 10^{-6}$ \\
Static Cheapest (Qwen3-Max) & 39.67 $\pm$ 0.00 & 1.53 $\pm$ 0.00 & -95.5\% & 0.6038 $\pm$ 0.0000 & 590.16 $\pm$ 0.00 & 755.836 & $2.1\times 10^{-9}$ \\
Round Robin & 39.31 $\pm$ 0.22 & 14.57 $\pm$ 0.14 & -57.2\% & 0.6119 $\pm$ 0.0022 & 613.78 $\pm$ 6.32 & 78.772 & $3.2\times 10^{-10}$ \\
Online EC (Global EB) & 41.90 $\pm$ 0.76 & 23.27 $\pm$ 4.51 & -31.6\% & 0.5890 $\pm$ 0.0063 & 546.85 $\pm$ 18.53 & 81.831 & $1.4\times 10^{-5}$ \\
\textbf{Hierarchical EC (Ours)} & 44.87 $\pm$ 0.95 & 14.88 $\pm$ 2.67 & -56.3\% & 0.5564 $\pm$ 0.0094 & 451.59 $\pm$ 27.38 & 107.768 & -- \\
\bottomrule
\end{tabular}
% N=2919, B=\$1.0; 20 paired seeds.
\end{table}
```

## Table E3a. Experiment 2 — Multi-Subscription Provider Quota Regime (20 paired seeds)

**Hindsight-normalized stress-test envelopes.** The 8 models map to their 6 real provider pools from `models.json` (Anthropic: Opus 4.6 + Sonnet 4.6; OpenAI: GPT-5.4; Moonshot: Kimi K2.5; Zhipu: GLM-5; MiniMax: M2.7; Alibaba: Qwen3-Max + Qwen3.5-Plus). Exp 2 pool envelopes are **hindsight-normalized stress-test budgets**: `Budget_p = 0.35 * N * mean_{m in pool}(mean cost_usd of m)`, computed once from split-average model costs and **identical for all policies**. They are used solely to size a stress test where no single pool can serve 100% of the burst — online policies never access these split means for routing.

**Zero cost lookahead: cooldown eligibility + in-flight settlement.** A pool `p` is eligible (not in cooldown) iff `remaining_budget[p] > 0` (or, for the expiring pool pre-reset, `remaining_surplus > 0 or remaining_budget[p] > 0`). Eligibility checks and model selection use **only** online historical estimates (`p_hat`, `cost_hat`), pool cooldown status, and remaining surplus headroom — **never the current task's realized `costs[m]`**. After routing, the in-flight request executes and settles its realized cost `c` against `remaining_surplus` first (if active) and then `remaining_budget[p]`, clamping balances at 0.0; crossing the cap locks the pool into cooldown for subsequent tasks (matching real subscription 5h windows). `overrun_usd` records the sum of `max(0, residual_cost - available_budget_before_settlement)` over in-flight settlements. If no pool is eligible (or a quota-oblivious router's chosen pool is in cooldown), the task is quota-blocked (`score = 0`, `cost = 0`, Effective EC = `B`).

**Expiring surplus and policies.** `Zhipu` (GLM-5) additionally holds an expiring surplus tranche (`Surplus_exp = Budget_Zhipu`) active only in the first half `[0, floor(N/2))` and settled before normal pool budget; unused surplus expires to 0 at the midpoint reset (its normal `remaining_budget` remains for the second half). Expiring Surplus Utilized % = `100 × surplus_burned_before_reset / Surplus_exp`. `Static Priority Fallback` uses the static ladder `gpt-5.4 → claude-opus-4-6 → claude-sonnet-4-6 → glm-5 → MiniMax-M2.7 → Qwen3-Max → qwen3.5-plus → kimi-k2.5` restricted to non-cooldown pools. `Fleet Quota-EC (no urgency)` is the exact paired ablation of `Fleet Quota-EC` with the expiring-surplus urgency discount set to 0. `Fleet Quota-EC` applies a self-stabilizing proportional urgency discount to estimated EC of expiring-pool models in window 1: `discount_frac = 0.5 * clamp(10.0 * (surplus_frac - time_frac), 0, 1)` (active only when surplus burn lags linear schedule).
| Split | Policy | Eff. Resolve % | Quota-Blocked % | Total Eff. Cost USD | Expiring Used % | Eff. Mean EC | Overrun USD |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ood176 | Static Opus (quota-oblivious) | 20.80 ± 1.45 | 67.76 ± 1.56 | 59.67 ± 0.64 | 0.0 ± 0.0 | 2.7151 ± 0.0442 | 0.9841 |
| ood176 | Static GPT-5.4 (quota-oblivious) | 22.98 ± 1.34 | 64.55 ± 1.34 | 6.49 ± 0.05 | 0.0 ± 0.0 | 2.3474 ± 0.0400 | 0.1008 |
| ood176 | Static Priority Fallback | 56.48 ± 1.23 | 0.00 ± 0.00 | 80.27 ± 0.84 | 0.0 ± 0.0 | 1.7618 ± 0.0379 | 1.8655 |
| ood176 | Fleet EC (quota-oblivious) | 27.36 ± 2.23 | 51.48 ± 2.90 | 11.98 ± 1.78 | 4.0 ± 2.7 | 2.2473 ± 0.0664 | 0.0715 |
| ood176 | Round Robin (quota skip) | 41.99 ± 1.22 | 0.00 ± 0.00 | 52.29 ± 2.95 | 16.8 ± 3.6 | 2.0375 ± 0.0397 | 0.0000 |
| ood176 | Fleet Quota-EC (no urgency) | 48.01 ± 2.49 | 0.00 ± 0.00 | 38.38 ± 7.51 | 7.7 ± 4.1 | 1.7778 ± 0.0569 | 0.3711 |
| ood176 | **Fleet Quota-EC (Ours)** | 48.98 ± 1.70 | 0.00 ± 0.00 | 34.40 ± 4.88 | 85.9 ± 11.6 | 1.7261 ± 0.0451 | 0.1419 |
| id_test | Static Opus (quota-oblivious) | 13.21 ± 0.41 | 69.78 ± 0.51 | 10.35 ± 0.01 | 0.0 ± 0.0 | 0.8715 ± 0.0041 | 0.0122 |
| id_test | Static GPT-5.4 (quota-oblivious) | 14.52 ± 0.35 | 65.55 ± 0.66 | 5.81 ± 0.00 | 0.0 ± 0.0 | 0.8568 ± 0.0035 | 0.0059 |
| id_test | Static Priority Fallback | 41.35 ± 0.13 | 0.00 ± 0.00 | 21.99 ± 0.11 | 0.0 ± 0.0 | 0.5940 ± 0.0013 | 0.0182 |
| id_test | Fleet EC (quota-oblivious) | 36.75 ± 2.91 | 18.27 ± 6.38 | 11.90 ± 2.11 | 15.4 ± 9.7 | 0.6366 ± 0.0288 | 0.0058 |
| id_test | Round Robin (quota skip) | 39.31 ± 0.22 | 0.00 ± 0.00 | 14.57 ± 0.14 | 18.0 ± 0.3 | 0.6119 ± 0.0022 | 0.0000 |
| id_test | Fleet Quota-EC (no urgency) | 44.00 ± 0.77 | 0.00 ± 0.00 | 14.57 ± 1.62 | 15.5 ± 9.7 | 0.5649 ± 0.0076 | 0.0103 |
| id_test | **Fleet Quota-EC (Ours)** | 44.16 ± 0.90 | 0.00 ± 0.00 | 15.93 ± 1.81 | 94.5 ± 2.1 | 0.5638 ± 0.0090 | 0.0072 |

```latex
\begin{table}[t]
\centering
\caption{Experiment 2 --- Multi-Subscription Provider Quota Regime (20 paired seeds). Hindsight-normalized 35\% burst envelopes identical for all policies. Cooldown eligibility uses pool budget balances only (zero realized task-cost lookahead).}
\label{tab:crb-exp2-quota}
\begin{tabular}{llrrrrrr}
\toprule
Split & Policy & Eff. Resolve \% & Quota-Blocked \% & Total Eff. Cost USD & Expiring Used \% & Eff. Mean EC & Overrun USD \\
\midrule
ood176 & Static Opus (quota-oblivious) & 20.80 $\pm$ 1.45 & 67.76 $\pm$ 1.56 & 59.67 $\pm$ 0.64 & 0.0 $\pm$ 0.0 & 2.7151 $\pm$ 0.0442 & 0.9841 \\
ood176 & Static GPT-5.4 (quota-oblivious) & 22.98 $\pm$ 1.34 & 64.55 $\pm$ 1.34 & 6.49 $\pm$ 0.05 & 0.0 $\pm$ 0.0 & 2.3474 $\pm$ 0.0400 & 0.1008 \\
ood176 & Static Priority Fallback & 56.48 $\pm$ 1.23 & 0.00 $\pm$ 0.00 & 80.27 $\pm$ 0.84 & 0.0 $\pm$ 0.0 & 1.7618 $\pm$ 0.0379 & 1.8655 \\
ood176 & Fleet EC (quota-oblivious) & 27.36 $\pm$ 2.23 & 51.48 $\pm$ 2.90 & 11.98 $\pm$ 1.78 & 4.0 $\pm$ 2.7 & 2.2473 $\pm$ 0.0664 & 0.0715 \\
ood176 & Round Robin (quota skip) & 41.99 $\pm$ 1.22 & 0.00 $\pm$ 0.00 & 52.29 $\pm$ 2.95 & 16.8 $\pm$ 3.6 & 2.0375 $\pm$ 0.0397 & 0.0000 \\
ood176 & Fleet Quota-EC (no urgency) & 48.01 $\pm$ 2.49 & 0.00 $\pm$ 0.00 & 38.38 $\pm$ 7.51 & 7.7 $\pm$ 4.1 & 1.7778 $\pm$ 0.0569 & 0.3711 \\
ood176 & \textbf{Fleet Quota-EC (Ours)} & 48.98 $\pm$ 1.70 & 0.00 $\pm$ 0.00 & 34.40 $\pm$ 4.88 & 85.9 $\pm$ 11.6 & 1.7261 $\pm$ 0.0451 & 0.1419 \\
id\_test & Static Opus (quota-oblivious) & 13.21 $\pm$ 0.41 & 69.78 $\pm$ 0.51 & 10.35 $\pm$ 0.01 & 0.0 $\pm$ 0.0 & 0.8715 $\pm$ 0.0041 & 0.0122 \\
id\_test & Static GPT-5.4 (quota-oblivious) & 14.52 $\pm$ 0.35 & 65.55 $\pm$ 0.66 & 5.81 $\pm$ 0.00 & 0.0 $\pm$ 0.0 & 0.8568 $\pm$ 0.0035 & 0.0059 \\
id\_test & Static Priority Fallback & 41.35 $\pm$ 0.13 & 0.00 $\pm$ 0.00 & 21.99 $\pm$ 0.11 & 0.0 $\pm$ 0.0 & 0.5940 $\pm$ 0.0013 & 0.0182 \\
id\_test & Fleet EC (quota-oblivious) & 36.75 $\pm$ 2.91 & 18.27 $\pm$ 6.38 & 11.90 $\pm$ 2.11 & 15.4 $\pm$ 9.7 & 0.6366 $\pm$ 0.0288 & 0.0058 \\
id\_test & Round Robin (quota skip) & 39.31 $\pm$ 0.22 & 0.00 $\pm$ 0.00 & 14.57 $\pm$ 0.14 & 18.0 $\pm$ 0.3 & 0.6119 $\pm$ 0.0022 & 0.0000 \\
id\_test & Fleet Quota-EC (no urgency) & 44.00 $\pm$ 0.77 & 0.00 $\pm$ 0.00 & 14.57 $\pm$ 1.62 & 15.5 $\pm$ 9.7 & 0.5649 $\pm$ 0.0076 & 0.0103 \\
id\_test & \textbf{Fleet Quota-EC (Ours)} & 44.16 $\pm$ 0.90 & 0.00 $\pm$ 0.00 & 15.93 $\pm$ 1.81 & 94.5 $\pm$ 2.1 & 0.5638 $\pm$ 0.0090 & 0.0072 \\
\bottomrule
\end{tabular}
\end{table}
```

## Table E3b. Paired Comparisons: Fleet Quota-EC (Full) vs Baselines (20 paired seeds)

Each cell reports the paired per-seed difference `Ours − Baseline` (mean ± 95% CI) and paired two-sided t-test p-value. Positive `Δ Effective Resolve` (percentage points) and negative `Δ Effective Mean EC` favor `Fleet Quota-EC (Full)`. All comparisons use identical task permutations per seed.

| Split | Baseline | Δ Eff. Resolve (pp): Ours - Baseline | p (Resolve) | Δ Eff. Mean EC: Ours - Baseline | p (Mean EC) |
| --- | --- | ---: | ---: | ---: | ---: |
| ood176 | Fleet EC (quota-oblivious) | +21.62 ± 2.48 | 1.7e-13 | -0.5212 ± 0.0682 | 1.8e-12 |
| ood176 | Static GPT-5.4 (quota-oblivious) | +25.99 ± 2.57 | 1.1e-14 | -0.6213 ± 0.0680 | 7.1e-14 |
| ood176 | Round Robin (quota skip) | +6.99 ± 2.17 | 1.9e-06 | -0.3113 ± 0.0605 | 1.6e-09 |
| ood176 | Static Priority Fallback | -7.50 ± 2.12 | 5.2e-07 | -0.0356 ± 0.0515 | 0.1643 |
| ood176 | Fleet Quota-EC (no urgency) | +0.97 ± 2.42 | 0.4145 | -0.0516 ± 0.0624 | 0.0996 |
| id_test | Fleet EC (quota-oblivious) | +7.41 ± 3.24 | 0.0001 | -0.0727 ± 0.0321 | 0.0001 |
| id_test | Static GPT-5.4 (quota-oblivious) | +29.64 ± 0.89 | 2.1e-24 | -0.2930 ± 0.0087 | 2.0e-24 |
| id_test | Round Robin (quota skip) | +4.86 ± 0.98 | 2.7e-09 | -0.0481 ± 0.0097 | 2.8e-09 |
| id_test | Static Priority Fallback | +2.81 ± 0.91 | 3.2e-06 | -0.0302 ± 0.0090 | 1.1e-06 |
| id_test | Fleet Quota-EC (no urgency) | +0.16 ± 1.06 | 0.7594 | -0.0011 ± 0.0107 | 0.8312 |

```latex
\begin{table}[t]
\centering
\caption{Paired comparisons of Fleet Quota-EC (Full) against baselines (20 paired seeds). Deltas are Ours minus Baseline: positive $\Delta$ Effective Resolve and negative $\Delta$ Effective Mean EC favor Ours.}
\label{tab:crb-exp2-paired}
\begin{tabular}{llrrrr}
\toprule
Split & Baseline & $\Delta$ Eff. Resolve (pp): Ours - Baseline & p (Resolve) & $\Delta$ Eff. Mean EC: Ours - Baseline & p (Mean EC) \\
\midrule
ood176 & Fleet EC (quota-oblivious) & +21.62 $\pm$ 2.48 & $1.7\times 10^{-13}$ & -0.5212 $\pm$ 0.0682 & $1.8\times 10^{-12}$ \\
ood176 & Static GPT-5.4 (quota-oblivious) & +25.99 $\pm$ 2.57 & $1.1\times 10^{-14}$ & -0.6213 $\pm$ 0.0680 & $7.1\times 10^{-14}$ \\
ood176 & Round Robin (quota skip) & +6.99 $\pm$ 2.17 & $1.9\times 10^{-6}$ & -0.3113 $\pm$ 0.0605 & $1.6\times 10^{-9}$ \\
ood176 & Static Priority Fallback & -7.50 $\pm$ 2.12 & $5.2\times 10^{-7}$ & -0.0356 $\pm$ 0.0515 & 0.1643 \\
ood176 & Fleet Quota-EC (no urgency) & +0.97 $\pm$ 2.42 & 0.4145 & -0.0516 $\pm$ 0.0624 & 0.0996 \\
id\_test & Fleet EC (quota-oblivious) & +7.41 $\pm$ 3.24 & 0.0001 & -0.0727 $\pm$ 0.0321 & 0.0001 \\
id\_test & Static GPT-5.4 (quota-oblivious) & +29.64 $\pm$ 0.89 & $2.1\times 10^{-24}$ & -0.2930 $\pm$ 0.0087 & $2.0\times 10^{-24}$ \\
id\_test & Round Robin (quota skip) & +4.86 $\pm$ 0.98 & $2.7\times 10^{-9}$ & -0.0481 $\pm$ 0.0097 & $2.8\times 10^{-9}$ \\
id\_test & Static Priority Fallback & +2.81 $\pm$ 0.91 & $3.2\times 10^{-6}$ & -0.0302 $\pm$ 0.0090 & $1.1\times 10^{-6}$ \\
id\_test & Fleet Quota-EC (no urgency) & +0.16 $\pm$ 1.06 & 0.7594 & -0.0011 $\pm$ 0.0107 & 0.8312 \\
\bottomrule
\end{tabular}
\end{table}
```

## Table E4. Quality-Cost Weight Sensitivity (`B` ∈ {0.5, 1.0, 3.0, 10.0} USD, 20 paired seeds)

Both splits evaluated across four bad-outcome weights `B`. Unconstrained streaming regime; online routers re-adapt their objective `cost + (1 - score) * B` to each `B` (hindsight oracle also recomputed per `B`). Mean values across 20 seeds are shown (95% CIs in JSON).

| Split | Policy | Mean EC @ B=0.5 | Mean EC @ B=1.0 | Mean EC @ B=3.0 | Mean EC @ B=10.0 | Regret @ B=0.5 | Regret @ B=3.0 | Regret @ B=10.0 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ood176 | Oracle (hindsight EC) | 0.1769 | 0.3068 | 0.7817 | 2.2592 | 0.00 | 0.00 | 0.00 |
| ood176 | Static Opus 4.6 | 1.2893 | 1.4711 | 2.1983 | 4.7438 | 195.78 | 249.32 | 437.29 |
| ood176 | Static GPT-5.4 | 0.2828 | 0.4617 | 1.1777 | 3.6833 | 18.64 | 69.68 | 250.65 |
| ood176 | Static Cheapest | 0.4089 | 0.8094 | 2.4117 | 8.0197 | 40.84 | 286.88 | 1013.84 |
| ood176 | Round Robin | 0.5872 | 0.8772 | 2.0375 | 6.0982 | 72.22 | 221.00 | 675.67 |
| ood176 | Online EC (Global EB) | 0.3811 | 0.6383 | 1.3726 | 4.2948 | 35.94 | 103.99 | 358.27 |
| ood176 | **Hierarchical EC (Ours)** | 0.3940 | 0.6148 | 1.3338 | 4.2795 | 38.22 | 97.16 | 355.57 |
| id_test | Oracle (hindsight EC) | 0.2017 | 0.4017 | 1.2012 | 3.9995 | 0.00 | 0.00 | 0.00 |
| id_test | Static Opus 4.6 | 0.2925 | 0.5733 | 1.6967 | 5.6284 | 264.90 | 1446.33 | 4754.77 |
| id_test | Static GPT-5.4 | 0.2946 | 0.5835 | 1.7393 | 5.7844 | 271.08 | 1570.71 | 5210.08 |
| id_test | Static Cheapest | 0.3022 | 0.6038 | 1.8104 | 6.0336 | 293.17 | 1778.39 | 5937.45 |
| id_test | Round Robin | 0.3085 | 0.6119 | 1.8258 | 6.0743 | 311.49 | 1823.17 | 6056.30 |
| id_test | Online EC (Global EB) | 0.2987 | 0.5890 | 1.7682 | 5.8257 | 282.92 | 1655.08 | 5330.68 |
| id_test | **Hierarchical EC (Ours)** | 0.2799 | 0.5564 | 1.6269 | 5.3711 | 228.24 | 1242.69 | 4003.54 |

```latex
\begin{table}[t]
\centering
\caption{Sensitivity of Mean Expected Cost and Cumulative Regret to the bad-outcome weight B on CodeRouterBench.}
\label{tab:crb-b-sensitivity}
\begin{tabular}{llrrrrrrr}
\toprule
Split & Policy & Mean EC @ B=0.5 & Mean EC @ B=1.0 & Mean EC @ B=3.0 & Mean EC @ B=10.0 & Regret @ B=0.5 & Regret @ B=3.0 & Regret @ B=10.0 \\
\midrule
ood176 & Oracle (hindsight EC) & 0.1769 & 0.3068 & 0.7817 & 2.2592 & 0.00 & 0.00 & 0.00 \\
ood176 & Static Opus 4.6 & 1.2893 & 1.4711 & 2.1983 & 4.7438 & 195.78 & 249.32 & 437.29 \\
ood176 & Static GPT-5.4 & 0.2828 & 0.4617 & 1.1777 & 3.6833 & 18.64 & 69.68 & 250.65 \\
ood176 & Static Cheapest & 0.4089 & 0.8094 & 2.4117 & 8.0197 & 40.84 & 286.88 & 1013.84 \\
ood176 & Round Robin & 0.5872 & 0.8772 & 2.0375 & 6.0982 & 72.22 & 221.00 & 675.67 \\
ood176 & Online EC (Global EB) & 0.3811 & 0.6383 & 1.3726 & 4.2948 & 35.94 & 103.99 & 358.27 \\
ood176 & \textbf{Hierarchical EC (Ours)} & 0.3940 & 0.6148 & 1.3338 & 4.2795 & 38.22 & 97.16 & 355.57 \\
id\_test & Oracle (hindsight EC) & 0.2017 & 0.4017 & 1.2012 & 3.9995 & 0.00 & 0.00 & 0.00 \\
id\_test & Static Opus 4.6 & 0.2925 & 0.5733 & 1.6967 & 5.6284 & 264.90 & 1446.33 & 4754.77 \\
id\_test & Static GPT-5.4 & 0.2946 & 0.5835 & 1.7393 & 5.7844 & 271.08 & 1570.71 & 5210.08 \\
id\_test & Static Cheapest & 0.3022 & 0.6038 & 1.8104 & 6.0336 & 293.17 & 1778.39 & 5937.45 \\
id\_test & Round Robin & 0.3085 & 0.6119 & 1.8258 & 6.0743 & 311.49 & 1823.17 & 6056.30 \\
id\_test & Online EC (Global EB) & 0.2987 & 0.5890 & 1.7682 & 5.8257 & 282.92 & 1655.08 & 5330.68 \\
id\_test & \textbf{Hierarchical EC (Ours)} & 0.2799 & 0.5564 & 1.6269 & 5.3711 & 228.24 & 1242.69 & 4003.54 \\
\bottomrule
\end{tabular}
% Columns 1-4: Mean EC at B=0.5, 1.0, 3.0, 10.0. Columns 5-7: Cumulative Regret (USD) at B=0.5, 3.0, 10.0.
\end{table}
```

