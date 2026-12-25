# Supplementary Tables

All values are generated programmatically from `data/anonymized_summary.json`, `data/anonymized_runs.jsonl`, and `data/sim_results.json` by `scripts/generate_figures.py`. No table entry is typed by hand.

Sources cross-check: delegated runs in summary = 719; rows in runs file = 719; run-derived rescued total = 41; run-derived dynamic-mode runs = 296.

## Table 1. Deployment dataset and multi-provider CLI history

Delegated deployment window 2026-12-09 to 2026-12-21 (719 delegated runs across 8 pools; 581 priced runs totalling $346.22 API-equivalent). Cache telemetry covers 579 runs with median warm-cache hit 91.7% (P25 84.2%, P75 96.1%). The multi-provider CLI history below totals 58,041 turns and 10.56 B tokens (10,562.6 M) at $3,344.47 API-equivalent.

| Provider | Turns | Tokens (M) | Tokens (B) | API-eq USD |
|---|---:|---:|---:|---:|
| agy | 19,195 | 6,365.0 | 6.365 | $1,799.21 |
| agy-3p | 1,056 | 197.0 | 0.197 | $86.19 |
| claude | 5,232 | 745.2 | 0.745 | $626.66 |
| colab | 252 | 17.0 | 0.017 | $0.00 |
| gpt | 17,300 | 1,698.7 | 1.699 | $488.35 |
| grok | 1,105 | 146.5 | 0.147 | $138.77 |
| kimi | 8,691 | 1,022.1 | 1.022 | $148.57 |
| mtplx | 3,143 | 142.3 | 0.142 | $0.00 |
| muse | 2,067 | 228.6 | 0.229 | $56.73 |
| **Grand total** | **58,041** | **10,562.6** | **10.563** | **$3,344.47** |

```latex
\begin{table}[t]
\centering
\caption{Deployment dataset and multi-provider CLI history. Delegated runs: 719; CLI history: 58,041 turns, 10.56 B tokens.}
\label{tab:dataset}
\begin{tabular}{lrrrr}
\toprule
Provider & Turns & Tokens (M) & Tokens (B) & API-eq USD \\
\midrule
agy & 19,195 & 6,365.0 & 6.365 & 1,799.21 \\
agy-3p & 1,056 & 197.0 & 0.197 & 86.19 \\
claude & 5,232 & 745.2 & 0.745 & 626.66 \\
colab & 252 & 17.0 & 0.017 & 0.00 \\
gpt & 17,300 & 1,698.7 & 1.699 & 488.35 \\
grok & 1,105 & 146.5 & 0.147 & 138.77 \\
kimi & 8,691 & 1,022.1 & 1.022 & 148.57 \\
mtplx & 3,143 & 142.3 & 0.142 & 0.00 \\
muse & 2,067 & 228.6 & 0.229 & 56.73 \\
\midrule
Grand total & 58,041 & 10,562.6 & 10.563 & 3,344.47 \\
\bottomrule
\end{tabular}
\end{table}
```

## Table 2. Activity-aware dynamic timeout cutover

Cutover on 2026-12-18. Timeout rate fell from 20.4% (113/553) before the cutover to 1.2% (2/166) after it, a 17.0× reduction (two_proportion_z_two_sided: z = 5.928, p = 3.1e-9). Rescued runs are dynamic-mode runs that crossed the base timeout yet finished ok (total 41; run-file derivation agrees with the daily ledger).

| Period | n | Timeouts | Timeout rate | Rescued by extension |
|---|---:|---:|---:|---:|
| Pre-cutover (< 2026-12-18) | 553 | 113 | 20.43% | 28 |
| Post-cutover (≥ 2026-12-18) | 166 | 2 | 1.20% | 13 |
| **Contrast** | — | — | **16.96× reduction; z = 5.928; p = 3.1e-9** | **Total rescued = 41** |

```latex
\begin{table}[t]
\centering
\caption{Pre vs.\ post activity-aware dynamic timeout cutover (2026-12-18). Test: two\_proportion\_z\_two\_sided; $z = 5.928$, $p = 3.1e-9$; reduction 16.96$\times$.}
\label{tab:cutover}
\begin{tabular}{lrrrr}
\toprule
Period & $n$ & Timeouts & Timeout rate & Rescued \\
\midrule
Pre-cutover & 553 & 113 & 20.43\% & 28 \\
Post-cutover & 166 & 2 & 1.20\% & 13 \\
\bottomrule
\end{tabular}
\end{table}
```

## Table 3. Per-pool telemetry profile

Ok% and timeout% use each pool's delegated run count as denominator. Warm-cache columns report the median with the P25–P75 interval. Duration columns are wall-clock seconds; TTFT is the per-pool median.

| Pool | n | Ok% | Timeout% | Warm cache median [P25, P75] (%) | Median dur. (s) | P90 dur. (s) | Median TTFT | API-eq USD |
|---|---:|---:|---:|---|---:|---:|---|---:|
| gpt-pi | 238 | 83.6% | 13.4% | 88.0 [82.5, 95.2] (cache n=198) | 135 | 390 | 171.5 ms | $68.63 |
| kimi | 160 | 70.6% | 19.4% | 94.3 [88.8, 97.6] (cache n=110) | 180 | 506 | 173.0 ms | $41.33 |
| claude | 155 | 71.6% | 20.0% | 92.5 [84.8, 96.2] (cache n=135) | 120 | 359 | 2.8 s | $125.10 |
| muse | 52 | 69.2% | 19.2% | 94.4 [93.1, 96.2] (cache n=28) | 182 | 362 | 7.9 s | $31.04 |
| agy-3p | 45 | 82.2% | 15.6% | 89.7 [84.7, 94.5] (cache n=45) | 114 | 421 | 83.1 s | $33.84 |
| gpt-omp | 35 | 88.6% | 2.9% | 89.1 [83.7, 96.2] (cache n=32) | 169 | 423 | 258.5 ms | $12.84 |
| pi-ultra | 30 | 86.7% | 3.3% | 91.0 [85.8, 95.6] (cache n=27) | 213 | 415 | 173.5 ms | $28.08 |
| agy | 4 | 50.0% | 50.0% | 77.0 [73.3, 80.9] (cache n=4) | 371 | 506 | 222.1 s | $5.38 |

```latex
\begin{table}[t]
\centering
\caption{Per-pool telemetry profile.}
\label{tab:pools}
\begin{tabular}{lrrrrrrrr}
\toprule
Pool & $n$ & Ok\% & Timeout\% & Cache med.\ [P25, P75] (\%) & Med.\ dur.\ (s) & P90 dur.\ (s) & Med.\ TTFT & API-eq USD \\
\midrule
gpt-pi & 238 & 83.6 & 13.4 & 88.0 [82.5, 95.2] & 135 & 390 & 171.5 ms & 68.63 \\
kimi & 160 & 70.6 & 19.4 & 94.3 [88.8, 97.6] & 180 & 506 & 173.0 ms & 41.33 \\
claude & 155 & 71.6 & 20.0 & 92.5 [84.8, 96.2] & 120 & 359 & 2.8 s & 125.10 \\
muse & 52 & 69.2 & 19.2 & 94.4 [93.1, 96.2] & 182 & 362 & 7.9 s & 31.04 \\
agy-3p & 45 & 82.2 & 15.6 & 89.7 [84.7, 94.5] & 114 & 421 & 83.1 s & 33.84 \\
gpt-omp & 35 & 88.6 & 2.9 & 89.1 [83.7, 96.2] & 169 & 423 & 258.5 ms & 12.84 \\
pi-ultra & 30 & 86.7 & 3.3 & 91.0 [85.8, 95.6] & 213 & 415 & 173.5 ms & 28.08 \\
agy & 4 & 50.0 & 50.0 & 77.0 [73.3, 80.9] & 371 & 506 & 222.1 s & 5.38 \\
\bottomrule
\end{tabular}
\end{table}
```

## Table 4. fleet-sim policy ablations

Discrete-event simulation calibrated on the delegated traces (500 tasks per seed, 20 seeds, 216 h horizon). Entries are mean ± 95% CI across seeds. Paired deltas compare each policy with AGY Fleet (full) on the same seeds (paired t-test on per-seed differences).

| Policy | Timeout mode | Utility v2 (mean ± 95% CI) | Completion % (<=2R) (mean ± 95% CI) | Active kills % (mean ± 95% CI) | Paired ΔUtility vs full (mean ± 95% CI) | Paired p (Utility) |
|---|---|---:|---:|---:|---:|---:|
| API-price greedy (`api_price_greedy`) | fixed_300 | 60.51 ± 1.38 | 56.55 ± 1.63 | 42.42 ± 1.14 | -11.43 ± 0.88 | 6.8e-144 |
| Round-robin (fixed) (`round_robin_fixed`) | fixed_300 | 47.16 ± 1.85 | 43.43 ± 2.06 | 33.96 ± 1.33 | -24.78 ± 1.28 | 3.6e-316 |
| Static best pool (`static_best_pool`) | fixed_300 | 16.79 ± 0.75 | 16.34 ± 0.80 | 13.32 ± 0.75 | -55.16 ± 1.30 | 0 |
| Quota-aware (fixed tmo) (`quota_fixed_tmo`) | fixed_300 | 49.95 ± 1.75 | 46.00 ± 1.97 | 35.16 ± 1.32 | -22.00 ± 1.28 | 4.6e-248 |
| Fleet, no cache affinity (`fleet_no_cache_affinity`) | dynamic_300_900 | 59.86 ± 1.85 | 58.48 ± 1.96 | 2.98 ± 0.39 | -12.08 ± 1.06 | 1.9e-111 |
| AGY Fleet (full) (`agy_fleet_full`) | dynamic_300_900 | 71.94 ± 1.30 | 70.73 ± 1.56 | 3.71 ± 0.51 | — (reference) | — |

Review and censoring audit (for cross-reference with Figure 2): cross-family overclaim 22.6% (14/62); Manski FPCR bounds lower 26.92%, observed 33.33%, upper 46.15% (delivered 26, eligible 21, missing 5); missing_r1_verdict_n = 5, unclosed_rate = 3.45%.

```latex
\begin{table}[t]
\centering
\caption{fleet-sim policy ablations (mean $\pm$ 95\% CI across 20 seeds; paired $\Delta$ vs.\ full fleet).}
\label{tab:ablations}
\begin{tabular}{llrrrrr}
\toprule
Policy & Timeout mode & Utility v2 & Completion \% ($<=$2R) & Active kills \% & Paired $\Delta$Utility & Paired $p$ \\
\midrule
API-price greedy & fixed\_300 & 60.51 \pm 1.38 & 56.55 \pm 1.63 & 42.42 \pm 1.14 & -11.43 \pm 0.88 & 6.8e-144 \\
Round-robin (fixed) & fixed\_300 & 47.16 \pm 1.85 & 43.43 \pm 2.06 & 33.96 \pm 1.33 & -24.78 \pm 1.28 & 3.6e-316 \\
Static best pool & fixed\_300 & 16.79 \pm 0.75 & 16.34 \pm 0.80 & 13.32 \pm 0.75 & -55.16 \pm 1.30 & 0 \\
Quota-aware (fixed tmo) & fixed\_300 & 49.95 \pm 1.75 & 46.00 \pm 1.97 & 35.16 \pm 1.32 & -22.00 \pm 1.28 & 4.6e-248 \\
Fleet, no cache affinity & dynamic\_300\_900 & 59.86 \pm 1.85 & 58.48 \pm 1.96 & 2.98 \pm 0.39 & -12.08 \pm 1.06 & 1.9e-111 \\
AGY Fleet (full) & dynamic\_300\_900 & 71.94 \pm 1.30 & 70.73 \pm 1.56 & 3.71 \pm 0.51 & --- (reference) & --- \\
\bottomrule
\end{tabular}
\end{table}
```

