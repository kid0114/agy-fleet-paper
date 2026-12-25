# YieldFleet: Rolling-Window Anti-Spoilage Dynamic Routing & Execution Survival Control for Multi-Subscription Coding Agents

**Technical Report v1** · YieldFleet (Antigravity plugin: `agy-fleet`, CLI: `yf`)

**Artifacts and provenance.** All empirical values in this report are drawn from committed machine-generated tables and result artifacts: `paper/tables.md`, `paper/tables_external.md`, `data/anonymized_summary.json`, `data/sim_results.json`, and `data/coderouterbench_results.json`. All live-routing formulas are stated from `scripts/agent-routing.py` in the YieldFleet plugin (`agy-fleet`) (`_runtime_evidence`, `_survival`, `_runtime_budget`, `_evidence`, `_pool_overlay`, `_base_cost`, and `_score`). Figures are referenced relative to this file (`../figures/`). Reproduction commands and offline verification procedures are given in Section 8.

---

## Abstract

Coding agents run on flat-rate subscriptions with rolling 5-hour burst limits and expiring 7-day quotas, a regime that differs from pay-per-token API routing. Prior LLM routing assumes metered prices, leaving a gap: spoilage of expiring weekly capacity, cooldown cliffs, and active-run timeout kills go unaddressed. We present YieldFleet, a multi-subscription routing and execution-control layer. It combines a right-censored Gamma–Exponential timeout model, shadow pricing $\lambda_{\text{pool}}$, risk-adjusted Expected Cost (EC) scoring, and activity-aware timeout renewal. Layer 1 covers 719 production runs across 8 pools (2026-12-09 to 2026-12-21) and 58,041 CLI turns (10.56B tokens; \$3,344.47 API-equivalent). Activity-aware cutover cut timeouts from 20.43% (113/553) to 1.20% (2/166), a 16.96× reduction ($z = 5.928$, $p = 3.1\times10^{-9}$) rescuing 41 runs. Cross-family review found a 22.6% overclaim rate (14/62); Manski first-pass bounds are $[26.92\%, 46.15\%]$. In Layer 1b (`fleet-sim`, 20 seeds, 500 tasks, 216 h), YieldFleet achieves Utility v2 $71.94 \pm 1.30$ with 3.71% active kills, versus $60.51$ and 42.42% for API-price greedy routing ($\Delta\text{Utility} = -11.43$, $p = 6.8\times10^{-144}$). Layer 2 replays 3,095 public `CodeRouterBench` tasks at zero API cost: on `id_test`, Hierarchical EC attains 44.87% pass at Mean EC $\$0.5564$, and under 6-pool quota stress Fleet Quota-EC beats static priority fallback on resolve (+2.81 pp) and Mean EC, lifting expiring-surplus utilization from 7.7% to 85.9% (`ood176`) and 15.5% to 94.5% (`id_test`). The three layers provide complementary evidence, and we report negative results explicitly: static-model hindsight dominates on `ood176`, static priority fallback resolves more there at 2.33× cost, and surplus-urgency gains are non-significant.

**Keywords:** LLM routing; coding agents; subscription economics; rolling-window quota control; anti-spoilage scheduling; survival analysis; right-censoring; empirical Bayes; KV-cache locality; LLM-as-a-judge overclaiming.

---

## 1. Introduction and Motivation

### 1.1 Subscription Economics Versus Pay-Per-Token API Routing

Most LLM routing formulations treat candidate models as stateless, pay-per-token services: a request routed to model $m$ incurs a monetary charge $c(t, m)$, and the router's objective is to trade off that marginal dollar charge against a quality estimate $\hat{p}(t, m)$. Public benchmarks and cost-aware routers, including `CodeRouterBench` and ACRouter, formalize the objective largely as $\text{EC}(t, m) = \text{cost\_usd}(t, m) + (1 - \text{score}(t, m)) \cdot B$ over model API prices.

Individual and small-team power users of coding agents frequently do not operate under these economics. Instead, they hold a portfolio of flat monthly subscriptions (plus occasional credit packs and shared-account aliases) accessed through heterogeneous CLI harnesses. In the deployment studied here, traffic is spread across **8 subscription-backed pools** drawn from multiple model families (Claude, GPT, Kimi, GLM/Zhipu, Muse, and third-party Gemini-routed pools). Each pool's effective marginal cost is governed by a hierarchy of time-decaying constraints:

1. **Rolling 5-hour burst windows.** Burst usage depletes a 5-hour quota envelope; hitting the cap (or an explicit conserve guard) triggers `COOLDOWN` or `CONSERVE` states lasting hours, during which tasks are blocked or must fail over to other pools.
2. **Expiring 7-day weekly quotas.** Weekly allowance not consumed by reset has zero salvage value. The marginal "cost" of consuming weekly quota on an under-utilized pool is not constant: it falls as a fraction of normal price when reset approaches and surplus is projected to expire, while rising sharply when 5-hour headroom tightens.
3. **Expiring credit packs and announced resets.** Provider reset credits and announced extra-reset windows create finite-horizon opportunities to consume capacity before forfeiture, provided 5-hour burst limits are respected.
4. **Zero per-call cash marginality for subscriptions, non-zero cash marginality for API keys.** A purely API-price router cannot distinguish a $0.20 API-key call from a subscription call whose dollar price is already sunk but whose quota token is scarce or expiring.

Under these conditions, minimizing nominal per-token API-equivalent price can be actively harmful: a "free" subscription pool that is near its 5-hour cap triggers cooldown stalls, while hoarding weekly allowance causes spoilage at reset. Conversely, blindly burning a pool without burst awareness slams into the 5-hour cliff.

YieldFleet frames this objective as **perishable-capacity yield management**: convert authorized subscription capacity into useful completed work before expiry without exhausting burst headroom. Its **dynamic marginal-utility alignment** monitors empirical quality, latency, cache reuse, and quota consumption along the quality–latency–quota Pareto frontier, distinguishing gains from heavier models or deeper thinking from diminishing returns where lighter, faster, or expiring pools suffice, conserving scarce higher-tier capacity. Real-time run-state synchronization supports online per-role ranking without manual static model assignment, while workflow-combination monitoring surfaces task-specific multi-agent advantages through cross-family review rather than joint pair scoring in v1 (Sections 3.6 and 7.2(2)).

### 1.2 Four Failure Modes Observed in Production

Our production telemetry and ledger audits surfaced four concrete failure modes that motivate the design:

**(a) Fixed-timeout killing of active reasoning runs.** Pre-cutover delegated runs exhibited a **20.43% timeout rate** (113/553 before 2026-12-18). Classified timeout exits were dominated by active work states rather than silent stalls: pre-cutover ledger classification recorded 75 active-classified timeouts (`timeout_generating`, `timeout_working`, `timeout_in_tool`), 0 stall-classified timeouts, and 38 unclassified timeouts. A fixed 300 s wall cap kills multi-step agent loops that are still emitting tokens or executing tools.

**(b) Subscription quota spoilage versus 5-hour cooldown cliffs.** Static single-pool pinning exhausts a pool's weekly quota early or hits its 5-hour burst cap while leaving weekly capacity idle. In `fleet-sim`, pinning to a single best pool (`static_best_pool`) produces an **81.28% quota-stall rate** and only 16.34% task completion despite the highest effective KV-cache hit rate among baselines (55.61%). Meanwhile, naive burning can waste 5-hour burst headroom and strand pools in cooldown.

**(c) Cold KV-cache prefill penalties when switching pools blindly.** Delegated runs that stay on a warm pool/prefix exhibit a **median warm-cache hit rate of 91.7%** (P25 84.2%, P75 96.1%, $n = 579$ runs). Switching pools or sessions cold drops cache hits toward the 0.15 cold-start prior used in calibration, forcing large context prefills (median internal step count 10.0 per run; per-turn context mean 93,324.6 tokens) that consume both latency and subscription token quota. Blindly chasing nominal price or round-robin order destroys this locality.

**(d) Single-model / public-test-only overclaiming.** When an orchestrator declares its own delegated coding output "clean" based on local or public-test checks without independent cross-family review, self-assessment is systematically optimistic. In our production ledger, among 62 runs claimed clean by the orchestrator and subsequently reviewed by a cross-family reviewer, **14 were downgraded (22.6% overclaim rate)**. More broadly, across 84 workflows with paired orchestrator and reviewer verdicts, verdicts disagreed in 21 cases (25.0%). Relying on self-claims or public-test-only pass signals therefore misprices candidate quality.

### 1.3 Contributions and Three-Layer Evaluation Evidence

This report synthesizes the YieldFleet design and its complete evaluation stack:

- **Formal system model (Section 3).** Exact mathematical specification of the live router's right-censored Gamma–Exponential / Lomax survival estimator, factored Empirical-Bayes $\hat{p}_{\text{clean}} = \hat{p}_{\text{exec}} \cdot \hat{p}_{\text{art}}$ decomposition, rolling-window shadow-price multiplier $\lambda_{\text{pool}}$ with surplus-magnitude urgency, disjoint-mass EC objective and auxiliary deadline-aware Loss comparator, activity-aware timeout renewal, and bounded two-round cross-family audit protocol.
- **Layer 1: Production telemetry (Section 4).** 719 delegated runs across 8 pools over the observed window 2026-12-09 to 2026-12-21, complemented by **58,041 multi-provider CLI turns** (10.56B tokens; $3,344.47 API-equivalent). Includes the pre/post dynamic-timeout cutover study, cross-family overclaim adjudication, Manski bounds on first-pass completion rate under missing verdicts, and per-pool cache/TTFT/duration distributions.
- **Layer 1b: Trace-calibrated discrete-event simulation (Section 5).** `fleet-sim` calibrated on 715 active-pool traces (719 total traces minus 4 from pool `agy` with $n < 10$), running 20 paired seeds × 500 tasks over a 216 h horizon (48 h burn-in + 168 h measured week). Evaluates six routing policies, a fixed-timeout sweep from 120 s to 900 s, a workload-pressure sweep (0.6×–1.5×), and a paired surplus-urgency ablation.
- **Layer 2: Zero-API-cost public benchmark validation (Section 6).** Replay of 3,095 public `CodeRouterBench` tasks (`id_test` $N = 2{,}919$, `ood176` $N = 176$) across 20 paired task-order permutations, both under unconstrained pay-per-token streaming and under a 6-provider-pool quota stress test with zero realized-cost lookahead and an expiring surplus tranche.

Table 1.1 summarizes what each layer measures and what it cannot establish.

**Table 1.1. Evidence layers, scope, and inferential boundaries.**

| Layer | Data / workload | Scale | Primary quantities measured | Principal limitation |
|---|---|---|---|---|
| Layer 1 (production) | Delegated run ledger + CLI usage logs | 719 runs (8 pools); 58,041 CLI turns; 10,562.6 M tokens | Timeout rates, rescued runs, overclaim rates, FPCR bounds, warm-cache hit %, TTFT, wall duration | Single operator; non-randomized cutover; partial artifact rating |
| Layer 1b (`fleet-sim`) | Discrete-event replay calibrated on 715 active-pool traces | 20 seeds × 500 tasks; 216 h (48 h burn-in + 168 h measured) | Utility v2, ≤2-round completion %, active kill %, quota stall %, cache hit %, surplus utilization | Calibrated parametric/survival assumptions; simplified activity-renewal heartbeat model |
| Layer 2 (`CodeRouterBench`) | Public `Lance1573/CodeRouterBench` long CSVs | `id_test` $N = 2{,}919$; `ood176` $N = 176$; 20 permutations | Pass/resolve %, dollar cost, Mean EC, cumulative regret, quota-block %, surplus utilization | Fixed task pool (permutation-only CIs); hindsight-normalized stress envelopes; no multi-step runtime survival or KV sessions |

---

## 2. Related Work and Positioning

### 2.1 Coding-Model Routing and Routing Benchmarks

**CodeRouterBench / ACRouter (arXiv:2606.22902).** *Agent-as-a-Router: Agentic Model Routing for Coding Tasks* introduces ACRouter, combining an Orchestrator, Verifier, and Memory in a Context-Action-Feedback loop, and releases CodeRouterBench. The public release used here provides per-model `cost_usd` and correctness/score records across single-turn and agentic coding workloads (`id_test` and `ood176`). We replay that outcome/cost matrix as our Layer 2 external testbed (zero API calls), not as a reproduction of ACRouter's agentic loop. YieldFleet complements feedback-driven model selection with subscription 5-hour/7-day rolling balances, session stickiness, and per-run timeout survival, which are absent from the replay columns. Layer 2 tests our online hierarchical quality/cost estimator and simulated quota allocation; production and `fleet-sim` supply the subscription/runtime evidence.

**CodeRouteBench (arXiv:2612.10245).** *CodeRouteBench: A Quality-Constrained Benchmark for Cost-Optimal Model Routing in Coding Assistants* tests lowest-cost substitutability on 2,000 semantics-preserving enterprise coding requests. Its quality-constrained substitution question complements YieldFleet's dynamic marginal-utility alignment: capability must suit the task, but an expiring subscription pool's opportunity cost also changes with rolling headroom and reset time. We do not evaluate on CodeRouteBench here.

**AgentRouter (arXiv:2609.22951).** *AgentRouter: Heterogeneous Model Routing for Cost-Optimal Multi-Step Agentic Workflows* uses a lightweight 12M-parameter classifier for step-level heterogeneous routing over multi-step trajectories. Unlike a static per-query selector, it explicitly addresses within-workflow model choice; YieldFleet adds a complementary pool-level economic and execution-control layer, pricing expiring capacity and censored timeout risk while bounding cross-family review. Our evaluations do not constitute a head-to-head test of its classifier.

**RouterWorld (arXiv:2610.26511).** *RouterWorld: Scaling Conversational AI with Latency-Aware LLM Routing* benchmarks conversational/agentic routing for quality–latency trade-offs under partial observability. YieldFleet shares the need to route with incomplete information but emphasizes rolling subscription shadow prices and execution survival rather than conversational quality–latency evaluation. RouterWorld is a complementary evaluation setting, not a benchmark replayed in this report.

**ShadowPrefill (arXiv:2611.13176).** *ShadowPrefill: Keeping Your Next Model Warm for Per-Step Model Routing in Agentic LLM Serving* uses serving-layer speculative prefill, spending idle capacity and SLO slack to keep unchosen candidate models warm during per-step switching. YieldFleet instead preserves warm KV-cache affinity through pool/session stickiness across externally served CLI backends; it does not control server-side speculative prefill. The mechanisms are complementary at different layers (see Section 2.2), not equivalent cache implementations.

### 2.2 Prefill-Aware Routing and GUI Worktree Orchestrators

**ShadowPrefill (arXiv:2611.13176).** ShadowPrefill targets the systems side of inference serving: mitigating prefill overhead and KV-cache disruption when scheduling or routing LLM requests. Our warm-cache affinity goal is aligned with the recognition that prefix reuse dominates serving efficiency for iterative coding loops, but YieldFleet operates at the *subscription-pool orchestration* layer (outside the model server, across separate provider accounts and CLI backends) where cache warmth is a function of pool stickiness and session reuse rather than a centrally managed KV block pool.

**Multi-agent CLI and GUI worktree orchestrators (omp, T3 Code, Orca).** The `omp` CLI harness and T3 Code/Orca worktree GUIs support parallel coding workflows; GUIs emphasize isolation, diff review, and human dispatch. Operators typically configure or assign models per role/session in `omp` and T3 Code and, largely, Orca. YieldFleet complements this workflow with real-time synchronization of worker states, heartbeats, observation-only native Antigravity telemetry, and 5h/7d headroom into a shared local ledger/dashboard, updating empirical-Bayes per-role rankings under rolling shadow prices without manual pinning or hand-switching. Marginal-utility monitoring exposes diminishing returns to conserve higher-tier usage; `Pareto`/`Combos` surface task-specific workflow combinations and review outcomes, not joint closed-form pair optimization inside live `_score` (Sections 3.6 and 7.2(2)).

### 2.3 Capability Comparison Matrix

Table 2.1 compares the capability dimensions required for multi-subscription anti-spoilage routing. Ratings reflect the problem formulation emphasized by each system or benchmark family (✓ = explicit native mechanism; ◐ = partial / simulated or implicit mechanism; — = outside formulation).

**Table 2.1. Capability positioning across routing benchmarks, routing systems, cache-aware serving work, and worktree GUIs.**

| System / literature family | Multi-subscription 5h + 7d rolling windows | Expiring-surplus anti-spoilage pricing | Right-censored dynamic timeout survival | Warm KV-cache pool affinity | Cross-family overclaim verification |
|---|:---:|:---:|:---:|:---:|:---:|
| CodeRouterBench / ACRouter (arXiv:2606.22902) | — (Layer 2 adds simulated stress envelopes) | — (Layer 2 tests urgency discount on simulated tranche) | — | — | — (dataset-reported score) |
| CodeRouteBench (arXiv:2612.10245) | — | — | — | — | ◐ (task-outcome evaluation, not cross-family audit loop) |
| AgentRouter (arXiv:2609.22951) | — | — | ◐ (agent execution termination, not censored survival pricing) | — | ◐ (agentic verification components, not paired cross-family audit circuit breaker) |
| RouterWorld (arXiv:2610.26511) | — | — | ◐ (multi-agent environment rollouts) | — | ◐ (environment feedback) |
| ShadowPrefill (arXiv:2611.13176) | — | — | — | ✓ (serving-layer KV/prefill awareness; not cross-pool affinity) | — |
| GUI worktree orchestrators (T3 Code, Orca) | — | — | — (manual/configured session timeouts) | ◐ (workspace continuity, not routed KV stickiness) | ◐ (human diff review, not automated cross-family audit rounds) |
| **YieldFleet (this work)** | **✓** (5h burst, 7d weekly, credit & reset horizons; Layer 2 adds 35% envelope proxy) | **✓** (`surplus_urgency` shadow-price discount + reset/credit horizons) | **✓** (Gamma–Exponential on censored exposure + Lomax $S(t)$ + activity renewal) | **✓** (pool/session stickiness + trace-simulated warm hit & cold prefill) | **✓** (cross-family reviewer, 22.6% measured overclaim, 2-round circuit breaker) |

**Gap derivation.** Prior routing systems and benchmarks agree that selecting among heterogeneous models reduces metered cost or serving latency. They operate on stateless per-token prices or on server-side KV pools, and none models an operator's rolling 5-hour/7-day quotas, spoilage of expiring surplus, right-censored CLI timeouts, or cross-family overclaim loops (Table 2.1). The unresolved gap is routing under perishable, window-constrained subscription capacity with execution-survival risk. This paper addresses that gap, and the formal system model in Section 3 specifies each missing mechanism.

---

## 3. System Design and Mathematical Formulation

### 3.1 Architecture, Roles, and Pool State Model

YieldFleet sits between an orchestrator (or human developer) and a fleet of CLI harness pools spanning multiple model families. A routing decision proceeds in five stages:

1. **Candidate filtering and hard gates.** Exclude pools in `COOLDOWN` (propagated across shared-account aliases and shared billing parents), pools excluded by explicit deny/focus rules, pools lacking required capabilities (`write`, `readonly_verified`, `no_tools_ok`, etc.), and pools failing minimum-tier or role constraints. Pool state is overlaid across the pool's own record, its primary `shared_account_with` account, and `shared_aliases` so that one account's cooldown or burst guard is not bypassed through an alias.
2. **Telemetry and evidence update.** For each surviving candidate, compute the right-censored duration model (Section 3.2), factored quality estimate $p_{\text{clean}}$ (Section 3.3), and pool shadow-price multiplier $\lambda_{\text{pool}}$ (Section 3.4).
3. **Objective scoring.** Score candidates with the primary Expected Cost engine (`live_engine: "expected_cost"` in default policy configuration) or the auxiliary deadline-aware `Loss` comparator (Section 3.5).
4. **Activity-aware execution supervision.** Run the selected worker under activity-aware dynamic timeout renewal when enabled, classifying terminal exits so active clips become right-censored observations rather than completed failures (Section 3.6).
5. **Cross-family verification and convergence control.** Route review to a cross-family reviewer and cap audit-fix loops with a two-round circuit breaker (Section 3.6).

The five built-in roles parameterize deadlines $D_r$, per-minute wait costs $w_r$, bad-outcome damage $B_r$ (`bad_outcome_usd`), and minimum model tier $\text{tier}_r^{\min}$, shown in Table 3.1.

**Table 3.1. Built-in role economics and timeout parameters from `agent-routing.py` (`ROLES`).**

| Role | Mode | Min tier | Deadline $D_r$ (s) | Wait cost $w_r$ (USD/min) | Bad-outcome cost $B_r$ (USD) |
|---|---|---:|---:|---:|---:|
| `scout` | read-only | 1 | 45 | 0.18 | $0.35 |
| `fast-task` | write | 1 | 90 | 0.10 | $1.00 |
| `project-coding` | write | 2 | 300 | 0.06 | $3.00 |
| `review` | read-only | 3 | 240 | 0.05 | $2.50 |
| `advisor` | no-tools | 3 | 120 | 0.08 | $1.50 |

Custom roles inherit or override these fields (`wait_usd_per_min` default 0.25, `bad_outcome_usd` default 2.0, deadline bounded to $10 \le D_r \le 3600$ s). Tier-based prior clean probabilities are $\text{TIER\_PRIORS} = \{1: 0.72,\; 2: 0.82,\; 3: 0.90,\; 4: 0.95\}$. The Empirical-Bayes prior concentration constant throughout the router is $K_0 = 6$.

### 3.2 Right-Censored Duration and Lomax Survival Model

Long-running agent tasks frequently terminate due to an external timeout clip while still actively generating or working. Treating those runs as completed short runs biases duration estimates downward and makes the router over-confident in tight timeouts. Conversely, ignoring them discards exposure information.

**Observation partition.** From non-observation-only runs, rows still in a `running` state are excluded from completed evidence and counted separately (`in_flight_n`). `_runtime_evidence` classifies remaining rows into:

- **Completed durations** $\mathcal{C}$: runs that did not exit via a `timeout*` class and whose exit kind is not running/neutral. Elapsed time $T_i$ is taken from `timing.execution_elapsed_s` (falling back to `duration_s`).
- **Right-censored active clips** $\mathcal{M}$: runs with `exit_class` in `{'timeout_working', 'timeout_generating', 'timeout_in_tool'}` (active clips). A run with positive `timing.censor_elapsed_s` contributes pre-teardown censoring time $C_j$ to exposure; an active clip missing a positive censor elapsed is counted in `missing_censor_n` and excluded from exposure rather than imputed.

With prior weight $k = \text{config['prior\_weight']} = K_0 = 6$, prior duration $\tau_0$ (`prior_dur`, default 120 s when unset), target tail probability $\alpha = 0.10$ (default `target_tail_probability`), and total exposure

$$E = \sum_{T_i \in \mathcal{C}} T_i + \sum_{C_j \in \mathcal{M}} C_j,$$

the model places a Gamma(shape, rate) prior on the exponential hazard rate, yielding posterior parameters

$$a = k + 1 + |\mathcal{C}|, \qquad b = k \cdot \tau_0 + E.$$

Each completed run adds one event (the $+1$ in $a$ relative to prior weight $k$) plus its exposure time; each active clip adds only pre-teardown exposure to $b$ without adding a completion event. The posterior predictive survival function is Lomax (Pareto Type II):

$$S(t) = \Pr(T > t \mid \text{data}) = \left(\frac{b}{b + \max(0, t)}\right)^a.$$

**Derived duration and occupancy quantities.** Let $\mathcal{B}$ denote the candidate's effective timeout budget (`effective_timeout_s`, which is `override.timeout_s` if given, else the candidate's `recommended_timeout_s`):

1. **Expected natural duration:** $\widehat{T}_{\text{mean}} = b / (a - 1)$ (stored as `est_dur_s`).
2. **Predictive Lomax tail quantile:** for tail probability $q$, $t_q = b \left(q^{-1/a} - 1\right)$. The recommended timeout is
   $$t_{\text{rec}} = \min\left(3600,\; \max\left(30,\; \lceil b(\alpha^{-1/a} - 1) \rceil\right)\right),$$
   clamped to $[30, 3600]$ seconds.
3. **Expected restricted occupancy within budget $\mathcal{B}$** (capped execution time $\mathbb{E}[T \wedge \mathcal{B}]$ under the Lomax survival curve):
   $$\mathbb{E}[T \wedge \mathcal{B}] = \frac{b}{a - 1}\left[1 - \left(\frac{b}{b + \mathcal{B}}\right)^{a - 1}\right].$$
4. **Timeout risks:**
   $$\begin{aligned}
   r_{\mathcal{B}} &= S(\mathcal{B}) = \left(\frac{b}{b + \mathcal{B}}\right)^a \qquad (\text{timeout risk at budget}), \\
   r_D &= S(D_r) = \left(\frac{b}{b + D_r}\right)^a \qquad (\text{timeout risk at role deadline}).
   \end{aligned}$$

Because the posterior predictive tail decays polynomially as $t^{-a}$, longer censoring-heavy histories (small $a$, large $b$) yield heavy-tailed survival risk $r_{\mathcal{B}}$ that increases the timeout-rescue term in EC. When no completed runs exist (`completed_n = 0`), the model flags `extrapolated = True` and `evidence = 'prior'` (for $n = 0$) or `'low_n'` (for $0 < n < 20$).

### 3.3 Factored Empirical-Bayes Quality Estimation

A naive pooled clean-rate estimator faces negative selection bias on unrated successes: runs that finish cleanly (`exit ok`) often lack an explicit human or reviewer artifact rating (`unrated`), while hard failures and bad exits are automatically recorded as failures. Including only rated artifacts in the denominator (or treating unrated successes as quality non-events) lets 2 hard failures dominate 98 successful executions.

YieldFleet separates **execution reliability** from **artifact cleanliness**. Define:

- `exec_ok`: count of successful executions (`fleet_metrics.execution_fact(row) in {'ok', 'ok_extended'}`) across all non-running eligible rows, ensuring dynamic-timeout-rescued completions count toward execution reliability.
- `exec_fail`: count of hard/bad exits (`exec_fail = _bad_exit` count).
- Rated labels $\in \{\text{clean}, \text{rework}, \text{takeover}, \text{fail}\}$ form `rated`. Among `rated`, rows without a bad exit form `rated_art`; `art_clean` counts those labeled `clean`.

Given clamped base prior $p_0 = \min(0.98, \max(0.35, \text{prior\_clean}))$ (using the tier prior when not overridden), priors are factorized with exponents $0.35$ and $0.65$:

$$\pi_{\text{exec}} = p_0^{0.35}, \qquad \pi_{\text{art}} = p_0^{0.65}.$$

Posterior estimates with pseudo-count $K_0 = 6$ are

$$\hat{p}_{\text{exec}} = \frac{K_0 \pi_{\text{exec}} + \text{exec\_ok}}{K_0 + \text{exec\_ok} + \text{exec\_fail}}, \qquad \hat{p}_{\text{art}} = \frac{K_0 \pi_{\text{art}} + \text{art\_clean}}{K_0 + |\text{rated\_art}|},$$

and the joint clean probability is the factored product

$$\hat{p}_{\text{clean}} = \hat{p}_{\text{exec}} \cdot \hat{p}_{\text{art}},$$

falling back to $p_0$ only when there is zero execution evidence and zero rated-artifact evidence. Crucially, **hard failures count only as execution failures, even if an auto-exit label exists**, and `rated_art` excludes rows with a bad exit (and automatic unknown-exit failures) so failed executions never double-count as artifact failures. The router exposes `quality_coverage` $= |\text{rated\_ok\_art}| / \text{exec\_ok} \in [0, 1]$ (counting only rated successful executions in the numerator while preserving explicitly trusted clipped/neutral ratings in $\hat{p}_{\text{art}}$) to make artifact rating coverage explicit.

**Concrete numerical illustration (tier 2, $p_0 = 0.82$, $K_0 = 6$).** Consider **98 unrated `ok` runs and 2 hard failures** (the exact scenario verified in the self-test at `agent-routing.py`):

- $\pi_{\text{exec}} = 0.82^{0.35} \approx 0.93364$, $\pi_{\text{art}} = 0.82^{0.65} \approx 0.87898$.
- $\hat{p}_{\text{exec}} = \dfrac{6(0.93364) + 98}{6 + 100} = \dfrac{103.6018}{106} \approx 0.97733$.
- Since `rated_art` is empty, $\hat{p}_{\text{art}} = \pi_{\text{art}} = 0.87898$.
- $\hat{p}_{\text{clean}} = 0.97733 \times 0.87898 \approx 0.8591$ (**~85.9%**), comfortably above $p_0 = 0.82$.

By contrast, an estimator that **discards the 98 unrated successful executions from `exec_ok`** and conditions only on the 2 hard failures obtains $\hat{p}_{\text{exec}} = \frac{6 \times 0.82^{0.35}}{6 + 2} \approx 0.70023$ and $\hat{p}_{\text{clean}} \approx 0.6155$ (**~61.5%**). Doubling the unrated evidence to 196 OK + 4 failures raises $\hat{p}_{\text{clean}}$ further (never causing downward drift), and if those 98 runs also carry explicit `clean` artifact labels, $\hat{p}_{\text{art}} = \frac{6\pi_{\text{art}} + 98}{104} \approx 0.9929$ and $\hat{p}_{\text{clean}} \approx 0.971$. Ten successful executions all rated `rework` or `fail` reduce $\hat{p}_{\text{clean}}$ to $\approx 0.32$, demonstrating that the factorization does not reward unreviewed mediocrity; it simply stops penalizing unrated *artifact quality* for successes that genuinely executed, while charging execution reliability for hard exits.

**Recency degradation guard.** To prevent stale positive histories from masking current regressions, `_evidence` builds a recent window `recent` of up to 5 runs from rated outcomes or bad exits, explicitly **excluding unrated non-bad successes** so unrated OK runs cannot displace rated bad outcomes. A row is marked `bad` in this window if its label is in `{fail, rework, takeover}` or it is a bad exit. A candidate is flagged `degraded = True` iff `len(recent) >= 2` and `sum(bad) >= 2`; `degraded` then inflates rework loss in EC by 1.5× and quality loss in `Loss` by 1.35×, and disables trial credit.

### 3.4 Multi-Subscription Rolling-Window Shadow Pricing ($\lambda_{\text{pool}}$)

Subscription quota is priced through a dimensionless multiplier $\lambda_{\text{pool}}$ applied to a pool's unit subscription quota cost:

$$\begin{aligned}
\text{quota\_cost} &= \begin{cases} 0, & \quad \text{if billing mode is } \texttt{api\_key}, \\ u_{\text{sub}} \cdot \lambda_{\text{pool}}, & \quad \text{otherwise}, \end{cases} \\[6pt]
u_{\text{sub}} &= \begin{cases} u_{\text{amort}}, & \quad \text{if } \texttt{pricing\_source} = \texttt{subscription\_plan}, \\ q_{\text{base}} \cdot \text{qw}, & \quad \text{otherwise (}\texttt{base\_quota\_usd}\; q_{\text{base}} = 0.18\text{ default)}, \end{cases}
\end{aligned}$$

where `qw` is the model quality/weight factor from the agent profile and $u_{\text{amort}}$ is `sub_amortized_usd`.

`_pool_overlay` computes state, headroom, and burn parameters by taking worst-case/minimum merges across the pool's own record, its primary shared account, and shared alias records whose 5-hour reset timestamp has not yet passed:

1. **Hard `COOLDOWN` gate.** If any related record is in `COOLDOWN` (or primary state is `COOLDOWN`), overlaid `pool_state = 'COOLDOWN'` and `cooldown_hours_left` is computed from the minimum positive remaining time to `cooldown_until`, `window_5h_resets_at`, or `weekly_resets_at`. Cooldown pools are excluded from normal routing eligibility (a hard feasibility gate, not merely an expensive choice).
2. **Normal and burst-guarded shadow prices (`lambda_normal`).**
   - $\lambda_{\text{normal}} = 2.6$ when overlaid `pool_state == 'CONSERVE'`;
   - else $\lambda_{\text{normal}} = 1.8$ when `burst_guarded` is active;
   - else $\lambda_{\text{normal}} = 1.0$.

   `burst_guarded` holds if `state == 'CONSERVE'` with `conserve_scope` in `{'5h', 'both'}`, or if any non-expired related record carries `burst_guarded` or reports `window_5h_rem_pct < 50.0`. Hence a pool below 50% remaining 5-hour headroom incurs a $1.8\times$ quota shadow price even before entering formal `CONSERVE`, and shared 5-hour headroom is the minimum `window_5h_rem_pct` across related non-expired records.
3. **Burn eligibility and burst pause.** Let `credits_count` be the maximum reset-credit count and `credit_hrs` the soonest future credit-expiry horizon (hours). `has_expiring_credit` holds iff `credits_count > 0` and $0 < \text{credit\_hrs} \le 72$. Let `extra_hrs` be the minimum positive extra-reset horizon (`extra_reset_hours_left` or `extra_reset_at - now`); `has_announced_reset` holds if `announced_reset` is set or `extra_hrs <= 72`. Weekly hours left `wk_hrs` is `weekly_hours_left` or `(weekly_resets_at - now)/3600`.

   A pool is a **burn candidate** when it is not in cooldown and satisfies
   `state == 'EXPIRING_SURPLUS'` or `has_expiring_credit` or `has_announced_reset` or `focused` (explicit allow/focus gate rule). **Automatic burn pauses under 5-hour burst guard**: `burst_paused = burst_guarded and not focused`. `burn_requested = burn_candidate and not burst_paused`. Deny (`exclude`) gate rules remain hard exclusions and never turn the complement into a burn-first allowlist.
4. **Burn horizon and time discount.** With
   $$\begin{aligned}
   h_{\text{burn}} = \min\bigl\{h > 0 : h \in \{&h_{\text{wk}},\; h_{\text{credit}}\text{ (if expiring credit)}, \\
   &h_{\text{extra}}\text{ (if announced reset)}\}\bigr\},
   \end{aligned}$$
   the baseline time discount (applied to quota shadow price during burn) is
   $$d_{\text{time}} = \begin{cases} \text{round}(0.02 + 0.23 \cdot \min(1, \max(0, (h_{\text{burn}} - 12)/60)),\; 4), & \quad h_{\text{burn}}\text{ known}, \\ 0.05, & \quad \text{otherwise.} \end{cases}$$
   Thus $d_{\text{time}} = 0.25$ for horizons $\ge 72$ h and decays linearly to the floor **$0.02$** for horizons $\le 12$ h.
5. **Surplus-magnitude-aware expiring burn discount (`surplus_urgency`).** When `burn_reason == 'expiring_surplus'` (i.e., the pool state is `EXPIRING_SURPLUS` and neither focus, expiring credit, nor earlier announced reset takes reason precedence) and `net_surplus` (`net_surplus_pct`) and $h_{\text{burn}}$ are numeric:

   $$\begin{aligned}
   h_{\text{usable}} &= \max(h_{\text{burn}}, 6.0), \\
   u_{\text{surplus}} &= \text{round}\left(\min\left(1,\; \max\left(0,\; \frac{\max(0, \text{net\_surplus})}{h_{\text{usable}}} / 2.5\right)\right),\; 4\right), \\
   d_{\text{surplus}} &= \text{round}(0.25 - 0.23 \cdot u_{\text{surplus}},\; 4).
   \end{aligned}$$

   `surplus_urgency` measures net surplus percentage points available per usable hour normalized at a reference burn rate of $2.5\ \%/\text{h}$: larger surplus relative to remaining horizon pushes $u_{\text{surplus}} \to 1$ and drives the shadow price down toward $0.25 - 0.23 = 0.02$ ($\lambda = 0.02$). Smaller surplus spreads over many usable hours yields $u_{\text{surplus}} \approx 0$ and $d_{\text{surplus}} \approx 0.25$.
6. **Effective pool multiplier.** $\lambda_{\text{pool}} = d_{\text{time}}$ or $d_{\text{surplus}}$ when burn is requested (the discount selected by `burn_reason`), and $\lambda_{\text{pool}} = \lambda_{\text{normal}}$ otherwise. Live telemetry annotations (`is_burn`, `burn_reason`, `burn_hours_left`, `lambda_burn`, `surplus_urgency`, `burst_guarded`) are exposed alongside the score. A legacy UI-only `--simulate` display mode strips focus/burn bonuses and is explicitly kept separate from live routing and same-focus counterfactuals.

**Table 3.2. Summary of pool shadow-price multiplier $\lambda_{\text{pool}}$.**

| Pool condition | Multiplier | Range / value |
|---|---|---|
| `COOLDOWN` (own, primary, or shared alias) | Hard gate | Excluded from eligible routing |
| `CONSERVE` state (not burning) | $\lambda_{\text{normal}}$ | $2.6$ |
| `burst_guarded` (e.g., 5h remaining $<50\%$, not `CONSERVE`, not burning) | $\lambda_{\text{normal}}$ | $1.8$ |
| Normal unconstrained state (not burning) | $\lambda_{\text{normal}}$ | $1.0$ |
| Expiring-surplus burn (`EXPIRING_SURPLUS`, burn requested) | $0.25 - 0.23 u_{\text{surplus}}$ | $[0.02, 0.25]$, governed by `net_surplus` / $\max(h_{\text{burn}}, 6)$ |
| Announced reset / expiring credit / focus burn (burn requested) | $0.02 + 0.23\,\text{clip}((h_{\text{burn}}-12)/60, 0, 1)$ (or $0.05$ if horizon unknown) | $[0.02, 0.25]$ (or $0.05$ fallback) |
| Burn candidate but `burst_guarded` and not focused | Automatic burn paused $\to \lambda_{\text{normal}}$ | $1.8$ (or $2.6$ if `CONSERVE`) |

### 3.5 Risk-Adjusted Expected Cost (`EC`) and Auxiliary `Loss` Comparator

For each candidate, let $p = \hat{p}_{\text{clean}}$, $o = \mathbb{E}[T \wedge \mathcal{B}]$ (seconds), $\lambda = \lambda_{\text{pool}}$, $C_{\text{cash}} = \text{direct\_api\_usd}$ if API-key billing else $0$, and $u_{\text{sub}}$ the subscription unit cost from Section 3.4. Let $C_{\text{esc}}$ (`escalation_base_cost`) be the base quota/cash cost of the designated escalation rescue target, and $B_r$ (`bad_outcome_usd`) the role's bad-outcome damage. Using budget timeout risk $r_{\mathcal{B}} = S(\mathcal{B})$ and finished mass $f_{\mathcal{B}} = 1 - r_{\mathcal{B}}$:

**Expected Cost components.**

$$\begin{aligned}
\text{EC}_{\text{quota}} &= \begin{cases} 0, & \quad \text{API key,} \\ u_{\text{sub}} \lambda, & \quad \text{subscription}, \end{cases} \\
\text{EC}_{\text{cash}} &= C_{\text{cash}}, \\
\text{EC}_{\text{wait}} &= \frac{o}{60} \cdot w_r, \\
\text{EC}_{\text{rework}} &= f_{\mathcal{B}} (1 - p)(C_{\text{esc}} + B_r) \cdot m_{\text{deg}}, \\
\text{EC}_{\text{timeout}} &= r_{\mathcal{B}} (C_{\text{esc}} + 0.5 B_r), \\
\text{EC}_{\text{takeover}} &= 0.45(1 - p f_{\mathcal{B}})^2,
\end{aligned}$$

where $m_{\text{deg}} = 1.5$ if `degraded` else $1.0$ (matching `quota = 0.0 if api_key else sub_unit * lam` in `_score`).

The design separates two **disjoint probability segments** of terminal mass:

- **Finished-but-bad segment (mass $f_{\mathcal{B}}(1-p)$):** the worker finishes within budget but delivers a defective artifact. It pays a full rescue run ($C_{\text{esc}}$) plus the full bad-outcome damage $B_r$, scaled by 1.5× when the candidate's recent-5 window is degraded.
- **Timeout segment (mass $r_{\mathcal{B}}$):** the run does not finish within budget. It pays a rescue run plus **half** the bad-outcome damage ($0.5 B_r$) because nothing broken ships to the user, though the deadline slips. By constructing `rework` on $f_{\mathcal{B}}$ and `timeout` on $r_{\mathcal{B}} = 1 - f_{\mathcal{B}}$, expected rework and timeout penalties never overlap on the same probability mass.
- **Convex takeover premium:** $0.45(1 - p f_{\mathcal{B}})^2$ penalizes low joint probability $p f_{\mathcal{B}}$ of clean on-budget completion superlinearly, reflecting orchestrator context-switching and human takeover overhead. Note its range is $[0, 0.45]$ USD-equivalent points.
- **Cold-start trial credit:** `trial_credit` (`bonus_usd`, default **$0.12**) is subtracted only for eligible trial candidates: role is not `review`, trial feature enabled and role in `trial.roles` (default `['scout', 'fast-task']`), candidate sample count $n < \text{max\_n}$ (default $5$), agent not in `trial.exclude_agents`, and candidate not `degraded`.

Aggregating into ranking and display totals:

$$\begin{aligned}
\text{unsubsidized\_total} &= \text{quota} + \text{cash} + \text{wait} + \text{rework} + \text{timeout} + \text{takeover}, \\
\text{rank\_total} &= \text{unsubsidized\_total} - \text{trial\_credit}, \qquad
\text{total} = \max(0.01,\; \text{rank\_total}).
\end{aligned}$$

The router also computes two alternative reporting bases (`basis` in `_score`): `sub_cash` (replacing quota+cash with `cash` if API key else `sub_unit`, unsubsidized by $\lambda$) and `api_list` (using `direct_api_usd` for all candidates), preserving identical wait/rework/timeout/takeover/trial terms.

**Auxiliary deadline-aware `Loss` comparator.** For comparability with legacy loss-based ranking, `_score` also computes a point-denominated `Loss` at deadline horizon $H = \min(D_{\text{eff}}, \mathcal{B})$ with $r_H = S(H)$ and $f_H = 1 - r_H$, weight $w_{\text{loss}} = 45$ when $\text{min\_tier} \ge 3$ else $28$:

$$\begin{aligned}
L_{\text{quality}} &= w_{\text{loss}} \cdot f_H (1 - p) \cdot (1.35\text{ if degraded else }1.0), \\
L_{\text{timeout}} &= w_{\text{loss}} \cdot r_H, \qquad L_{\text{time}} = \min(30,\; 14 \cdot o / D_{\text{eff}}), \\
L_{\text{quota}} &= \begin{cases} 0, & \quad \text{API key,} \\ \min(25,\; 6.5 \cdot (u_{\text{sub}}/q_{\text{base}}) \cdot \lambda), & \quad \text{subscription}, \end{cases} \\
L_{\text{cash}} &= \min(20,\; 25 \cdot C_{\text{cash}}), \qquad L_{\text{trial}} = \text{bonus\_loss}\text{ (default }8.0\text{ if trial eligible).}
\end{aligned}$$

Similarly, $\text{Loss}_{\text{rank}} = \sum L_{\text{unsubsidized}} - L_{\text{trial}}$ and $\text{Loss}_{\text{total}} = \max(0.5, \text{Loss}_{\text{rank}})$, with `p_clean_by_D` recorded as $p \cdot f_H$.

**Ranking and tie-breaking.** `_rank` sorts candidates lexicographically by:

```text
(
    authority_mismatch [only if prefer_authority],
    engine.rank_total [or unsubsidized_total when unsubsidized flag is set],
    est_dur_s,
    -p_clean,
    agent_id,
    not default_thinking,
    thinking,
)
```

In default policy configuration (`defaults/routing.json`), `live_engine` is `"expected_cost"`. We note explicitly that `EC` evaluates timeout mass at budget $\mathcal{B}$ while `Loss` evaluates at $H = \min(D_{\text{eff}}, \mathcal{B})$, which is one source of budget-horizon divergence documented among the v1 modeling boundaries (Section 7.2).

### 3.6 Activity-Aware Dynamic Timeout Extension and Cross-Family Verification

**Activity-aware timeout supervision.** Rather than killing a run at a static wall clock, dynamic timeout mode (`-t 300 --dynamic-timeout`, modeled in `fleet-sim` as base 300 s renewing to a 900 s hard ceiling with 120 s progress-age stall kill) extends runs that emit activity/progress signals and terminates runs that stall without progress. In `fleet-sim`, the activity-renewal model is deliberately explicit: non-stalled attempts emit heartbeat/activity signals at least every 300 s and may renew up to the 900 s ceiling; stalled attempts stop emitting activity and are killed after 120 s without progress (`stall_progress_age_kill_s = 120`). Two telemetry consequences are central:

- **Exit classification:** active clips (`timeout_working`, `timeout_generating`, `timeout_in_tool`) are treated as **right-censored observations** at their censor elapsed time in `_runtime_evidence`, contributing exposure without polluting completion events or clean rates. Stalled/unclassified non-active timeouts follow separate stall accounting (`timeout_stalled`, `active_timeout_kill_pct` vs `stall_kill_pct` in the simulator).
- **Survival coupling:** `recommended_timeout_s`, `expected_occupied_s`, and `timeout_risk_at_budget` feed the EC objective so candidates with heavy right tails are priced according to their true occupancy and timeout-rescue risk, not just point-mean duration.

**Cross-family verification protocol and two-round circuit breaker.**

- **Reviewer independence.** Review runs default to `--role review` (read-only), preferring a reviewer from a **different model family** than the executor to decorrelate blind spots. Reviewers never see hidden benchmark tests in the evaluation harness (Section 7.1), and in production they operate from a read-only audit brief specifying Threat Model and Non-goals so reviews do not expand scope or chase nominal `"clean"` sign-offs.
- **Two-round audit circuit breaker.** Each work item is capped at **2 audit→fix rounds**: Round 1 discovery plus Round 2 targeted re-verification (verifying only listed blockers and direct regressions). Launching a third audit round requires an explicit 1-line risk triage per finding (`realistic origin | consequence | authoritative layer`), and resuming the same reviewer session past two rounds requires explicit `--ack-loop` justification. Unresolved P0/P1 blockers after the second round are escalated to the user rather than looping indefinitely.
- **Ledger closure and FPCR.** After a review outcome, the workflow disposition is recorded (`accepted` or `changes_required`) before dispatching a Round 2 fix so that Round-1 verdicts remain complete. First-Pass Completion Rate (FPCR) counts a delivered complete workflow as first-pass successful iff `fpcr_eligible` and `first_r1 == 'accepted'` with no first-pass disqualification and final acceptance (`fpcr_success` in `fleet_orchestration.py`). Missing Round-1 verdicts among delivered workflows are handled via partial-identification bounds rather than dropped silently (Section 4.3).

**Real-time run-state synchronization and marginal-utility / combinatorial observability.** Live worker execution states, heartbeats, observation-only native Antigravity `/swarm` and `invoke_subagent` telemetry, and rolling 5h/7d pool-window states stay synchronized in real time in the shared local ledger and stdlib WebUI. Empirical quality, latency, cache reuse, and quota consumption recorded per `(role, specialty, model, thinking_level)` expose marginal returns along the quality–latency–quota frontier in `Pareto`: where heavier models or deeper thinking add value, versus where lighter, faster, or expiring pools suffice to conserve higher-tier usage without manual pinning. The ledger and `Combos` view track `orchestrator -> executor -> reviewer` combinations across task types alongside cross-family review outcomes, surfacing best-fit pairings and their verification advantage over isolated self-assessment (22.6% of reviewed orchestrator-claimed-clean runs were downgraded; Section 4.3), not a controlled ranking of every combination. In v1, live `_score` automates per-role candidate ranking under empirical Bayes and rolling shadow prices; combinatorial advantage is monitored through the ledger/`Combos` layer and cross-family reviewer routing, while joint closed-form `(executor, reviewer)` co-optimization within a single `_score` call remains outside the model (Section 7.2(2)).

---

## 4. Empirical Production Telemetry (Layer 1 — 719 Delegated Runs, 58,041 CLI Turns)

### 4.1 Dataset Scope and Multi-Provider CLI History

The production dataset combines two sources in `data/anonymized_summary.json` and `data/anonymized_runs.jsonl`:

1. **Delegated run ledger export:** **719 delegated runs** across **8 pools** in the observed date range **2026-12-09 to 2026-12-21** (exported under a 365-day lookback filter parameter `window_days = 365`; all 719 exported rows fall inside the Dec 9–21 span, with Dec 20 absent from activity). **581 runs** are priced, totaling **$346.22 API-equivalent** ($346.2218 exact). Warm-cache telemetry covers **579 runs**. Cross-checks in `paper/tables.md` verify delegated runs in summary = rows in JSONL = 719, run-derived rescued total = 41, and run-derived dynamic-mode runs = 296.
2. **Multi-provider CLI usage history:** **58,041 turns** and **10,562.6 M tokens** (10.5626 B) totaling **$3,344.47 API-equivalent**, spanning 9 provider backends including non-delegated interactive CLI usage. This wider CLI history contextualizes the operator's overall subscription footprint; it is distinct from the 719 delegated runs.

Role composition of the 719 delegated runs (`by_role` in `anonymized_summary.json`): `project-coding` 374 runs (median duration 204 s, 71.9% ok, $246.16 API-eq), `review` 223 runs (median 82.5 s, 92.8% ok, $90.48), `unknown` role label 82 runs (median 240 s, 53.7% ok), `fast-task` 23 runs (median 34 s, 91.3% ok, $2.07), `advisor` 13 runs (median 186 s, 76.9% ok, $6.95), and `scout` 4 runs (median 62 s, 4/4 ok, $0.56).

**Table 4.1. Deployment dataset and multi-provider CLI history (reproduced from `paper/tables.md` Table 1).** API-equivalent USD uses list token pricing equivalents, not actual marginal cash billed under subscriptions.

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

Verdict coverage is an important characteristic of real-world telemetry: in `claimed_counts` (self/orchestrator-claimed labels), 211 runs are labeled `clean`, 25 `rework`, 1 `takeover`, 77 `fail`, and 405 `unrated`. After combining available review/adjudication evidence (`combined_counts`), `clean` drops to **118**, `rework` rises to **43**, `takeover` is **1**, `fail` is **64**, and `unrated` is **493** (68.6% of 719 runs lack a combined quality label). By outcome basis, 221 runs derive from `review_run`, 61 from `auto_exit`, 72 `orchestrator_only`, 63 `reviewed_agreed`, 14 `reviewer_downgraded`, 8 `reviewer_only`, 7 `orchestrator_stricter`, 1 `user_override`, and 272 are `unrated`. This sparsity and selectivity of labels is precisely what the factored quality model of Section 3.3 is designed to handle.

### 4.2 Activity-Aware Dynamic Timeout Cutover

Dynamic-timeout capability rolled out progressively starting **2026-12-13** (58 dynamic-mode runs on Dec 13, 8 on Dec 14, 37 on Dec 15, 46 on Dec 17; 149 pre-cutover dynamic runs in total) with formal **cutover on 2026-12-18**. Comparing pre-cutover runs (< 2026-12-18) and post-cutover runs (≥ 2026-12-18), timeout rates fell from **20.43%** to **1.20%**.

**Table 4.2. Pre- versus post-activity-aware dynamic timeout cutover on 2026-12-18 (from `paper/tables.md` Table 2).**

| Period | n | Timeouts | Timeout rate | Rescued by extension |
|---|---:|---:|---:|---:|
| Pre-cutover (< 2026-12-18) | 553 | 113 | 20.43% | 28 |
| Post-cutover (≥ 2026-12-18) | 166 | 2 | 1.20% | 13 |
| **Contrast** | — | — | **16.96× reduction; z = 5.928; p = 3.1e-9** | **Total rescued = 41** |

The statistical test is a two-sided two-proportion z-test (`two_proportion_z_two_sided`): exact $z = 5.92754$, $p = 3.0751 \times 10^{-9}$, reduction factor 16.9602×. Here **"rescued"** is strictly defined as a dynamic-mode run that crossed the base timeout yet finished with `ok` under extension. Rescues occur both before and after formal cutover (28 and 13) because 149 runs already ran in dynamic mode during Dec 13–17; across all 296 dynamic-mode runs, 41 were rescued. Daily post-cutover rates were 3.125% (1/32) on Dec 18, 1.43% (1/70) on Dec 19, and 0.0% (0/64) on Dec 21. Pre-cutover classified timeouts included 75 active (`generating`/`working`/`in_tool`) and 38 unclassified; post-cutover's 2 timeouts comprised 1 active and 1 stalled (`timeout_stalled`), with 0 unclassified. This is consistent with timeout extensions converting active completions while residual terminations become explicitly stall-classified.

![Figure 1: Activity-aware dynamic timeout cutover and rescued runs](../figures/fig1_timeout_cutover.png)

**Figure 1.** Production timeout telemetry around the 2026-12-18 cutover. **(A)** Daily timeout counts by failure mode (`generating`, `working`, `in_tool`, `stalled`, `unclassified`) and daily timeout rate (%). **(B)** Daily dynamic-mode run counts and runs rescued by extension (crossed base timeout, finished `ok`); total rescued = 41.

### 4.3 Cross-Family Overclaim and Censored First-Pass Completion (Manski Bounds)

Across all 719 runs, 498 are coding runs and 221 are review runs; 92 coding runs were reviewed (`reviewed_coding_n`), with 6 verdicts quarantined during export validation. Restricting to the 84 workflows with both orchestrator and reviewer verdicts (`reviewed_both_n = 84`, explicit-plus-inferred workflow provenance):

- **Agreed:** 63 (75.0%).
- **Reviewer downgraded relative to orchestrator claim (overclaim):** 14 (16.7%).
- **Orchestrator stricter than reviewer:** 7 (8.3%).
- **Overall disagreement:** 21/84 = **25.0%**.

Normalizing overclaim by orchestrator-claimed-clean runs that were reviewed (`reviewed_claimed_clean_n = 62`), the cross-family overclaim rate is **14/62 = 22.58% (reported as 22.6% / 0.2258)**. This is a conditional false-clean rate $P(\text{reviewer downgraded} \mid \text{orchestrator claimed clean and reviewed})$, not a population-wide defect rate over all 719 runs (which would understate overclaim because 405 runs are unrated by the orchestrator). Scope sensitivity checks in `anonymized_summary.json` confirm robustness: the latest-200-runs summary reports 12/54 = **22.22%** overclaim and 18/75 = **24.0%** disagreement; explicit-workflow-only summaries (205 runs, 132 coding, 73 review) report the same 14/62 = 22.6% overclaim and 21/84 = 25.0% disagreement.

![Figure 2: Cross-family dual review and Manski FPCR identification bounds](../figures/fig2_overclaim_and_censoring.png)

**Figure 2.** **(A)** Paired orchestrator vs. cross-family reviewer verdicts on $n = 84$ workflows: 63 agreed (75.0%), 14 reviewer-downgraded overclaims (16.7%), 7 orchestrator-stricter (8.3%); banner highlights 22.6% (14/62) overclaim among orchestrator-claimed-clean reviewed runs. **(B)** Manski partial-identification bounds on first-pass completion rate (FPCR): observed 33.3%, lower bound 26.9% (exact 26.92%), upper bound 46.2% (exact 46.15%), with `missing_r1_verdict_n = 5` and `unclosed_rate = 3.45%`.

First-pass completion is computed over workflow compositions with explicit-plus-inferred linkage. Of 719 ledger runs, 38 belong to 38 explicit workflows and 514 runs are unlinked to explicit workflows; composition analysis includes 63 inferred candidate traces and 29 complete workflows, excluding 9 incomplete workflows, 7 workflows lacking a reviewer, and 4 lacking an executor. Among the 29 complete workflows, 28 are closed and **1 is unclosed**, giving `unclosed_rate` $= 1/29 = 3.45\%$ (0.03448).

Five complete workflows lack a Round-1 verdict (`missing_r1_verdict_n = 5`, and `round_transition_without_verdict_n = 5`; all five transitioned to round ≥ 2 without a recorded R1 verdict). Rather than dropping them or assuming they failed, the pipeline computes Manski-style worst-case/best-case bounds over `delivered_complete` workflows (those with a delivered initial-executor run):

- `delivered_n` $= 26$, `eligible_n` $= 21$, `missing_n` $= 26 - 21 = 5$, and first-pass successes `success_n` $= 7$.
- **Observed FPCR (among R1-verdict-eligible delivered workflows):**
  $$\widehat{\text{FPCR}} = \frac{7}{21} = 33.33\%.$$
- **Lower (worst-case) bound**, assuming all 5 missing R1 verdicts are non-first-pass successes:
  $$\text{FPCR}_{\text{lower}} = \frac{7}{26} = 26.92\% \quad (0.2692).$$
- **Upper (best-case) bound**, assuming all 5 missing R1 verdicts are first-pass successes:
  $$\text{FPCR}_{\text{upper}} = \frac{7 + 5}{26} = \frac{12}{26} = 46.15\% \quad (0.4615).$$

Because `fpcr_success` requires `first_r1 == 'accepted'` *and* final acceptance without first-pass disqualification, workflows that transition to a fix round without a recorded R1 verdict cannot be counted as clean first-pass completions, motivating the explicit partial-identification interval $[26.92\%, 46.15\%]$.

### 4.4 Warm KV-Cache and Per-Pool Latency Heterogeneity

Across the 579 runs with cache telemetry, median warm-cache hit rate is **91.7%** (91.69% unrounded), interquartile interval **[84.2%, 96.1%]** (P25 84.21%, P75 96.13%), and mean 87.91% (mean is pulled below median by small-tail pools and cache misses). Per-pool profiles in Table 4.3 show both high cache reuse and large heterogeneity in TTFT and timeout behavior.

**Table 4.3. Per-pool telemetry profile (reproduced from `paper/tables.md` Table 3; denominators for Ok%/Timeout% are each pool's delegated run count).**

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

![Figure 3: Warm KV-cache hit distributions and per-pool wall duration](../figures/fig3_cache_and_latency.png)

**Figure 3.** **(A)** Per-pool warm KV-cache hit medians and P25–P75 intervals (overall median 91.7% dashed line). **(B)** Median versus P90 wall-clock duration in seconds by pool (sorted by median duration); for pools with $n \ge 10$, median TTFT spans 171.5 ms to 83.1 s.

Three observations follow. First, **TTFT heterogeneity spans nearly three orders of magnitude**: fast pools (`gpt-pi` 171.5 ms, `kimi` 173.0 ms, `pi-ultra` 173.5 ms, `gpt-omp` 258.5 ms) contrast with `claude` (median TTFT 2.8 s despite low median duration 120 s), `muse` (7.9 s), `agy-3p` (83.1 s), and small-sample `agy` (222.1 s, $n = 4$). TTFT alone is a poor proxy for total job duration: `claude` has the shortest P90 duration (359 s) alongside moderate TTFT. Second, high timeout pools (`kimi` 19.4%, `claude` 20.0%, `muse` 19.2%) maintain very high warm-cache hit medians (92.5%–94.4%), confirming that timeouts are not explained by cold-cache misses alone; they also reflect long multi-step reasoning trajectories colliding with fixed wall timeouts. Third, pool `agy` ($n=4$, 50% timeout, 77.0% warm hit) is too small to support reliable policy inference and is explicitly excluded from `fleet-sim` active-pool calibration (`min_pool_n = 10`).

---

## 5. Trace-Calibrated Discrete-Event Simulation (Layer 1b — `fleet-sim`)

### 5.1 Calibration, Scenario Parameters, and Metrics

`fleet-sim` (`scripts/fleet_sim.py`, configuration recorded in `data/sim_results.json`) is an event-driven simulator calibrated from the production run traces (`data/anonymized_runs.jsonl`, SHA-256 `5c66e37b6d81b94a081e394167471b0ae2ef9fc18b1127f123d7b7b51b9fc8ec`).

**Trace calibration.**

- **Pool coverage:** 719 total traces, **715 used for active pools**; pool `agy` ($n = 4 < 10$) is listed under `excluded_pools`.
- **Duration distributions:** empirical **Kaplan–Meier** survival curves per pool (`duration_km`) using the censoring rule "`ok`/`ok_extended` = completion event; other non-OK exits = competing terminal event; `timeout_generating`/`timeout_working`/`timeout_in_tool` and `running` = right-censored".
- **Cache and prefill model:** per-pool warm-session hit means range from 0.8626 (`gpt-omp`) to 0.9081 (`kimi`) (distinct from the per-run median cache telemetry of Table 4.3); cache TTL is **900 s** and `cache_discount = 0.9`. Cross-pool cold starts use `cold_hit = 0.15` (`paper_default_cold_start_0.15`, `n_cold_obs = 0`, i.e., a declared prior rather than directly observed cold-start rate in the trace export), with calibrated cold-prefill TTFT penalties between 11.40 s (`gpt-omp`) and 12.13 s (`kimi`), `cold_prefill_tokens_per_s = 2500`. Token model accounts for median **10.0 internal agent steps per run**: per-turn KV context is computed as `in_total / steps` (mean 93,324.6 tokens, median 62,965.7) so cold prefill is charged once per orchestrator turn rather than once per cumulative internal API call. Per-turn output mean is 12,998.5 tokens (median 7,672.0). Ephemeral sessions on warm agent pools are modeled as sharing high prefix locality (`session_mode='ephemeral'` note in calibration metadata), not cross-pool cold starts.
- **Quality and verification parameters:** quality calibration is restricted to completed `project-coding` and `fast-task` runs with adjudicated outcomes (`auto-exit` excluded). Claimed-clean rates are Bayes-adjusted using $P(\text{defective} \mid \text{claimed clean}) = 0.222$ (sourced from `summary_recent_200` $12/54$) rather than confusing it with $P(\text{claimed clean} \mid \text{defective})$. Default cross-family catch rate is **0.85** (`default_cross_family_catch_rate`, `paper_default_0.85_cross_family`), orchestrator-stricter conditional rate is $7/(84-62) = 0.318182$ (`orchestrator_stricter_rate`), complexity tier multipliers are `{low: 0.6, medium: 1.1144, high: 0.7119}` over frequencies `{low: 0.0140, medium: 0.8783, high: 0.1077}`, calibrated stall rate is **0.002721**, and peak latency multiplier is **1.35** during peak UTC hours.

**Horizon and load parameters.** Each seed simulates a **216 h** horizon consisting of a **48 h burn-in** (first weekly reset at $t = 48$ h) followed by a measured **168 h week**. There are **500 tasks per seed** and **20 paired seeds** (common random numbers across policies). Only arrivals at or after 48 h enter headline task metrics (mean measured tasks per seed = 388.95, warmup excluded = 111.05), while burn-in arrivals consume pool/quota state so policies start the measured week under realistic depletion. Weekly envelope headroom multiplier is **1.10×** (1.0× balanced load uses ~91% of weekly quota, leaving modest expiring surplus), 5-hour burst headroom multiplier is **2.5×** (`min_tasks_per_5h = 8`), and maximum quota wait is **3600 s**. Global shrinkage $\kappa = 10.0$ is used for pool parameter shrinkage in calibration.

**Policy arms and objective.** Six policies are compared:

- `agy_fleet_full`: full dynamic routing with warm affinity and surplus-urgency bonus; dynamic 300→900 s timeouts.
- `api_price_greedy`: cheapest-available with price-ordered quota failover; fixed 300 s timeout.
- `round_robin_fixed`: cyclic next-available skipping quota-exhausted pools; fixed 300 s timeout.
- `static_best_pool`: single-best-quality-pool negative control with no failover; fixed 300 s timeout.
- `quota_fixed_tmo`: identical quota/survival/cost routing as full fleet but with fixed 300 s timeout (isolates timeout mechanism).
- `fleet_no_cache_affinity`: full dynamic routing without warm-session affinity (isolates cache stickiness).

**Metrics.** Utility v2 is the frozen composite score per measured task:

$$U(q, t, c) = \text{clamp}_{[0, 100]}\Bigl(q \cdot \left[100 - 100 \cdot 0.09 \cdot \frac{t}{t + 600} - 100 \cdot 0.06 \cdot \frac{c}{c + 5}\right]\Bigr),$$

where $q \in \{1.0 \text{ (R1)},\; 0.85 \text{ (R2)},\; 0.70 \text{ (R3)},\; 0.0 \text{ (fail/killed)}\}$, $t$ is wall time in seconds, and $c$ is effective API-equivalent USD. Note that $U$ can be negative before clamping only via penalties bounded by $9 + 6 = 15$ points at most, so $q > 0$ utilities remain in $[85q, 100q]$. Completion % (≤2R) is $100 \times |\{q_{\text{final}} \in \{1.0, 0.85\}\}| / n_{\text{measured}}$, i.e., clean completion within R1 or R2 (R3 completions, which carry $q = 0.70$, are reported separately via `r3_completion_pct` and for `agy_fleet_full` average 10.98%). Active kills % counts tasks with any active timeout kill; effective cache hit % is token-weighted $\sum \text{cache\_read} / \sum \text{in\_total}$; effective API-eq USD per task is the mean `cost_usd` over measured tasks (not conditioned on task success).

### 5.2 Policy Ablation Results

**Table 5.1. `fleet-sim` policy ablations (reproduced verbatim from `paper/tables.md` Table 4; mean ± 95% CI across 20 seeds; paired $t$-test on per-seed differences against `AGY Fleet (full)`).**

| Policy | Timeout mode | Utility v2 (mean ± 95% CI) | Completion % (≤2R) (mean ± 95% CI) | Active kills % (mean ± 95% CI) | Paired ΔUtility vs full (mean ± 95% CI) | Paired p (Utility) |
|---|---|---:|---:|---:|---:|---:|
| API-price greedy (`api_price_greedy`) | fixed_300 | 60.51 ± 1.38 | 56.55 ± 1.63 | 42.42 ± 1.14 | -11.43 ± 0.88 | 6.8e-144 |
| Round-robin (fixed) (`round_robin_fixed`) | fixed_300 | 47.16 ± 1.85 | 43.43 ± 2.06 | 33.96 ± 1.33 | -24.78 ± 1.28 | 3.6e-316 |
| Static best pool (`static_best_pool`) | fixed_300 | 16.79 ± 0.75 | 16.34 ± 0.80 | 13.32 ± 0.75 | -55.16 ± 1.30 | 0 |
| Quota-aware (fixed tmo) (`quota_fixed_tmo`) | fixed_300 | 49.95 ± 1.75 | 46.00 ± 1.97 | 35.16 ± 1.32 | -22.00 ± 1.28 | 4.6e-248 |
| Fleet, no cache affinity (`fleet_no_cache_affinity`) | dynamic_300_900 | 59.86 ± 1.85 | 58.48 ± 1.96 | 2.98 ± 0.39 | -12.08 ± 1.06 | 1.9e-111 |
| **AGY Fleet (full)** (`agy_fleet_full`) | dynamic_300_900 | **71.94 ± 1.30** | **70.73 ± 1.56** | **3.71 ± 0.51** | — (reference) | — |

`p = 0` in the source table denotes floating-point underflow of the two-sided paired $t$-test $p$-value. All five baselines have negative paired $\Delta\text{Utility}$ relative to full fleet, each winning 0 of 20 seeds on Utility in the per-seed paired arrays.

![Figure 4: Policy ablations and fixed-versus-dynamic timeout sweep in fleet-sim](../figures/fig4_fleetsim_ablations.png)

**Figure 4.** **(A)** Utility v2 and ≤2-round completion % (mean ± 95% CI across 20 seeds) with active kill % annotated above each bar. **(B)** Fixed-timeout sweep from 120 s to 900 s on full-fleet routing compared with the dynamic 300→900 s point at the 900 s maximum timeout.

**Decomposing the effect components (exact secondary metrics from `data/sim_results.json`).**

- **Timeout survival (`quota_fixed_tmo` vs. `agy_fleet_full`):** holding routing structure largely constant, switching fixed 300 s timeouts to dynamic 300→900 s raises Utility from 49.95 to 71.94 (+22.00 for full over baseline) and reduces active kills from 35.16% to 3.71% (baseline − full kill difference $-31.44$ pp). Completion rises from 46.00% to 70.73%.
- **Cache affinity (`fleet_no_cache_affinity` vs. `agy_fleet_full`):** removing warm-session affinity cuts effective cache hit rate from **53.24% to 25.26%** ($-27.99$ pp for baseline minus full) and causes quota stalls to jump from **1.04% to 18.25%**, dropping completion from 70.73% to 58.48% and Utility by **12.08** points ($p = 1.9\times10^{-111}$). Interestingly, the no-affinity arm posts a *slightly lower* mean active kill rate (2.98% vs. 3.71%) and lower mean wall time (417.5 s vs. 470.3 s): without affinity it reaches cheaper/faster pools sooner on individual attempts, but cold prefill burns subscription token budgets, driving 18.25% of measured tasks into quota stalls and failing more tasks overall. It also achieves 0.0% expiring-surplus utilization (versus 48.49% for full) because surplus credit is not consumed productively. This confirms that active-kill percentage alone is an incomplete policy metric and must be read alongside completion, quota stalls, and Utility.
- **Price-greedy trade-offs:** `api_price_greedy` actually achieves *slightly higher* effective cache hit (54.69% vs. 53.24%) and *higher* raw expiring-surplus utilized percentage (87.65% vs. 48.49%) than full fleet, with comparable effective API-equivalent cost per measured task ($0.621 vs. $0.612). Its deficit is execution completion and kill damage: 42.42% active kills versus 3.71% under fixed 300 s caps depresses completion to 56.55% and Utility to 60.51. High raw surplus utilization under price-greedy routing reflects aggressive burning of cheap pools without dynamic survival control, not higher task yield.
- **Negative control (`static_best_pool`):** 81.28% quota stall and 16.34% completion confirm that single-pool concentration cannot sustain multi-pool subscription workloads regardless of high cache locality (55.61% cache hit).

### 5.3 Deadline-Matched Fixed Timeout Sweep

To test whether the full-fleet advantage comes from routing or simply from longer timeouts, `timeout_sweep` holds `agy_fleet_full` routing fixed and varies only the timeout policy (Table 5.2, matching Figure 4B).

**Table 5.2. Timeout sweep on `agy_fleet_full` routing (20 seeds; mean ± 95% CI from `data/sim_results.json` `sensitivity.timeout_sweep`).**

| Timeout policy | Mode | Utility v2 | Completion % (≤2R) | Active kills % | Mean wall (s) | P90 wall (s) | Stall kill % |
|---|---|---:|---:|---:|---:|---:|---:|
| `fixed_120` | fixed | 38.30 ± 0.85 | 31.56 ± 1.08 | 80.44 ± 1.08 | 271.2 ± 6.4 | 392.1 | 0.50 |
| `fixed_180` | fixed | 48.63 ± 1.40 | 42.43 ± 1.48 | 65.87 ± 1.54 | 333.8 ± 6.1 | 543.9 | 0.40 |
| `fixed_240` | fixed | 56.03 ± 1.43 | 50.48 ± 1.76 | 52.94 ± 1.32 | 376.8 ± 5.7 | 681.0 | 0.32 |
| `fixed_300` | fixed | 60.75 ± 1.72 | 56.64 ± 2.07 | 41.87 ± 1.24 | 397.7 ± 7.3 | 745.5 | 0.39 |
| `fixed_450` | fixed | 67.35 ± 1.27 | 64.65 ± 1.60 | 22.39 ± 0.82 | 443.7 ± 7.3 | 866.9 | 0.53 |
| `fixed_600` | fixed | 70.01 ± 1.31 | 68.36 ± 1.52 | 11.88 ± 0.61 | 459.7 ± 6.1 | 909.6 | 0.59 |
| `fixed_900` | fixed | 71.86 ± 1.28 | 70.72 ± 1.53 | 3.74 ± 0.53 | 473.4 ± 6.2 | 974.6 | 0.46 |
| `dynamic_300_900` | dynamic | **71.94 ± 1.30** | **70.73 ± 1.56** | **3.71 ± 0.51** | 470.3 ± 6.2 | 965.7 | 0.44 |

**Honest interpretation.** Raising a *hard fixed* timeout from 120 s to 900 s monotonically recovers most of the lost Utility (38.30 → 71.86) and cuts active kills from 80.44% to 3.74%. Under this simulator's activity-renewal model, **deadline-matched `fixed_900` is statistically indistinguishable from `dynamic_300_900` on Utility v2** ($71.86 \pm 1.28$ vs. $71.94 \pm 1.30$) and has virtually identical completion (70.72% vs. 70.73%) and active kills (3.74% vs. 3.71%). Dynamic renewal shows only modest tail-wall-time reductions relative to `fixed_900` (mean wall 470.3 vs. 473.4 s; P90 wall 965.7 vs. 974.6 s; stall kill 0.44% vs. 0.46%). The dominant benefit captured by the simulator is therefore **eliminating premature fixed cutoffs below ~600 s** (the 300 s cap kills 41.87% of active work), rather than a large utility gap between dynamic 300→900 s and a blanket 900 s ceiling. The simulator explicitly notes an uncalibrated assumption here: no separate stochastic heartbeat-gap process is modeled, so real-world stalls that continue emitting superficial heartbeat noise without making semantic progress are not represented and would penalize blanket `fixed_900` more strongly in practice.

### 5.4 Workload Pressure Sweep and Surplus-Urgency Ablation

**Quota pressure sweep.** `sensitivity.quota_pressure_sweep` scales task arrival intensity by multipliers $\{0.6, 0.8, 1.0, 1.25, 1.5\}$ (corresponding to 300, 400, 500, 625, and 750 tasks per seed over the 9-day horizon). Table 5.3 reports Utility v2 and quota-stall percentages for the four policies tracked in the sweep.

**Table 5.3. Workload intensity sweep (`data/sim_results.json` `sensitivity.quota_pressure_sweep`; mean ± 95% CI for Utility v2 across 20 seeds, mean quota-stall %).**

| Load multiplier | Tasks / seed | Full fleet Utility | API-price greedy Utility | Quota-aware fixed-tmo Utility | Static best pool Utility | Full / greedy / fixed-tmo / static quota stall % |
|---|---:|---:|---:|---:|---:|---|
| 0.6× | 300 | 72.75 ± 0.86 | 64.82 ± 0.97 | 61.69 ± 1.04 | 26.95 ± 1.15 | 0.00 / 0.00 / 0.00 / 62.58 |
| 0.8× | 400 | 71.86 ± 0.80 | 62.51 ± 0.87 | 60.33 ± 1.35 | 20.70 ± 1.19 | 0.00 / 0.21 / 2.43 / 74.34 |
| 1.0× | 500 | 71.94 ± 1.30 | 60.51 ± 1.38 | 49.95 ± 1.75 | 16.79 ± 0.75 | 1.04 / 4.78 / 20.66 / 81.28 |
| 1.25× | 625 | 60.52 ± 1.50 | 49.45 ± 1.50 | 40.32 ± 1.55 | 13.24 ± 0.56 | 17.31 / 24.97 / 36.87 / 86.89 |
| 1.5× | 750 | 51.08 ± 1.31 | 41.76 ± 1.29 | 34.15 ± 1.26 | 11.16 ± 0.59 | 30.97 / 37.68 / 47.17 / 90.26 |

Full fleet maintains the highest Utility and lowest quota-stall rate at every load multiplier, but degradation is graceful rather than flat: above 1.0× load (tighter relative to the 1.10× weekly envelope), full-fleet Utility drops to 60.52 at 1.25× and 51.08 at 1.5× as quota stalls rise to 17.31% and 30.97%. Routing intelligence cannot manufacture quota capacity once aggregate demand exceeds envelope supply; it mitigates stalls and avoids wasting capacity on killed or cold-prefill runs.

**Honest `no_urgency_ablation` finding.** `sensitivity.no_urgency_ablation` performs a direct paired ablation removing *only* the expiring-surplus urgency routing bonus while holding full-fleet routing, dynamic timeouts, and actual-USD surplus numerator/denominator accounting identical across arms. Over 20 paired seeds:

- **Effective API-equivalent cost per measured task:** full fleet $0.6123 \pm 0.0099$ vs. no-urgency $0.6217 \pm 0.0073$ USD. Paired `full − no_urgency` difference is **$-\$0.009371 \pm \$0.004401$** ($t = -4.4568$, **$p = 0.00027$**; 17 of 20 per-seed differences negative). Thus urgency significantly **reduces effective cost per measured task by ~\$0.0094** in the balanced 1.10× weekly envelope scenario.
- **Utility v2:** paired difference $+0.42 \pm 0.61$ ($p = 0.1655$); **not statistically significant**.
- **Completion %:** paired difference $+0.51 \pm 0.86$ pp ($p = 0.2234$); **not statistically significant**.
- **Expiring-surplus utilized %:** point means are 48.49% (full) vs. 49.80% (no urgency); paired difference $-1.31 \pm 6.23$ pp ($p = 0.6640$); **no significant difference in surplus utilization under balanced envelopes**.

Why does balanced load show higher surplus utilization in raw point terms for no urgency and non-significant utility gain? Under 1.10× balanced weekly envelopes, weekly load is spread relatively evenly across pools and natural consumption already burns much of the projected surplus, leaving limited *at-risk* surplus for a routing bonus to redirect (and the simulator's surplus denominator `total_surplus_at_risk` is computed against baseline natural consumption with matching actual-USD accounting, so shifting *where* surplus is burned does not necessarily increase total surplus ratio). Asymmetric, expiring-tranche stress (where surplus is concentrated in a specific pool with a hard midpoint expiry and finite alternative capacity) is tested directly in Layer 2 Experiment 2 (Section 6.3), where surplus utilization rises sharply from 7.7% to 85.9% and from 15.5% to 94.5% with the urgency discount enabled. Even there, we report in Section 6.3 that paired per-seed EC/resolve differences between the urgency and no-urgency arms are not individually significant at $\alpha = 0.05$.

---

## 6. External Public Benchmark Validation (Layer 2 — `CodeRouterBench`)

### 6.1 Benchmark Setup, Online Estimator, and Metrics

We evaluate on public Hugging Face dataset `Lance1573/CodeRouterBench` using the long-format per-task model results CSVs for splits `ood176` ($N = 176$ agentic repository-level tasks; binary `resolved` score) and `id_test` ($N = 2{,}919$ single-turn coding tasks; dataset `score`). All evaluations run offline with **zero API calls** and **20 paired shuffled task-order seeds (seeds 0–19)** using common random numbers (identical task permutation per seed shared by all policies and all $B$ values). The eight benchmark models map to six provider pools in Exp 2 (Table 6.1).

**Table 6.1. Benchmark models, provider pools, and `models.json` token list prices used for tier/price prior initialization.**

| Provider pool | Model label | Tier | Input USD / 1M tokens | Output USD / 1M tokens |
|---|---|---|---:|---:|
| Anthropic | `claude-opus-4-6` | premium | $5.00 | $25.00 |
| Anthropic | `claude-sonnet-4-6` | high | $3.00 | $15.00 |
| OpenAI | `gpt-5.4` | high | $2.50 | $15.00 |
| Zhipu | `glm-5` | low | $0.80 | $3.00 |
| Moonshot | `kimi-k2.5` | mid | $0.01 | $2.90 |
| MiniMax | `MiniMax-M2.7` | mid | $1.00 | $3.00 |
| Alibaba | `Qwen3-Max` | mid | $0.34 | $1.38 |
| Alibaba | `qwen3.5-plus` | low | $0.11 | $0.66 |

**Evaluation metrics.** For task $t$ and model $m$, realized benchmark Expected Cost is

$$\text{EC}(t, m) = \text{cost\_usd}(t, m) + \bigl(1 - \text{score}(t, m)\bigr) \cdot B,$$

with bad-outcome weight $B = \$3.0$ on `ood176` (matching `bad_outcome_usd = 3.0`) and $B = \$1.0$ on `id_test` (matching `bad_outcome_usd = 1.0`). Pass/Resolve % is $100 \times \frac{1}{N}\sum_t \text{score}(t, m_t)$. Cumulative Regret is $\sum_{t=1}^{N} [\text{EC}(t, m_t) - \text{EC}(t, m_t^*)]$ against the hindsight per-task EC oracle $m_t^* = \arg\min_m \text{EC}(t, m)$. `Cost vs Opus` is $100 \times (\text{Cost}_{\text{policy}} / \text{Cost}_{\text{static opus}} - 1)$, so negative values indicate cheaper total spend than always routing to Opus 4.6.

**Online router hyperparameters (no neural training).**

- **Global prior:** Beta prior with concentration $\alpha_0 + \beta_0 = 4$ (`alpha0 = beta0 = 2` strength in source notation) centered at a prior mean pass rate $p_{0,m}$ derived from `models.json` tier and relative blended token price, plus a running mean observed cost per model.
- **Hierarchical shrinkage:** for domain/task-category $d$ and model $m$,
  $$\hat{p}(d, m) = \frac{S_{d,m} + \kappa \cdot \hat{p}_{\text{glob},m}}{N_{d,m} + \kappa}, \qquad \kappa = 5.0,$$
  with analogous hierarchical shrinkage applied to running mean cost (`cost_hat`). `Hierarchical EC (Ours)` and `Online EC (Global EB)` share the online Beta/bucket update framework, differing in domain-level shrinkage (domain-conditioned `Hierarchical EC` vs global-only `Online EC`).
- **Trial credit:** cold-start trial credit of $0.10 \cdot B$ USD is subtracted from $\widehat{\text{EC}}$ for models with global observation count $n < 5$, mirroring live `auto_trial` (`max_n = 5`).
- **Statistics:** cells report mean ± 95% Student-$t$ CI across the 20 seeds ($\bar{x} \pm t_{0.975, 19} \, s / \sqrt{20}$). Paired tests are two-sided Student $t$-tests on per-seed differences using identical task permutations. Degenerate zero-variance differences report `t = null` with an explicit $p$-value and `degenerate_zero_var = true` in JSON. Column `p (EC vs ours)` is the paired $p$-value on Mean EC against `Hierarchical EC (Ours)`.

### 6.2 Experiment 1: Unconstrained Pay-Per-Token Streaming

In Experiment 1 there are no subscription quotas or cooldowns: routers stream tasks in shuffled order and choose among all 8 models using online estimates.

**Table 6.2A. Experiment 1 on `ood176` ($N = 176$, $B = \$3.0$, 20 seeds; cheapest static model `kimi-k2.5`; verbatim from `paper/tables_external.md` Table E1).**

| Policy | Pass % (mean ± 95% CI) | Total Cost USD | Cost vs Opus | Mean EC (USD) | Cum. Regret (USD) | Resolved / USD | p (EC vs ours) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Oracle (hindsight EC) | 77.84 ± 0.00 | 20.59 ± 0.00 | -89.4% | 0.7817 ± 0.0000 | 0.00 ± 0.00 | 6.655 | 9.0e-11 |
| Static Opus 4.6 | 63.64 ± 0.00 | 194.91 ± 0.00 | +0.0% | 2.1983 ± 0.0000 | 249.32 ± 0.00 | 0.575 | 3.2e-14 |
| Static GPT-5.4 | 64.20 ± 0.00 | 18.27 ± 0.00 | -90.6% | 1.1777 ± 0.0000 | 69.68 ± 0.00 | 6.186 | 0.0019 |
| Static Cheapest (kimi-k2.5) | 19.89 ± 0.00 | 1.46 ± 0.00 | -99.2% | 2.4117 ± 0.0000 | 286.88 ± 0.00 | 23.933 | 5.6e-16 |
| Round Robin | 41.99 ± 1.22 | 52.29 ± 2.95 | -73.2% | 2.0375 ± 0.0397 | 221.00 ± 6.99 | 1.433 | 2.9e-12 |
| Online EC (Global EB) | 58.41 ± 3.51 | 21.97 ± 1.92 | -88.7% | 1.3726 ± 0.1048 | 103.99 ± 18.44 | 4.802 | 0.0806 |
| **Hierarchical EC (Ours)** | **59.60 ± 3.15** | **21.44 ± 1.74** | **-89.0%** | **1.3338 ± 0.0905** | **97.16 ± 15.93** | **4.966** | — |

**Table 6.2B. Experiment 1 on `id_test` ($N = 2{,}919$, $B = \$1.0$, 20 seeds; cheapest static model `Qwen3-Max`; verbatim from `paper/tables_external.md` Table E2).**

| Policy | Pass % (mean ± 95% CI) | Total Cost USD | Cost vs Opus | Mean EC (USD) | Cum. Regret (USD) | Resolved / USD | p (EC vs ours) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Oracle (hindsight EC) | 60.02 ± 0.00 | 5.43 ± 0.00 | -84.0% | 0.4017 ± 0.0000 | 0.00 ± 0.00 | 322.783 | 1.3e-18 |
| Static Opus 4.6 | 43.83 ± 0.00 | 34.02 ± 0.00 | +0.0% | 0.5733 ± 0.0000 | 501.14 ± 0.00 | 37.609 | 0.0012 |
| Static GPT-5.4 | 42.21 ± 0.00 | 16.57 ± 0.00 | -51.3% | 0.5835 ± 0.0000 | 530.96 ± 0.00 | 74.357 | 7.8e-06 |
| Static Cheapest (Qwen3-Max) | 39.67 ± 0.00 | 1.53 ± 0.00 | -95.5% | 0.6038 ± 0.0000 | 590.16 ± 0.00 | 755.836 | 2.1e-09 |
| Round Robin | 39.31 ± 0.22 | 14.57 ± 0.14 | -57.2% | 0.6119 ± 0.0022 | 613.78 ± 6.32 | 78.772 | 3.2e-10 |
| Online EC (Global EB) | 41.90 ± 0.76 | 23.27 ± 4.51 | -31.6% | 0.5890 ± 0.0063 | 546.85 ± 18.53 | 81.831 | 1.4e-05 |
| **Hierarchical EC (Ours)** | **44.87 ± 0.95** | **14.88 ± 2.67** | **-56.3%** | **0.5564 ± 0.0094** | **451.59 ± 27.38** | **107.768** | — |

![Figure 5: CodeRouterBench unconstrained frontier and quota stress test](../figures/fig5_coderouterbench.png)

**Figure 5.** **(A)** Unconstrained streaming cost–pass frontier on `ood176` ($B = \$3$): static per-model operating points, static Pareto frontier, Online EC (Global EB), Hierarchical EC (Ours), and the hindsight per-task minimum-EC Oracle. **(B)** Multi-subscription quota stress test with 35% pool envelopes on `ood176` and `id_test`, showing Effective Resolve % and Quota-Blocked % for baseline, no-urgency, and full policies.

**Honest reading of Experiment 1.**

- **On `id_test` ($N = 2{,}919$), Hierarchical EC is the strongest online policy on Mean EC.** It achieves 44.87% pass, the highest pass rate among non-oracle policies (slightly above Static Opus 43.83%, whose pass advantage is not significant in the paired JSON test: pass $\Delta$, $p = 0.033$ unadjusted for multiple comparisons in favor of Opus at +1.04 pp, while Opus costs \$34.02 vs. \$14.88 and loses on Mean EC $p = 0.0012$), and beats Static GPT-5.4 ($p = 7.8\times10^{-6}$ on EC, with both higher pass 44.87% vs. 42.21% and lower cost \$14.88 vs. \$16.57), Static Cheapest ($p = 2.1\times10^{-9}$), Round Robin ($p = 3.2\times10^{-10}$), and Online EC (Global EB) ($\text{EC } 0.5564$ vs. $0.5890$, $p = 1.4\times10^{-5}$). Only the hindsight Oracle is better (Mean EC 0.4017, $p = 1.3\times10^{-18}$).
- **On `ood176`, a hindsight-strong static model dominates.** `Static GPT-5.4` reaches **64.20% pass at \$18.27 total cost and Mean EC 1.1777**, beating Hierarchical EC on raw pass (+4.60 pp over 59.60%), on dollar cost (\$18.27 vs. \$21.44), and on Mean EC (1.1777 vs. 1.3338, paired EC difference in favor of Static GPT-5.4 with **$p = 0.0019$**). Static GPT-5.4 sits directly on the static Pareto frontier (`kimi-k2.5` at \$0.0083/task → `Qwen3-Max` at \$0.0239/task, 32.95% pass → `gpt-5.4` at \$0.1038/task, 64.20% pass → Opus at higher cost with lower pass), making an unusually strong fixed choice on this small split. Hierarchical EC does beat Static Opus decisively on cost (−89.0% spend) and Mean EC ($p = 3.2\times10^{-14}$) while giving up 4.04 pp raw pass (59.60% vs. 63.64%).
- **Hierarchical vs. global-only shrinkage on `ood176` is not significant.** Hierarchical EC's Mean EC 1.3338 vs. Online EC (Global EB) 1.3726 gives $p = 0.0806$ (> 0.05), and CIs overlap ($\pm 0.0905$ vs. $\pm 0.1048$). On `id_test`, where the sample is 16.6× larger, domain-level shrinkage shows a clear significant gain ($p = 1.4\times10^{-5}$).
- **Metric caveat on `Resolved / USD`.** Ultra-cheap models post very high resolved-per-dollar ratios (e.g., `kimi-k2.5` at 23.933 and `Qwen3-Max` at 755.836) because their denominator is tiny despite low absolute resolution (19.89% and 39.67% pass). This ratio metric should not be read as preference for routing all traffic to the cheapest model.

**Quality–cost weight sensitivity ($B \in \{0.5, 1.0, 3.0, 10.0\}$).** Table 6.2C summarizes Mean EC from Table E4 across all four bad-outcome weights (oracle recomputed per $B$). On `id_test`, Hierarchical EC achieves the lowest Mean EC of all non-oracle policies at **every** $B$. On `ood176`, `Static GPT-5.4` maintains lower Mean EC than Hierarchical EC at every $B$, confirming that the `ood176` single-model dominance is not an artifact of $B = 3.0$.

**Table 6.2C. Mean EC sensitivity to bad-outcome weight $B$ (mean across 20 seeds; from `paper/tables_external.md` Table E4).**

| Split | Policy | Mean EC @ B=0.5 | Mean EC @ B=1.0 | Mean EC @ B=3.0 | Mean EC @ B=10.0 |
|---|---|---:|---:|---:|---:|
| ood176 | Oracle (hindsight EC) | 0.1769 | 0.3068 | 0.7817 | 2.2592 |
| ood176 | Static Opus 4.6 | 1.2893 | 1.4711 | 2.1983 | 4.7438 |
| ood176 | Static GPT-5.4 | **0.2828** | **0.4617** | **1.1777** | **3.6833** |
| ood176 | Static Cheapest | 0.4089 | 0.8094 | 2.4117 | 8.0197 |
| ood176 | Round Robin | 0.5872 | 0.8772 | 2.0375 | 6.0982 |
| ood176 | Online EC (Global EB) | 0.3811 | 0.6383 | 1.3726 | 4.2948 |
| ood176 | **Hierarchical EC (Ours)** | 0.3940 | 0.6148 | 1.3338 | 4.2795 |
| id_test | Oracle (hindsight EC) | 0.2017 | 0.4017 | 1.2012 | 3.9995 |
| id_test | Static Opus 4.6 | 0.2925 | 0.5733 | 1.6967 | 5.6284 |
| id_test | Static GPT-5.4 | 0.2946 | 0.5835 | 1.7393 | 5.7844 |
| id_test | Static Cheapest | 0.3022 | 0.6038 | 1.8104 | 6.0336 |
| id_test | Round Robin | 0.3085 | 0.6119 | 1.8258 | 6.0743 |
| id_test | Online EC (Global EB) | 0.2987 | 0.5890 | 1.7682 | 5.8257 |
| id_test | **Hierarchical EC (Ours)** | **0.2799** | **0.5564** | **1.6269** | **5.3711** |

### 6.3 Experiment 2: Multi-Subscription Provider Quota Stress Test

Experiment 2 maps the 8 models onto the **6 provider pools** of Table 6.1 and imposes subscription-like rolling budget envelopes, cooldown locks, and an expiring surplus tranche.

**Budget envelopes and hindsight normalization.** Each pool receives burst budget

$$\text{Budget}_p = 0.35 \times N \times \overline{c}_{\text{pool}}, \qquad \overline{c}_{\text{pool}} = \frac{1}{|\mathcal{M}_p|} \sum_{m \in \mathcal{M}_p} \operatorname{mean}_{t \in \text{split}} \text{cost\_usd}(t, m),$$

i.e., **35% of the split-average dollar cost** of serving all $N$ tasks on pool $p$'s models at average model cost. Each pool's nominal envelope corresponds to approximately **61.6 pool-average-cost tasks** on `ood176` and **1,021.65 pool-average-cost tasks** on `id_test`. Thus no single pool can serve 100% of a burst. These envelopes are **hindsight-normalized stress-test budgets**: computed once offline from split-average model costs and held **identical for all policies**. Online policies never access these split means when routing. On `ood176`, pool budgets are: Anthropic $58.6816, OpenAI $6.3935, Zhipu $13.3854, Moonshot $0.5118, MiniMax $6.4507, Alibaba $1.8235. On `id_test` they are: Anthropic $10.3355, OpenAI $5.8000, Zhipu $5.8305, Moonshot $0.8200, MiniMax $5.2404, Alibaba $1.1410.

**Zero realized-cost lookahead and in-flight settlement.** A pool is eligible (not in cooldown) iff `remaining_budget[p] > 0` (or, for the expiring pool pre-reset, `remaining_surplus > 0 or remaining_budget[p] > 0`). Eligibility checks and model selection use **only** online historical estimates ($\hat{p}$, $\widehat{\text{cost}}$), pool cooldown status, and remaining surplus headroom; **never the current task's realized `costs[m]`**. After routing, the in-flight call executes and settles its realized cost $c$ against active `remaining_surplus` first (when pre-reset on the expiring pool) and then `remaining_budget[p]`, clamping balances at $0.0$. Crossing the cap locks the pool into cooldown **for subsequent tasks**, matching real 5-hour subscription windows where an in-flight call cannot be un-spent.

- `overrun_usd` accumulates $\max(0, \text{residual\_cost} - \text{available\_budget\_before\_settlement})$ over in-flight settlements (cost that overflowed a pool's remaining envelope before the lock took effect).
- If no pool is eligible, or a quota-oblivious router selects a pool in cooldown, the task is **quota-blocked**: `score = 0`, `cost = 0`, Effective EC = $B$. `Eff. Resolve %` and `Eff. Mean EC` average over **all** $N$ tasks (including blocked tasks receiving $B$ penalty), and `Total Eff. Cost USD` sums realized spend over executed (non-blocked) tasks.

**Expiring surplus.** Pool `Zhipu` (`glm-5`) holds an additional expiring surplus tranche $\text{Surplus}_{\text{exp}} = \text{Budget}_{\text{Zhipu}}$ ($\$13.3854$ on `ood176`, $\$5.8305$ on `id_test`), active **only in the first half** $[0, \lfloor N/2 \rfloor)$ and settled before normal Zhipu pool budget. Unused surplus **expires to 0 at the midpoint reset**; normal remaining Zhipu budget remains available in the second half (unless already depleted by in-flight overflow). Expiring Surplus Utilized % is $100 \times \text{surplus\_burned\_before\_reset} / \text{Surplus}_{\text{exp}}$.

**Policies and urgency formula.**

- `Static Priority Fallback` follows the fixed ladder `gpt-5.4 → claude-opus-4-6 → claude-sonnet-4-6 → glm-5 → MiniMax-M2.7 → Qwen3-Max → qwen3.5-plus → kimi-k2.5`, restricted to non-cooldown pools (with fallback skipping cooled pools).
- `Fleet EC (quota-oblivious)` routes by our online EC without pool cooldown avoidance, exposing whether EC quality/cost estimation alone suffices under quota caps (it does not: it ignores caps).
- `Fleet Quota-EC (no urgency)` is the exact paired ablation of `Fleet Quota-EC` with the expiring-surplus urgency discount set to zero.
- `Fleet Quota-EC (Ours)` applies the self-stabilizing proportional urgency discount to estimated EC of expiring-pool models in window 1 (quoted verbatim):
  $$\text{discount\_frac} = 0.5 \cdot \operatorname{clamp}\bigl(10.0 \times (\text{surplus\_frac} - \text{time\_frac}),\; 0,\; 1\bigr),$$
  active only when surplus burn lags the linear window schedule (pace gain 10.0, maximum discount fraction 0.5, i.e., up to a 50% reduction in estimated EC for expiring-pool candidates when lagging schedule).

**Table 6.3a. Experiment 2 results (verbatim from `paper/tables_external.md` Table E3a; 20 paired seeds).**

| Split | Policy | Eff. Resolve % | Quota-Blocked % | Total Eff. Cost USD | Expiring Used % | Eff. Mean EC | Overrun USD |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ood176 | Static Opus (quota-oblivious) | 20.80 ± 1.45 | 67.76 ± 1.56 | 59.67 ± 0.64 | 0.0 ± 0.0 | 2.7151 ± 0.0442 | 0.9841 |
| ood176 | Static GPT-5.4 (quota-oblivious) | 22.98 ± 1.34 | 64.55 ± 1.34 | 6.49 ± 0.05 | 0.0 ± 0.0 | 2.3474 ± 0.0400 | 0.1008 |
| ood176 | Static Priority Fallback | 56.48 ± 1.23 | 0.00 ± 0.00 | 80.27 ± 0.84 | 0.0 ± 0.0 | 1.7618 ± 0.0379 | 1.8655 |
| ood176 | Fleet EC (quota-oblivious) | 27.36 ± 2.23 | 51.48 ± 2.90 | 11.98 ± 1.78 | 4.0 ± 2.7 | 2.2473 ± 0.0664 | 0.0715 |
| ood176 | Round Robin (quota skip) | 41.99 ± 1.22 | 0.00 ± 0.00 | 52.29 ± 2.95 | 16.8 ± 3.6 | 2.0375 ± 0.0397 | 0.0000 |
| ood176 | Fleet Quota-EC (no urgency) | 48.01 ± 2.49 | 0.00 ± 0.00 | 38.38 ± 7.51 | 7.7 ± 4.1 | 1.7778 ± 0.0569 | 0.3711 |
| ood176 | **Fleet Quota-EC (Ours)** | **48.98 ± 1.70** | **0.00 ± 0.00** | **34.40 ± 4.88** | **85.9 ± 11.6** | **1.7261 ± 0.0451** | **0.1419** |
| id_test | Static Opus (quota-oblivious) | 13.21 ± 0.41 | 69.78 ± 0.51 | 10.35 ± 0.01 | 0.0 ± 0.0 | 0.8715 ± 0.0041 | 0.0122 |
| id_test | Static GPT-5.4 (quota-oblivious) | 14.52 ± 0.35 | 65.55 ± 0.66 | 5.81 ± 0.00 | 0.0 ± 0.0 | 0.8568 ± 0.0035 | 0.0059 |
| id_test | Static Priority Fallback | 41.35 ± 0.13 | 0.00 ± 0.00 | 21.99 ± 0.11 | 0.0 ± 0.0 | 0.5940 ± 0.0013 | 0.0182 |
| id_test | Fleet EC (quota-oblivious) | 36.75 ± 2.91 | 18.27 ± 6.38 | 11.90 ± 2.11 | 15.4 ± 9.7 | 0.6366 ± 0.0288 | 0.0058 |
| id_test | Round Robin (quota skip) | 39.31 ± 0.22 | 0.00 ± 0.00 | 14.57 ± 0.14 | 18.0 ± 0.3 | 0.6119 ± 0.0022 | 0.0000 |
| id_test | Fleet Quota-EC (no urgency) | 44.00 ± 0.77 | 0.00 ± 0.00 | 14.57 ± 1.62 | 15.5 ± 9.7 | 0.5649 ± 0.0076 | 0.0103 |
| id_test | **Fleet Quota-EC (Ours)** | **44.16 ± 0.90** | **0.00 ± 0.00** | **15.93 ± 1.81** | **94.5 ± 2.1** | **0.5638 ± 0.0090** | **0.0072** |

**Table 6.3b. Paired comparisons of `Fleet Quota-EC (Full)` vs. baselines (verbatim from `paper/tables_external.md` Table E3b; deltas are Ours − Baseline across 20 paired seeds).**

| Split | Baseline | Δ Eff. Resolve (pp): Ours − Baseline | p (Resolve) | Δ Eff. Mean EC: Ours − Baseline | p (Mean EC) |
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

**Trade-offs and honest conclusions.**

1. **Quota awareness is essential; EC quality/cost estimation alone is not.** Quota-oblivious policies suffer massive quota blocking: Static Opus is blocked on **67.76%** (`ood176`) and **69.78%** (`id_test`) of tasks, Static GPT-5.4 on 64.55% / 65.55%, and even `Fleet EC (quota-oblivious)` is blocked on **51.48%** (`ood176`) and **18.27%** (`id_test`) because its preferred cheap/high-EC models hit pool caps and cool down. `Fleet Quota-EC` achieves **0.00% quota-blocked tasks on both splits** by respecting cooldown eligibility and routing around exhausted envelopes.
2. **On `ood176`, Static Priority Fallback wins raw resolve at 2.33× cost, with non-significant Mean EC difference.** Static Priority Fallback achieves **56.48%** effective resolve versus our **48.98%**: paired $\Delta$ resolve $= -7.50 \pm 2.12$ pp ($p = 5.2\times10^{-7}$), a statistically significant raw resolve disadvantage. However, Static Priority Fallback spends **\$80.27 vs. \$34.40** (**2.33×** our dollar cost), burns **0.0%** of expiring surplus (it exhausts higher-ladder budget before touching surplus productively or never prioritizes surplus burn), incurs the highest overrun (\$1.8655 vs. \$0.1419), and has *worse* point Mean EC (**1.7618 vs. 1.7261**). The paired Mean EC difference $-0.0356 \pm 0.0515$ is **not statistically significant** ($p = 0.1643$). Therefore on `ood176` quota stress we do **not** claim superiority over Static Priority Fallback on Mean EC; rather, we trade 7.50 pp of raw resolve for a 57.1% reduction in dollar spend and expiring-tranche utilization, at comparable risk-adjusted EC. Why does Static Priority Fallback cost \$80.27 when quota-blocked cost is zero? Because it preferentially consumes expensive Anthropic/OpenAI envelopes early and pays their high realized task costs for the large share of tasks it does execute; when its preferred pools cool down it falls down the ladder to cheaper models, but early heavy spend dominates total cost.
3. **On `id_test`, `Fleet Quota-EC` beats Static Priority Fallback on both resolve and cost/EC.** Paired resolve improves by **+2.81 ± 0.91 pp ($p = 3.2\times10^{-6}$)** while Mean EC drops by **−0.0302 ± 0.0090 ($p = 1.1\times10^{-6}$)** (0.5638 vs. 0.5940). Dollar spend drops from **\$21.99 to \$15.93** (−27.6%), and overrun is lower (\$0.0072 vs. \$0.0182). On both splits, Fleet Quota-EC also decisively beats Round Robin (quota skip), Static GPT-5.4, and Fleet EC (quota-oblivious) on Mean EC and resolve (Table 6.3b, all $p \le 0.0001$).
4. **Expiring-surplus utilization jumps dramatically with urgency.** Relative to its exact no-urgency ablation, adding the urgency discount raises expiring surplus utilization from **7.7% to 85.9%** on `ood176` (+78.2 pp point difference) and from **15.5% to 94.5%** on `id_test` (+79.0 pp point difference). This shows the anti-spoilage mechanism on an asymmetric expiring tranche, contrasting with the flat utilization ablation result in `fleet-sim`'s balanced 1.10× envelope. It also shifts task allocation toward GLM-5 during window 1 while surplus headroom remains, keeping Mean EC low.
5. **Urgency ablation EC/resolve deltas in Exp 2 are favorable in point sign but not individually significant.** Compared with `Fleet Quota-EC (no urgency)`, full urgency has $\Delta$ resolve $+0.97$ pp ($p = 0.4145$) and $\Delta$ Mean EC $-0.0516$ ($p = 0.0996$) on `ood176`, and $+0.16$ pp ($p = 0.7594$) / $-0.0011$ ($p = 0.8312$) on `id_test`. Hence urgency's strong *surplus-burn* effect (85.9% vs. 7.7%) is achieved without a statistically significant penalty to task quality or Mean EC, rather than by proven large EC improvements over the no-urgency arm in this particular stress setup. On `id_test`, full urgency spends \$15.93 vs. \$14.57 for no urgency (point difference +\$1.36), again with non-significant paired EC difference ($p = 0.8312$).

### 6.4 Upstream Provenance and Statistical Caveats

All Layer 2 numbers must be interpreted subject to the following provenance conditions (documented in `paper/tables_external.md` and `data/coderouterbench_results.json` `provenance`):

1. **Canonical model label mappings (`new64`).** Model names are `Lance1573/CodeRouterBench` benchmark-canonical labels from `models.json` and the CSV `model` column, including upstream **`new64` canonical model mappings** in `ood176`. Per-row `source_model` strings are **not** substituted. If upstream mappings group or rename underlying model variants, our per-model estimates inherit those canonical groupings.
2. **Dataset-reported costs (`token_log_pricing`).** Dollar figures are dataset-reported `cost_usd` values as published, not re-priced from raw token logs or converted to subscription amortized cost.
3. **Missing-token zero-cost cells.** The upstream release reports **42 missing-token records in `id_test`**, which appear in the long CSV as **42 zero-cost (`cost_usd = 0`) model cells, all with `score = 0.0`**. We retain these dataset-reported costs as published rather than dropping or imputing them. (They penalize EC via the $B$ bad-outcome term while contributing $0 to dollar cost; 42 rows is 1.44% of `id_test` $N = 2{,}919$.)
4. **Hindsight-selected `static_cheapest`.** `Static Cheapest` is selected using test-set cost hindsight (minimum split-mean cost model: `kimi-k2.5` on `ood176`, `Qwen3-Max` on `id_test`). It is an oracle-selected static reference, not an online-deployable prior.
5. **Hindsight-normalized stress envelopes in Exp 2.** Pool budgets $\text{Budget}_p = 0.35 N \bar{c}_p$ use offline split-average costs. This is a fixed stress-test design choice (identical across policies, never exposed to online routers), not an estimate of an operator's real dollar-denominated 5-hour subscription cap, and subscription caps in production are denominated in provider quota units rather than USD.
6. **Permutation-conditional confidence intervals.** The 95% CIs quantify **stream-order permutation uncertainty conditional on the fixed benchmark tasks**; they do **not** capture task-sampling generalization to new task populations. Consequently, non-adaptive static policies have exact **0.00 CI width** on every metric because task order does not change their aggregate sum. Degenerate zero-variance paired differences report `t = null` with explicit $p$ in JSON. Layer 2 also tests a single-step (or per-task outcome-only) benchmark: it validates hierarchical online $\hat{p}$/cost learning and rolling-window pool allocation, not multi-step agent timeout survival, session KV-cache warmth, or cross-family reviewer loops, none of which exist as columns in `CodeRouterBench`.

---

## 7. Limitations and Threats to Validity

### 7.1 Absence of a Native Multi-Subscription + Multi-Role Public Benchmark

No public benchmark currently combines **(i)** multi-role agent workloads (scouting, coding, review, advising) with **(ii)** multiple subscription plans carrying rolling 5-hour burst windows, 7-day expiring quotas, shared accounts, and reset credits, and **(iii)** paired deterministic verification of public versus hidden test behavior to measure overclaiming. Our three layers approximate this space from complementary sides: production telemetry has real subscription state and multi-role traffic but limited randomized control and partial ground-truth labels; `fleet-sim` has exact ground-truth control and quota mechanics but relies on calibrated survival/cache/overclaim assumptions; `CodeRouterBench` has public ground-truth task scores and real model outcomes but only simulated 35% budget envelopes and no runtime survival or KV sessions.

This report evaluates the three offline and production layers described above and does not report live paid-API benchmark executions; only the offline unit self-tests of the bundled harness scripts (including `scripts/sandbox_eval.py`) are executed by `reproduce.sh`.

### 7.2 v1 Modeling Assumptions and Calibration Boundaries

Code and formula review of `agent-routing.py` identifies six modeling assumptions and calibration boundaries in the v1 implementation. We document them explicitly so readers do not over-interpret EC point estimates as fully calibrated monetary expectations.

1. **Timeout cutoff horizon vs. dynamic-planner extension.** Live `_score` prices timeout risk at `effective_timeout_s` (`risk_budget` $= S(\mathcal{B})$), computes expected occupancy capped at `budget`, and splits `rework` vs. `timeout` using $f_{\mathcal{B}}$ and $r_{\mathcal{B}}$, whereas `_score`'s auxiliary `Loss` uses horizon $H = \min(D_{\text{eff}}, \mathcal{B})$, and the live dynamic planner may extend active runs beyond the initial base timeout up to a 900 s ceiling. Thus EC's `timeout` segment models a cutoff at `effective_timeout_s` rather than the actual survival-weighted duration of the dynamic extension policy.
2. **Executor scoring with exogenous inspector/rescue cost.** Current candidate scoring evaluates each executor independently using an exogenous `escalation_base_cost` (rescue cost on failure/timeout) and `bad_outcome_usd`, without jointly selecting and pricing the pair `(executor, inspector)`. Inspector subscription shadow price $\lambda_{\text{inspector}}$, cross-family cache warmth, review latency, and the probability that an inspector catches a defect before it ships (and triggers a bounded R2 repair) are not co-optimized in one objective. Moreover, `burn_guard` in default routing configuration is set to `"mode": "shadow"` with `economic_action: "warn"` and `inspector_min_tier: 4`, so guard recommendations do not directly alter live EC ranking.
3. **Step-function burst multipliers.** `lambda_normal` is a step function of pool state and burst flags ($1.0 \to 1.8 \to 2.6$), and `window_5h_rem_pct < 50.0` is a discrete threshold for `burst_guarded`. Near 50% remaining 5-hour headroom, a tiny telemetry fluctuation flips $\lambda$ by 80%, causing discontinuous ranking swaps and potential pool ping-ponging.
4. **No explicit warm-cache term in live `_score`.** Live `_score` prices `wait` through `expected_occupied_s` and quota via `sub_unit * lambda`, but contains **no explicit warm-cache hit or cold-prefill penalty term** in the candidate score. Cache affinity in production is influenced by session/stickiness heuristics outside `_score`, and in `fleet-sim` it yields the large ablation gap of Table 5.1 (−12.08 Utility when removed). Since cold prefill consumes subscription tokens and adds prefill seconds (calibrated ~11.4–12.1 s TTFT penalty plus token quota drain), omitting it from explicit live EC under-prices pool switching when subscription token caps bind.
5. **Constant-hazard Lomax parametric assumption.** The live runtime model assumes Gamma uncertainty on a **single constant exponential hazard rate**, producing a Lomax posterior predictive with monotonically *decreasing* hazard rate. Coding-agent run durations plausibly exhibit non-monotonic or increasing hazard regimes (early environment/setup stalls vs. sustained late-stage reasoning completions, or a mixture of short and long task types). `fleet-sim` sidesteps this parametric assumption by sampling from empirical Kaplan–Meier curves, so simulator validation does not by itself validate the live Lomax parametric form.
6. **CLI vs. WebUI 30-day amortization mismatch.** Subscription unit cost `sub_amortized_usd` (when `pricing_source == 'subscription_plan'`) and the fallback `base_quota * qw` can diverge from observed 30-day API-equivalent spend reported in the WebUI panel (`observed_30d_api_eq` / `observed_30d_main_api_eq` in `fleet-panel.py`), especially where coarse cached usage buckets or main-session attribution are filtered out (as tested in the panel's spend-alignment self-tests) or when amortization windows lag recent plan upgrades. If $u_{\text{sub}}$ misestimates the true amortized value of pool capacity, $\lambda_{\text{pool}}$ scales around the wrong baseline.

### 7.3 Single-Operator Scope, Selection, and Causal Inference Threats

- **Single-operator workflow and temporal concentration.** All 719 delegated runs come from one operator's orchestration workflow over 13 calendar days (Dec 9–21, 2026; 12 active days, no runs on Dec 20), with heavy daily volume clustering (127 runs on Dec 13; 170 on Dec 15; 52 on Dec 9). Task mix (`project-coding` 52.0%, `review` 31.0%) and model family preferences reflect one operator's repositories and prompts. Generalization to other teams, languages, or subscription mixes is unproven.
- **Non-randomized cutover with staged rollout ramp-up.** The pre/post cutover contrast (20.43% → 1.20%) is a before/after observational comparison, not an A/B randomization. Dynamic timeout was already enabled on 149 runs during Dec 13–17 (partial pre-cutover rollout), and workload mix or task difficulty may have shifted concurrently. Timeouts fell as low as 7.4% on Dec 14 and 11.8% on Dec 15 before cutover and remained low after. Nevertheless, the magnitude (16.96×, $p = 3.1\times10^{-9}$), the mechanistic evidence (41 runs crossed base timeout and finished ok; active-classified timeouts dropped from 75 pre-cutover to 1 post-cutover), and the simulated fixed-vs-dynamic ablation on paired seeds all point in the same direction.
- **Incomplete pricing, cache, and artifact labels.** Pricing is available for 581/719 runs (80.8%), cache telemetry for 579/719 (80.5%), and combined artifact labels for only 226/719 (31.4%; 493 are `unrated` in `combined_counts`). If artifact rating propensity correlates with task complexity or failure suspicion (reviewers are dispatched selectively, not uniformly at random), both naive clean rates and Manski FPCR bounds (whose unverifiable assumptions we bound explicitly) can reflect selection. Reviewer verdicts themselves come from an LLM reviewer rather than an infallible oracle (evidenced by 7/84 cases where the orchestrator is *stricter* than the reviewer and 6 quarantined verdicts in export), so the 22.6% figure measures cross-family reviewer disagreement with orchestrator self-claims, not deterministic test-verified defect rate.
- **Pool heterogeneity and small cells.** Pool `agy` has $n = 4$ (50% timeout, 77.0% median cache hit, 222.1 s median TTFT) and cannot support pool-level conclusions; we exclude it from active simulation calibration. Even larger pools differ in harness (different CLI wrappers `pi`, `omp`, native CLI), which co-varies with model family and makes "model effect" vs. "harness effect" partially confounded.
- **Simulator and stress-test priors.** Several `fleet-sim` parameters are declared defaults rather than directly estimated quantities: cross-pool `cold_hit = 0.15` has `n_cold_obs = 0` in trace cache metadata; cross-family catch rate is fixed at the prior default 0.85 (`paper_default_0.85_cross_family`); `cache_discount = 0.9` and TTL 900 s are scenario constants; and dynamic timeout assumes non-stalled attempts emit heartbeats at least every 300 s with no stochastic heartbeat-gap noise (under which `fixed_900` matches `dynamic_300_900` on Utility). Overclaim conditioning in calibration uses `recent_200` ($12/54 = 22.2\%$) for $P(\text{defective} \mid \text{claimed clean})$ and $7/(84-62) = 0.3182$ for `orchestrator_stricter_rate`, rather than recomputing per pool.

---

## 8. Reproducibility and Artifact Availability

### 8.1 Reproduction Modes (`./reproduce.sh`)

All commands below are run from the repository root using a portable `python3` found on `PATH` (`command -v python3`). `reproduce.sh` creates a temporary scratch directory (`mktemp -d`) exported as `AGY_SCRATCH` and cleans it up via `trap` on exit.

**Fast verification (no regeneration, no API calls):**

```bash
./reproduce.sh --verify-only
```

This mode executes the offline self-test suites for all four pipeline components:

```bash
python3 scripts/export_traces.py --self-test
python3 scripts/fleet_sim.py --self-test
python3 scripts/eval_coderouterbench.py --self-test
python3 scripts/sandbox_eval.py --self-test
```

The `fleet_sim.py` suite includes exact spot checks on `engineering_utility_v2`.

It then verifies that the six committed result artifacts exist and are non-empty: `data/sim_results.json`, `data/coderouterbench_results.json`, `paper/tables.md`, `paper/tables_external.md`, `figures/fig4_fleetsim_ablations.png`, and `figures/fig5_coderouterbench.png`.

**Full offline regeneration (simulation, figures, tables, and benchmark replay):**

```bash
./reproduce.sh --full
```

(`--full` is also the default when running `./reproduce.sh` with no flags.) This mode runs the same self-tests and then:

1. Re-runs the simulator deterministically:
   `python3 scripts/fleet_sim.py --traces data/anonymized_runs.jsonl --out data/sim_results.json --seeds 20 --tasks 500`.
2. Regenerates all figures and `paper/tables.md` via `python3 scripts/generate_figures.py` **if `matplotlib` is importable** in `python3`; otherwise it prints a skip note and continues.
3. Re-runs `python3 scripts/eval_coderouterbench.py` **if local CSVs** `data/external/coderouterbench/ood176_results_long.csv` and `data/external/coderouterbench/id_test_results_long.csv` are present. If they are absent, it prints instructions to fetch them from the public Hugging Face dataset **`Lance1573/CodeRouterBench`** (URL: `https://huggingface.co/datasets/Lance1573/CodeRouterBench`) into that directory, either via `python3 scripts/eval_coderouterbench.py --download` or direct download, then re-run `reproduce.sh`.

### 8.2 Zero-API-Cost Guarantee and Scope of Reproducibility

Reproducing every table and figure in this report requires **zero LLM API calls and zero benchmark inference spend**: `fleet-sim` is a local discrete-event simulator; `CodeRouterBench` evaluation replays published per-task outcomes and `cost_usd` values offline; and figure/table generation reads local JSON/JSONL files. The only steps that would incur live model API spend (running `sandbox_eval.py` in live inference mode against external model endpoints or regenerating production telemetry by delegating new coding tasks) are **not** invoked by either reproduction mode (only their offline `--self-test` suites run in `--verify-only`, and `sandbox_eval.py` is not re-run in benchmark mode by `reproduce.sh` at all).

### 8.3 Privacy Hygiene and OSS Sanitization

Committed anonymized data and code pass repository privacy checks:

- **Trace export stripping.** `scripts/export_traces.py` enforces a `FORBIDDEN_KEYS` set excluding free-text notes/labels and session-identifying fields (including `label`, `note`, `session_key`, `session_id`, `trace_rel`, `stream_rel`, `workspace`, `pid`, `run_id`) from exported workflow/run records, and exports machine-checked summary aggregates.
- **PII audit in summary artifact.** `data/anonymized_summary.json` records `pii_audit: {"passed": true, "hits": 0, "files_scanned": 3}`.
- **Automated OSS hygiene gate.** A read-only hygiene scanner checks all tracked and non-ignored untracked text files for personal home directory prefixes (`/Users/<user>`, `/home/<user>`), hardcoded interpreter paths, non-placeholder email addresses, and private RFC-1918 / CGNAT IPv4 literals outside explicit fixtures or network documentation. Running the scanner over the repository root yields **0 findings and exit status 0**. This report uses only relative repository paths (`../figures/...`, `data/...`, `scripts/...`, `paper/...`) and contains no personal paths, personal emails, session identifiers, or local LAN addresses.

### 8.4 Artifact Index

**Table 8.1. Repository artifact map (paths relative to repository root).**

| Path | Role in this report |
|---|---|
| `data/anonymized_summary.json` | Aggregated Layer 1 telemetry: cutover z-test, pool/role stats, overclaim scopes, FPCR Manski bounds, CLI history, PII audit |
| `data/anonymized_runs.jsonl` | De-identified 719-row run-level input to trace calibration (`--traces` in `reproduce.sh`) |
| `data/sim_results.json` | Full `fleet-sim` outputs: calibration parameters, 6-policy results, paired tests, `no_urgency_ablation`, `quota_pressure_sweep`, `timeout_sweep` |
| `data/coderouterbench_results.json` | Layer 2 metadata, model/pool tables, formulas, provenance flags, Exp 1, Exp 2, and $B$-sensitivity results |
| `paper/tables.md` | Machine-generated Tables 1–4 (dataset, cutover, per-pool, policy ablations) in Markdown and LaTeX |
| `paper/tables_external.md` | Machine-generated Tables E1, E2, E3a, E3b, E4 and provenance/methodology notes for `CodeRouterBench` |
| `figures/fig1_timeout_cutover.png` (and `.pdf`) | Daily timeouts by mode/rate and runs rescued by dynamic extension |
| `figures/fig2_overclaim_and_censoring.png` (and `.pdf`) | Paired cross-family verdicts and Manski FPCR bounds |
| `figures/fig3_cache_and_latency.png` (and `.pdf`) | Per-pool warm KV-cache hit distributions and wall durations |
| `figures/fig4_fleetsim_ablations.png` (and `.pdf`) | Policy ablation bars and fixed-vs-dynamic timeout sweep |
| `figures/fig5_coderouterbench.png` (and `.pdf`) | `ood176` streaming cost–pass frontier and 35%-envelope quota stress results |
| `scripts/export_traces.py`, `scripts/fleet_sim.py`, `scripts/eval_coderouterbench.py` | Trace export/self-test, discrete-event simulator, and offline benchmark replay |
| `scripts/sandbox_eval.py`, `scripts/tasks_bench_sample.json` | Bundled offline, self-tested Docker-isolated dual-track harness and 30-task L1/L2/L3 sample suite; not invoked in live inference mode by `reproduce.sh` |
| `scripts/generate_figures.py`, `reproduce.sh` | Programmatic figure/table generator and top-level verification/reproduction driver |
| `scripts/agent-routing.py` (routing plugin `scripts/` module) | Live routing implementation of Lomax survival, factored $\hat{p}_{\text{clean}}$, $\lambda_{\text{pool}}$ shadow pricing, EC, and `Loss` |

---

## References and Source Identifiers

1. `Lance1573/CodeRouterBench` — public Hugging Face benchmark dataset used in Layer 2 (`ood176` and `id_test` splits; long-format per-model result CSVs and `models.json`), `https://huggingface.co/datasets/Lance1573/CodeRouterBench`.
2. CodeRouterBench / ACRouter — *Agent-as-a-Router: Agentic Model Routing for Coding Tasks*. arXiv:2606.22902. https://arxiv.org/abs/2606.22902.
3. CodeRouteBench — Ziheng Zou, Yijian Zhang, Li Yiyuan, Bingwei Chen, and Haohuan Fu. *CodeRouteBench: A Quality-Constrained Benchmark for Cost-Optimal Model Routing in Coding Assistants*. arXiv:2612.10245. https://arxiv.org/abs/2612.10245.
4. AgentRouter — Rudrendu Kumar Paul and Sourav Nandy. *AgentRouter: Heterogeneous Model Routing for Cost-Optimal Multi-Step Agentic Workflows*. arXiv:2609.22951. https://arxiv.org/abs/2609.22951.
5. RouterWorld — Jinyang Li, Denis Emelin, Simone Tedeschi, et al. *RouterWorld: Scaling Conversational AI with Latency-Aware LLM Routing*. arXiv:2610.26511. https://arxiv.org/abs/2610.26511.
6. ShadowPrefill — Haoran Qiu, Rohan Mahapatra, Rodrigo Fonseca, and Mark Russinovich. *ShadowPrefill: Keeping Your Next Model Warm for Per-Step Model Routing in Agentic LLM Serving*. arXiv:2611.13176. https://arxiv.org/abs/2611.13176.
7. `T3 Code` and `Orca` — open-source GUI worktree orchestration tools for parallel coding-agent sessions.
8. YieldFleet plugin routing and orchestration implementation — `agent-routing.py` (duration/quality evidence, pool overlay, `_score`, `_rank`), `agent-budget.py` and `fleet-panel.py` (quota ledger, loop circuit breaker, observed 30d spend alignment), `fleet_orchestration.py` (`fpcr_success`, `fpcr_bounds` partial identification, review workflow replay), and `defaults/routing.json` (role priors, trial credit, `live_engine`).
