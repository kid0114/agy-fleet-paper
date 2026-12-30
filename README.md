# YieldFleet: Anti-Spoilage Routing for Multi-Subscription Coding Agents

[English](README.md) | [简体中文](README_zh.md)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25654099.svg)](https://doi.org/10.5281/zenodo.25654099)

This repository accompanies the **YieldFleet technical report** on anti-spoilage routing for multi-subscription coding agents. Production telemetry records timeouts falling from **20.43% to 1.20%**, a **91.7%** median warm-cache hit rate, and cross-family review downgrading **22.6%** of reviewed orchestrator-claimed-clean runs. The organizing objective is **perishable-capacity yield management** and **dynamic marginal-utility alignment**, not static token-cutting: match model capability to a task's marginal value under rolling shadow prices before authorized subscription capacity expires. Real-time ledger/dashboard synchronization of worker states, heartbeats, observation-only native Antigravity telemetry, and 5h/7d headroom exposes quality–latency–quota marginal returns, conserving higher-tier usage where lighter, faster, or expiring pools suffice without manual pinning. `Pareto` and `Combos` surface task-specific `orchestrator -> executor -> reviewer` performance and cross-family review advantages; v1 live `_score` automates empirical-Bayes per-role ranking under rolling shadow prices, not joint `(executor, reviewer)` co-optimization ([Section 7.2(2)](paper/report.md#72-v1-modeling-assumptions-and-calibration-boundaries)).

YieldFleet combines rolling-window quota management, anti-spoilage scheduling, survival-aware dynamic timeout control, warm KV-cache affinity, and bounded cross-family review. Right-censored survival analysis estimates execution risk; empirical-Bayes quality estimates and expected-cost scoring balance reliability, waiting, rework, and scarce or expiring capacity. Subscription economics makes unused weekly allowance worthless at reset, while burst exhaustion can impose a hard cooldown rather than a marginal price increase.

The companion artifacts separate observational production evidence, trace-calibrated `fleet-sim` simulation, and **zero-API-cost reproduction on CodeRouterBench**. They document negative results and inference limits alongside gains. YieldFleet's implementation surfaces are the Antigravity plugin `agy-fleet`, standalone CLI `yf` (launcher alias `aw`), and native Pi Package; this repository contains the paper and evaluation artifacts, not the installable routing product.

**Start here:** [Technical report](paper/report.md) · [Production and simulation tables](paper/tables.md) · [External benchmark tables](paper/tables_external.md) · [Reproduction driver](reproduce.sh)

## Paper Structure & Reading Guide

| Part | What to read for |
| --- | --- |
| **Abstract** | System mechanisms, headline findings, and the three evidence layers. |
| **Section 1 — Introduction & Background** | Subscription economics versus metered APIs; timeout, spoilage, cache, and overclaim failure modes. |
| **Section 2 — Related Work & Project Comparison** | Routing benchmarks, step-level routers, serving-layer prefill, and worktree orchestration. |
| **Section 3 — Mathematical Formulation** | Censored Gamma–Exponential/Lomax survival, factored empirical Bayes, rolling shadow prices, expected cost, and bounded review. |
| **Section 4 — Layer 1 Production Telemetry** | Observational timeout cutover, review disagreement, missing-verdict bounds, and warm-cache measurements. |
| **Section 5 — Layer 1b fleet-sim Simulation** | Trace calibration, policy ablations, deadline-matched timeouts, load sensitivity, and urgency ablation. |
| **Section 6 — Layer 2 CodeRouterBench External Validation** | Offline outcome replay, unconstrained routing, quota stress, paired comparisons, and upstream provenance. |
| **Section 7 — Limitations & Threats to Validity** | Single-operator selection, simulator assumptions, and v1 modeling boundaries. |
| **Section 8 — Reproducibility** | Verification modes, dependencies, privacy hygiene, and artifact index. |

For the core argument, read Sections 1 and 3; for evidence, read Sections 4–6 together with Section 7. Machine-generated tables are the numerical source of truth.

## Project & Benchmark Comparison Table

These are **mechanism and scope comparisons**, not head-to-head performance claims. Only CodeRouterBench's published outcome matrix is replayed in this report.

| Project / benchmark | Primary mechanism or evaluation target | Relationship to YieldFleet |
| --- | --- | --- |
| **YieldFleet** | Rolling subscription shadow prices, anti-spoilage allocation, execution survival, pool/session affinity, and cross-family review. | Operator-side capacity yield and lifecycle control across authorized coding-agent subscriptions. |
| **[ACRouter / CodeRouterBench](https://arxiv.org/abs/2606.22902)** | Orchestrator + Verifier + Memory in a Context-Action-Feedback loop; releases CodeRouterBench. | Published task/model costs and scores support our offline replay, not reproduction of ACRouter's agentic loop or subscription/runtime state. |
| **[CodeRouteBench](https://arxiv.org/abs/2612.10245)** | Quality-constrained, lowest-cost substitutability across 2,000 semantics-preserving enterprise coding requests. | Tests capability substitution; YieldFleet additionally values capacity by rolling scarcity and expiry. Distinct from CodeRouterBench. |
| **[AgentRouter](https://arxiv.org/abs/2609.22951)** | Lightweight 12M-parameter classifier for step-level heterogeneous routing over multi-step trajectories. | Within-workflow model choice complements pool-level quota economics and execution supervision. |
| **[RouterWorld](https://arxiv.org/abs/2610.26511)** | Conversational/agentic routing benchmark for quality–latency trade-offs under partial observability. | Complementary evaluation of routing under incomplete information; not replayed here. |
| **[ShadowPrefill](https://arxiv.org/abs/2611.13176)** | Serving-layer speculative prefill uses idle capacity and SLO slack to keep unchosen candidate models warm during per-step switching. | Server-side warming complements, but differs from, client-side pool/session stickiness; YieldFleet does not control provider KV-cache internals. |
| **Metered API gateways — LiteLLM / OpenRouter** | API access, provider abstraction, and routing/fallback for metered model calls. | Complementary access infrastructure; the economic regime studied here is expiring subscription capacity, not static API token prices. |
| **Multi-agent CLI / GUI worktree orchestrators — omp / T3 Code / Orca** | Parallel agent workflows and, in worktree GUIs, isolation and diff review; models typically operator-configured per role/session in omp and T3 Code and, largely, Orca. | Complementary orchestration; YieldFleet synchronizes run/quota state in real time for online per-role ranking and marginal-utility / combinatorial monitoring, conserving higher-tier usage without manual pinning (v1 joint-scoring boundary: Section 7.2(2)). |

See the report's [References and Source Identifiers](paper/report.md#references-and-source-identifiers) for paper titles and supplied author attribution.

## Verified Results & Honest Trade-offs

### Findings

- **Production footprint:** **719 delegated runs**, **58,041 CLI turns**, and **10.56 B tokens**. The delegated-run ledger and wider CLI history are distinct populations, not interchangeable denominators.
- **Timeout survival:** **20.43% → 1.20%**, a **16.96×** reduction; **41 rescued runs** crossed the base timeout and finished successfully. This is an observed cutover association, not a randomized causal estimate.
- **Warm cache and review:** median warm-cache hit **91.7%**; cross-family overclaim **22.6% (14/62)** among reviewed orchestrator-claimed-clean runs. Review disagreement is not deterministic defect ground truth.
- **Trace-calibrated simulation:** full YieldFleet Utility v2 **71.94 ± 1.30**, versus **60.51 ± 1.38** for API-price greedy routing. These are simulator results, not production utility measurements. The committed source label is `AGY Fleet (full)` / `agy_fleet_full`.
- **External replay:** **3,095 CodeRouterBench tasks** across `ood176` and `id_test`, with no new model inference. Against the exact no-urgency ablation, expiring-surplus use rises **7.7% → 85.9%** on `ood176` and **15.5% → 94.5%** on `id_test` under simulated quota stress. This is surplus consumption, not a pass-rate gain.

Sources: [Tables 1–4 and review audit](paper/tables.md), [Tables E1–E4](paper/tables_external.md), and [report Sections 4–6](paper/report.md). Simulation intervals describe seed uncertainty; external intervals describe task-order permutations conditional on fixed tasks, not generalization to new tasks. API-equivalent costs are not actual subscription cash charges.

### Negative results and limits

- **Single-operator, non-randomized cutover:** staged rollout, changing task mix, and selective artifact review limit causal and population-level claims.
- **Higher raw resolve can cost more:** on `ood176` quota stress, Static Priority Fallback resolves **56.48%** versus YieldFleet's **48.98%**, spending **$80.27 versus $34.40** (**2.33×**, as reported in Section 6.3). The Mean EC difference is not statistically significant.
- **No universal routing win:** Static GPT-5.4 dominates Hierarchical EC on `ood176` unconstrained pass, cost, and Mean EC.
- **Non-significant urgency ablation:** balanced-envelope `fleet-sim` utility, completion, and surplus-utilization differences are not significant; external urgency-versus-no-urgency resolve and Mean EC differences are also not significant. Stronger surplus burn is not proof of improved task quality.
- **Timeout comparator matters:** deadline-matched fixed and dynamic timeout policies are statistically indistinguishable on simulated Utility. Warm affinity is not yet an explicit term in live EC scoring, and public outcome replay cannot validate runtime survival, KV sessions, or reviewer loops.

## Zero-API-Cost Reproduction Quickstart

Run from the repository root with `python3` on `PATH` (Python 3.9+).

```bash
# Offline self-tests and non-empty committed-artifact checks; no regeneration.
./reproduce.sh --verify-only

# Self-tests, simulation, and available figure/table/benchmark regeneration.
./reproduce.sh --full
```

Neither mode calls a live LLM API. Verification checks pipeline self-tests and artifact presence; it does **not** regenerate or independently re-derive every reported value.

For complete regeneration:

- Make `matplotlib` importable by `python3`; otherwise figure and production/simulation table generation is skipped.
- Place `ood176_results_long.csv` and `id_test_results_long.csv` in `data/external/coderouterbench/`. If missing, obtain the public [Lance1573/CodeRouterBench dataset](https://huggingface.co/datasets/Lance1573/CodeRouterBench), or run the evaluator's download option, then rerun full reproduction:

  ```bash
  python3 scripts/eval_coderouterbench.py --download
  ./reproduce.sh --full
  ```

  Downloading public benchmark artifacts requires network access, not paid inference. Without local CSVs, the driver skips benchmark regeneration and retains committed results.

Full reproduction writes generated artifacts. It does not collect new production telemetry or run any live-inference evaluation; only the offline self-tests of the bundled scripts are executed. See [Section 8](paper/report.md#8-reproducibility-and-artifact-availability) for scope and provenance.

## Repository Layout

| Path | Contents |
| --- | --- |
| `paper/report.md` | Companion technical report and references. |
| `paper/tables.md` | Generated production and simulation tables, with Markdown and LaTeX versions. |
| `paper/tables_external.md` | Generated CodeRouterBench tables and methodology/provenance notes. |
| `data/anonymized_summary.json`, `data/anonymized_runs.jsonl` | Sanitized production aggregates and run-level calibration inputs. |
| `data/sim_results.json`, `data/coderouterbench_results.json` | Committed simulation and external replay outputs. |
| `data/external/coderouterbench/` | Local public benchmark inputs when downloaded. |
| `figures/` | Report figures in PNG and PDF. |
| `scripts/` | Trace export, simulation, benchmark replay, figure generation, and bundled offline self-test scripts. |
| `reproduce.sh` | Top-level offline verification and regeneration driver. |

Live routing implementation modules discussed in the report belong to the separate YieldFleet implementation repository (`https://github.com/kid0114/yieldfleet`); do not assume they are shipped in this companion checkout.

## Authorized-Use Compliance Boundary

YieldFleet schedules only capacity the operator is authorized to use under their own subscriptions and applicable provider terms. No reverse proxy, API relay, or client fork is used: YieldFleet invokes each operator's own logged-in official CLIs directly. It does **not** share accounts, resell access, bypass rate limits, or evade provider safeguards. Shared-account aliases represent the same underlying authorized capacity and must respect its aggregate limits; they are not independent quota allowances. Operators remain responsible for access permissions, privacy, and provider-policy compliance. Expiring capacity never justifies unauthorized access or prohibited automation.

## Citation

Use the following BibTeX entry to cite the companion technical report and reproduction artifacts:

```bibtex
@misc{yieldfleet2026,
  title        = {{YieldFleet}: Rolling-Window Anti-Spoilage Dynamic Routing
                  \& Execution Survival Control for Multi-Subscription Coding Agents},
  author       = {kid0114},
  year         = {2026},
  howpublished = {Technical Report v1},
  doi          = {10.5281/zenodo.25654099},
  url          = {https://doi.org/10.5281/zenodo.25654099},
  note         = {v1.0.0 snapshot DOI: 10.5281/zenodo.25654100; GitHub: https://github.com/kid0114/agy-fleet-paper; implementation: https://github.com/kid0114/yieldfleet}
}
```
