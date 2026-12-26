# YieldFleet — 多订阅与异构 AI 编程智能体效能调度引擎

[English](README.md) | [简体中文](README_zh.md)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25654099.svg)](https://doi.org/10.5281/zenodo.25654099)

本仓库是 **YieldFleet 技术报告**（*YieldFleet: Anti-Spoilage Routing for Multi-Subscription Coding Agents*）的配套仓库。生产遥测记录显示，动态超时切换后超时率从 **20.43% 降至 1.20%**，热缓存命中中位数达到 **91.7%**，跨家族审查将执行器自称干净的已审运行中的 **22.6%** 降级。YieldFleet 的核心目标是对多订阅编码智能体池做**易逝产能收益管理（perishable-capacity yield management）**与**动态边际效用对齐（dynamic marginal-utility alignment）**：在滚动影子价格下，于订阅额度授权有效期内把模型能力与任务的边际价值匹配起来，充分利用即将重置清零的产能。它是一套面向 5 小时 / 7 天滚动窗口多订阅池的动态产能调度机制，与静态压缩 token 的路由器有本质区别。共享本地账本与仪表盘实时同步工作进程状态、心跳、仅观测的原生 Antigravity 遥测及 5h/7d 余量，展示质量–延迟–配额前沿上的边际收益，在轻量、更快或即将到期的池已足够时节省高阶模型用量，无需手动固定模型。`Pareto` 与 `Combos` 展示不同任务的 `orchestrator -> executor -> reviewer` 组合表现及跨家族审查优势；v1 线上 `_score` 仅在经验贝叶斯与滚动影子价格下自动进行逐角色候选排序，不在单次调用中联合优化 `(executor, reviewer)`（[第 7.2(2) 节](paper/report.md#72-v1-modeling-assumptions-and-calibration-boundaries)）。

YieldFleet 将滚动窗口配额管理、防过期调度（anti-spoilage scheduling）、生存感知动态超时控制、热 KV 缓存亲和与有界跨家族审查结合在一起。右删失生存分析用于估计执行风险，经验贝叶斯质量估计与期望成本（expected-cost）评分共同权衡可靠性、排队等待、返工以及稀缺或即将到期的产能。订阅计费的经济学决定了未用完的周额度在重置时归零，而突发额度耗尽带来的往往是硬性冷却，而非边际价格的小幅上调。

配套材料将三类证据分开呈现：观测性生产证据、基于轨迹校准的 `fleet-sim` 仿真，以及 **CodeRouterBench 上零 API 成本的离线复现**。除正向收益外，仓库同样记录了负面结果与统计推断边界。YieldFleet 的实现形态包括 Antigravity 插件 `agy-fleet`、独立 CLI `yf`（启动别名 `aw`）以及原生 Pi Package。本仓库提供的是论文与评测产物，不包含可安装的路由产品本体。

**从这里开始：** [技术报告](paper/report.md) · [生产与仿真表格](paper/tables.md) · [外部基准表格](paper/tables_external.md) · [复现脚本](reproduce.sh)

## 论文结构与阅读指引

| 部分 | 适合了解的内容 |
| --- | --- |
| **摘要（Abstract）** | 系统机制、核心发现与三层证据体系。 |
| **第 1 节 — 引言与背景** | 订阅计费与按量 API 的差异，超时、额度浪费、缓存与过度声称四类失效模式。 |
| **第 2 节 — 相关工作与项目对比** | 路由基准、步骤级路由器、服务层预填充与工作树（worktree）编排。 |
| **第 3 节 — 数学形式化** | 删失 Gamma–Exponential / Lomax 生存模型、因子化经验贝叶斯、滚动影子价格、期望成本与有界审查。 |
| **第 4 节 — 第一层：生产遥测** | 观测性超时切换、审查分歧、缺失裁决的界限估计与热缓存测量。 |
| **第 5 节 — 第 1b 层：`fleet-sim` 仿真** | 轨迹校准、策略消融、按截止时间对齐的超时对比、负载敏感度与紧急度消融。 |
| **第 6 节 — 第二层：CodeRouterBench 外部验证** | 离线结果回放、无约束路由、配额压力测试、配对比较与上游数据来源。 |
| **第 7 节 — 局限性与有效性威胁** | 单一操作者选择偏差、仿真器假设与 v1 建模边界。 |
| **第 8 节 — 可复现性** | 验证模式、依赖项、隐私清理规范与产物索引。 |

想理解核心论证，建议先读第 1 节和第 3 节。查看证据时，请将第 4–6 节与第 7 节对照阅读。机器生成的表格是所有数值的唯一权威来源。

## 项目与基准对比

下表比较的是**机制与适用范围**，不构成正面性能对比的结论。本报告仅回放了 CodeRouterBench 已公开的结果矩阵。

| 项目 / 基准 | 主要机制或评测目标 | 与 YieldFleet 的关系 |
| --- | --- | --- |
| **YieldFleet** | 滚动订阅影子价格、防过期分配、执行生存建模、池/会话亲和与跨家族审查。 | 在操作者侧对授权的编程订阅做产能收益管理与全生命周期控制。 |
| **[ACRouter / CodeRouterBench](https://arxiv.org/abs/2606.22902)** | 上下文-动作-反馈（Context-Action-Feedback）循环中的编排器 + 验证器 + 记忆，并发布 CodeRouterBench。 | 已公开的单任务/模型成本与得分支持本报告的离线回放，但回放不涉及 ACRouter 的智能体循环复现，也不包含订阅或运行时状态。 |
| **[CodeRouteBench](https://arxiv.org/abs/2612.10245)** | 在 2,000 个语义保持的企业编程请求上，做质量约束下最低成本的可替代性路由。 | 检验能力可替代性。YieldFleet 额外按滚动稀缺度与到期时间评估产能价值。该基准与 CodeRouterBench 是两个不同项目。 |
| **[AgentRouter](https://arxiv.org/abs/2609.22951)** | 用 12M 参数的轻量分类器在多步轨迹上做步骤级异构路由。 | 工作流内部的模型选择，可与池级配额经济管理和执行监督互补。 |
| **[RouterWorld](https://arxiv.org/abs/2610.26511)** | 部分可观测条件下，面向质量–延迟权衡的对话式/智能体路由基准。 | 对信息不完整场景下路由的互补评测，本报告未对其进行回放。 |
| **[ShadowPrefill](https://arxiv.org/abs/2611.13176)** | 服务层推测性预填充，利用闲置产能与 SLO 余量，在逐步切换模型时让未选中的候选模型保持预热。 | 服务端预热与客户端池/会话粘性互为补充，两者所处层级不同。YieldFleet 不控制服务商的 KV 缓存内部机制。 |
| **按量计费 API 网关 — LiteLLM / OpenRouter** | 面向按量模型调用的 API 接入、供应商抽象与路由/回退。 | 互补的接入基础设施。本报告研究的经济形态是到期的订阅产能，API token 静态单价不在这一范畴内。 |
| **多智能体 CLI / GUI 工作树编排器 — omp / T3 Code / Orca** | 并行智能体工作流；工作树 GUI 还提供隔离与 diff 审查。omp、T3 Code 通常由操作者按角色/会话配置模型，Orca 在很大程度上也如此。 | 互补的编排层；YieldFleet 实时同步运行/配额状态，在线逐角色排序并监测边际效用与组合表现，无需手动固定模型即可节省高阶模型用量（v1 联合评分边界见第 7.2(2) 节）。 |

论文标题与所提供的作者署名信息见报告的 [参考文献与来源标识](paper/report.md#references-and-source-identifiers)。

## 已验证结果与真实的权衡

### 主要发现

- **生产规模：** **719 次委派运行**、**58,041 个 CLI 回合**、**105.6 亿（10.56 B）tokens**。委派运行账本与更大范围的 CLI 历史是两个不同总体，分母不可混用。
- **超时与生存：** 超时率从 **20.43% 降至 1.20%**，降低 **16.96×**。**41 次获救运行**跨过基础超时上限后成功完成。这是观测到的切换前后关联，不能作为随机试验的因果估计。
- **热缓存与审查：** 热缓存命中率中位数为 **91.7%**。在执行器自称干净且经审查的运行中，跨家族过度声称率为 **22.6%（14/62）**。审查分歧反映的是模型审查者的判断，不等于确定性的缺陷真值。
- **轨迹校准仿真：** 完整版 YieldFleet Utility v2 为 **71.94 ± 1.30**，按 API 价格贪心路由为 **60.51 ± 1.38**。这些数字来自仿真器，并非生产环境的效用实测。提交表格中的源标签保留为 `AGY Fleet (full)` / `agy_fleet_full`。
- **外部回放：** 在 `ood176` 与 `id_test` 上回放 **3,095 个 CodeRouterBench 任务**，未新增任何模型推理。与严格对应的无紧急度消融相比，在模拟配额压力下，即将到期剩余额度的利用率在 `ood176` 上从 **7.7% 升至 85.9%**，在 `id_test` 上从 **15.5% 升至 94.5%**。这衡量的是剩余额度的消耗，通过率并未因此提高。

数据来源：[表 1–4 与审查审计](paper/tables.md)、[表 E1–E4](paper/tables_external.md) 以及[报告第 4–6 节](paper/report.md)。仿真区间刻画的是随机种子不确定性。外部基准区间刻画的是固定任务集上任务顺序置换的不确定性，不能外推为新任务上的泛化表现。API 等效成本也不代表订阅实际支付的现金费用。

### 负面结果与边界

- **单一操作者、非随机切换：** 分阶段上线、任务构成变化以及有选择的产物送审，都限制了因果推断与总体层面的结论。
- **原始解决率更高可能意味着更高成本：** 在 `ood176` 配额压力测试中，Static Priority Fallback（静态优先级回退）的解决率为 **56.48%**，YieldFleet 为 **48.98%**，但前者花费 **$80.27**、后者花费 **$34.40**，成本比为 **2.33×**（见第 6.3 节）。两者的 Mean EC（平均期望成本）差异在统计上不显著。
- **并非全面占优：** 在 `ood176` 无约束流式设定下，Static GPT-5.4 在通过率、成本和 Mean EC 三项指标上均优于 Hierarchical EC。
- **紧急度消融不显著：** 在对称包络（balanced-envelope）的 `fleet-sim` 中，效用、完成率与剩余额度利用率的差异均不显著。外部基准上紧急度策略与无紧急度策略在解决率和 Mean EC 上的差异同样不显著。剩余额度消耗得更快，并不能证明任务质量随之提升。
- **超时对照基线很关键：** 在仿真效用（Utility）上，按截止时间对齐的固定超时与动态超时策略在统计上无法区分。热缓存亲和目前也尚未作为显式项进入线上 EC 评分。公开基准的结果回放无法验证运行时生存过程、KV 会话或审查循环。

## 零 API 成本复现快速上手

在仓库根目录运行，确保 `PATH` 中可找到 `python3`（Python 3.9+）。

```bash
# 离线自测与非空提交产物检查，不重新生成产物
./reproduce.sh --verify-only

# 自测、仿真，以及可用的插图/表格/基准重生成
./reproduce.sh --full
```

两种模式都不会调用在线 LLM API。`--verify-only` 检查流水线自测与产物是否存在，**不会**重新生成或独立重推报告中每一个数值。

如需完整重生成：

- 确保 `python3` 能导入 `matplotlib`，否则图形以及生产/仿真表格的生成会被跳过。
- 将 `ood176_results_long.csv` 和 `id_test_results_long.csv` 放入 `data/external/coderouterbench/`。如果本地没有这两个文件，可获取公开的 [Lance1573/CodeRouterBench 数据集](https://huggingface.co/datasets/Lance1573/CodeRouterBench)，或运行评测脚本的下载选项，再重新执行完整复现：

  ```bash
  python3 scripts/eval_coderouterbench.py --download
  ./reproduce.sh --full
  ```

  下载公开基准产物只需要网络访问，不需要付费推理。若本地缺少 CSV 文件，驱动脚本会跳过基准重生成，并保留仓库已提交的结果。

完整重生成会写入重新生成的产物文件。它不会采集新的生产遥测，也不会运行任何在线推理评测，只执行随仓库提供的各脚本的离线自测。适用范围与来源信息见[第 8 节](paper/report.md#8-reproducibility-and-artifact-availability)。

## 仓库目录结构

| 路径 | 内容 |
| --- | --- |
| `paper/report.md` | 配套技术报告全文与参考文献。 |
| `paper/tables.md` | 自动生成的生产与仿真表格，含 Markdown 与 LaTeX 版本。 |
| `paper/tables_external.md` | 自动生成的 CodeRouterBench 表格及方法/来源说明。 |
| `data/anonymized_summary.json`、`data/anonymized_runs.jsonl` | 脱敏后的生产汇总数据与运行级校准输入。 |
| `data/sim_results.json`、`data/coderouterbench_results.json` | 已提交的仿真与外部回放输出。 |
| `data/external/coderouterbench/` | 下载后的本地公开基准输入文件。 |
| `figures/` | PNG 与 PDF 格式的报告插图。 |
| `scripts/` | 轨迹导出、仿真、基准回放、绘图以及随仓库提供的离线自测脚本。 |
| `reproduce.sh` | 顶层的离线验证与重生成入口脚本。 |

报告中讨论的在线路由实现模块属于独立的 YieldFleet 实现仓库（`https://github.com/kid0114/agy-fleet`）。请勿默认它们包含在本论文配套仓库的检出目录中。

## 授权使用合规边界

YieldFleet 只调度操作者本人在其自有订阅及服务商适用条款授权范围内有权使用的产能。它**不**共享账号、转售访问权限、绕过速率限制或规避服务商的安全防护。共享账号别名指向同一份底层授权产能，必须遵守其总额度限制，不能被当作独立的配额。访问权限、隐私保护以及服务商政策合规的责任仍由操作者本人承担。产能即将过期绝不构成未经授权访问或违规自动化操作的理由。

## 引用

引用本配套技术报告及可复现实验仓库时请使用以下 BibTeX 条目：

```bibtex
@misc{yieldfleet2026,
  title        = {{YieldFleet}: Rolling-Window Anti-Spoilage Dynamic Routing
                  \& Execution Survival Control for Multi-Subscription Coding Agents},
  author       = {kid0114},
  year         = {2026},
  howpublished = {Technical Report v1},
  doi          = {10.5281/zenodo.25654099},
  url          = {https://doi.org/10.5281/zenodo.25654099},
  note         = {v1.0.0 snapshot DOI: 10.5281/zenodo.25654100; GitHub: https://github.com/kid0114/agy-fleet-paper; implementation: https://github.com/kid0114/agy-fleet}
}
```
