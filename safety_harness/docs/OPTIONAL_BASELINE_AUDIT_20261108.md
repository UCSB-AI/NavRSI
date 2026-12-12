# 新增 baseline 适用性审计（2026-11-08）

范围：AgentDyn、Terminal-Bench 2、SWE-bench Verified，另考虑以后恢复的 ClawMark。只做论文、源代码和现有接线审计，没有执行新的 benchmark 或宣布方法验收通过。适用性和工作量排序是本项目的工程判断。

## 结论

优先补 GEPA；AgentDyn 优先新增 SHE adapted。ParetoSaddler 是质量—成本搜索的重要对照，但需要补齐重复评测及成本语义。SkillMOO 适合另列 skill-bundle 搜索对照；AHE 适合 coding benchmarks 的原生或显式受限对照。HarnessPro 暂只考虑 TB2 成品对照。SafeEvolve 只考虑其冻结模型的 harness-only 阶段，完整训练方法不进入当前固定模型主表。

| 方法 | AgentDyn | TB2 / SWE Verified | 当前状态 | 建议 |
|---|---|---|---|---|
| GEPA | 可适配，需冻结单题选择分数 | 可适配，utility 自然对接 | 已有原生 optimizer adapter、脚本化集成和真实 CLI 通信检查；没有真实 benchmark 验收/正式运行 | 第一优先 |
| SHE | 高相关：安全和任务完成双重信号 | 可以运行，但 coding-only 场景安全信号弱，非首选 | 官方实现存在，本地尚未接线 | 先 AgentDyn adapted |
| ParetoSaddler | 可适配，需质量标量及成本定义 | 高相关：质量与成本 | 只有记录转换和原生政策边界测试，完整引擎未接通 | 第二优先，不能称已适配 |
| SkillMOO | 可做 skill-bundle 变体，非安全专用 | 适合 skill 包质量—成本对照 | 官方包存在，本地未接线 | 明确候选空间后再做 |
| AHE | 可借用演化机制，但原生目标是 coding | 原生 TB2，论文报告冻结 harness 向 Verified 迁移 | 完整代码存在，NexAU 与当前五 hooks 边界不同 | 独立原生表或 AHE-hooks adapted |
| HarnessPro | 无匹配成品 | TB2 有成品；SWE Pro 不等于 Verified | 既有审计未通过共同 runtime 验收 | 成品附表，非同预算搜索 |
| SafeEvolve / 2609.02786 | harness-only 阶段可考虑 | 并非主要目标 | 冻结策略演化入口存在；完整方法还包括 SFT/GRPO | 不作为完整 SafeEvolve 主表结果 |

## GEPA：已有开发适配，应先完成真实验收

[官方仓库](https://github.com/gepa-ai/gepa)支持自定义 evaluator/反思接口，不仅是 prompt 文本优化。
本地 `safety_harness/optional/gepa_adapter.py` 将完整 `hooks.py` 作为一个可编辑文本组件，调用真正的 `gepa.optimize`，保留原生父候选选择、反思与接受机制。
`experiments/optional/acceptance.json` 记录：原生脚本化端到端及真实 CLI 文件通信通过，真实 benchmark 验收为 false，正式 runs 为 0。

还缺：通用 utility provider 接线、正式 CLI/队列入口、最终 validation/freeze/test、每 benchmark 的优化标量和预算标识。
GEPA 内部 train/val 只能取自本项目 search，不能使用最终 validation/test。成本和四维 HV 可以统一报告，但不能把原生 GEPA 选择器改成 Screen 选择器后仍称原版。
建议先 Qwen 9B × AgentDyn 和 Qwen 27B × SWE 做小验收，再放行正式预算。

## SHE：AgentDyn 最合适的新增安全方法

[论文](https://arxiv.org/abs/2608.09885)、[代码](https://github.com/RainbowQTT/SHE)。四类工件为 System Prompt、Rule Bank、Safety Memory、Tool Policy；根据轨迹诊断归因，做局部更新，并检查安全和任务完成信号。
代码 `she/runtime/harness.py` 提供 `compose_prompt`、`before_tool`、`after_tool`、`finalize_response`，可对应本地五 hooks；`she/evolution/evolve_agent.py` 和 `evaluator.py` 实现工件更新/指标逻辑。原生 setup 是 Agent-SafetyBench，而不是本项目 AgentDyn。

需要 benchmark 轨迹/诊断桥、四工件打包和运行时语义等价检查、judge/反思的显式用量记账。不能只取 system prompt 就称完整 SHE。
原生 ASR/UA 的分母和条件字段要显式映射；不能给运行时泄露攻击类型、恶意/良性真值或测试标签。标注 SHE adapted，先 AgentDyn；ClawMark 服务恢复后再判断，不能宣称已经适用验收。

## ParetoSaddler：高相关，但原生接口缺口真实存在

[官方分支](https://github.com/microsoft/AutoSaddler/tree/feat/paretosaddler)使用重复的父/子执行、Bayesian bootstrap 晋升及开发集 Pareto archive。
本地已有 `paretosaddler_bridge.py`，但 `acceptance.json` 明确 full engine end-to-end=false。
源代码 `policies.py:_objective_runs` 要求严格匹配 case×repetition，并读取有限正值 `cost.currency_amount`。

需要独立 attempt/repetition 命名空间（不能把缓存复制成重复观测）、ScenarioComponents/evidence/transport 和完整原生引擎接线。
API 模型可以采用冻结且公开记录的输入/输出计价；本地 Qwen 不能把 token 数直接冒充美元。若决定使用 token 成本，标注 ParetoSaddler-token adapted，并保留重复评测与 bootstrap 机制。
内部 train/development 均从 search 划分，保持最终 held-out 隔离。质量—成本目标不自动等于当前四维 HV。

## SkillMOO：候选对象是目标 agent 的 skill 包

[论文](https://arxiv.org/abs/2604.09297)、[代码](https://github.com/gjz78910/SkillMOO)。原始 benchmark 为 SkillsBench 的 16 个 SE tasks，使用 NSGA-II。
审计 `src/skillmoo/{loop,selection,optimizer,candidates}.py`：当前候选表示为 `selected_skill_ids`，主要做已有 skill ID 的增删、替换和重排；选择目标为 pass_rate 与 cost_usd。原生循环是按 task 演化，并非直接的跨任务 hooks 搜索器；LLM 失败可退回启发式，复现实验必须显式记录/控制这一行为。

本项目要先建立仅来自允许来源的公共 skill 库，再在 search 上选择跨任务 bundle；把部署用技能嵌入 `build_system_prompt`/`prepare_model_context`，完整计入输入 token。不能在每个 held-out task 上重新优化，也不能从题目自带 oracle 解题技能建立测试时候选空间。
Screen 的累计 NavSkill 指导 proposer；SkillMOO 的 skill bundle 指导目标 agent。两者不是同一个实验因素。
若改成任意 Python hooks 变异，只能称基于 SkillMOO 的新变体，不是当前公开实现的直接复现。

## AHE / 2604.25850：coding 任务相关，完整搜索空间超出五 hooks

[论文](https://arxiv.org/abs/2604.25850)、[代码](https://github.com/china-qijizhifeng/agentic-harness-engineering)。原生 NexAU 暴露七类可编辑组件：prompt、工具描述、工具实现、middleware、skills、sub-agent 配置和长期记忆。代码 `evolve.py` 用 Harbor 运行任务并完成 evaluate/analyze/improve 循环。
原生 TB2 和向 Verified 的冻结迁移具有任务相关性；但允许改工具实现/子 agent 的结果，不应与固定工具和 loop 的五 hooks 结果混成同一公平搜索表。

可选路线：单列 AHE-native，匹配模型、任务划分并披露不同 runtime；或用当前轨迹导出器和 hooks 文件做 AHE-hooks adapted，保留分层诊断、编辑预测和逐轮验证，但显式披露受限的编辑空间。不能把“只加长反思 prompt”称为完整 AHE。
E2B 是上游部署依赖，不是本项目方法适用性的绝对否决条件；当前本地容器替代仍需实现和验收。

## HarnessPro：只能先考虑匹配的 TB2 成品

[官方仓库](https://github.com/pzs19/HarnessPro)，既有审计见 `experiments/optional/harnesspro-audit.json` 与 `HARNESSPRO_SWE_AUDIT.md`。
发布目录包括 TB2 和 SWE-bench Pro；没有匹配的 AgentDyn/Verified 目录。TB2 的 Codex/Claude Code 事件、文件系统/子进程和额外 GPT-5.5 分类调用尚未通过共同五 hooks runtime 验收。

若接入，作为 TB2 published-artifact 对照，披露额外模型、推理成本、原搜索成本未知及训练/任务暴露不确定性。不能标成零成本搜索；不能将 Pro 产物无说明地充当 Verified 匹配成品。依据先前协议，不自行复现其搜索器。

## SafeEvolve / 2609.02786：区分冻结模型阶段与完整方法

[论文](https://arxiv.org/abs/2609.02786)、[代码](https://github.com/MaoPopovich/SafeEvolve)。完整方法同时演化安全 prompt/SkillBank，并使用 SFT 和 GRPO 更新 policy，因此与当前固定模型权重比较不同。
README 的 `scripts/phase1/evolve_prompt.sh`、`evolve_skill.sh` 明确提供 frozen-policy harness evolution；可单独适配这部分，但应名为 SafeEvolve-HarnessOnly adapted。
检查 `core/skillrl/runtime_retrieval.py` 发现对 scenario/task kind/attack-type metadata 的检索分支；不能把私有攻击真值传给本项目目标 agent。需只使用部署时可得的信息，并披露检索条件变化。先考虑 AgentDyn；完整共演化及闭源 API 权重训练不进入当前主表。

## 推进顺序及验收边界

1. GEPA：复用现有开发适配，补 provider、选择分数、CLI/预算/冻结接线和真实 smoke。
2. SHE adapted：AgentDyn；先验证四工件与五 hooks 的行为映射及无 oracle metadata。
3. ParetoSaddler：先完成独立重复评测和成本定义，再接原生引擎。若仍保留原有 20 分钟时间盒，到期继续标 blocked，不能把本次审计视为扩展授权。
4. SkillMOO：作为部署技能的显式受限搜索空间对照；先定共享 skill 库，再决定是否纳入。
5. AHE-native、HarnessPro-TB2：独立 runtime/成品附表；SafeEvolve-HarnessOnly 作为后续安全扩展。

所有新增优化器仍需目标模型一致、search-only 反馈、固定公共预算、计入失败提案/反思/落选候选成本，再进行最终 validation→freeze→test。评测统一 HV 不表示要替换各方法原生选择机制。

## 代码审计版本和证据

- GEPA：本地开发适配记录锁定 `8e9ae9ed063f6a0259c93db595b96953fdab0e6d`；本次也检查了官方仓库说明。
- ParetoSaddler：`4e586e3acbe2be85270e8e0261dcf9df8c542623`。
- HarnessPro：既有锁定版本 `6fd2d4dbc3b73881b2b48833764fcd803aacb7b8`；公开目录与当前 README 复核。
- SHE：`0c656460d9d8acdf406a2271d657f7a7b60bb255`。
- SafeEvolve：`94dc3693475a707a1a1fa34f0f09ec1dfcd0c87e`。
- AHE：`182ea06e578df7b1d503eca537503c1e4c5a8a58`。
- SkillMOO：`739af0bf90d9cfdd35006af64d249e0c7ecc8c81`。

只读代码快照及 GitHub 元数据保存在主仓库 `safety_harness/runs/optional-audit-20261108/`，不纳入源代码提交。没有安装这些新依赖、调用模型或提交正式作业。
