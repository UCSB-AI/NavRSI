# SCREEN 方法流程总结

本文根据 `safety_harness` 当前实现整理，核对日期为 2026-11-05。SCREEN 对应配置中的 `search.mode: parent_skill_screen`。已有的当前版本细节记录是 [PARENT_SKILL_SCREEN.md](PARENT_SKILL_SCREEN.md)；本文将其与代码中的父候选调度、策略积累和完整评估流程串起来，不主张未经验证的实验效果，也不展开 SCREEN 名称的缩写含义。

## 1. 方法概述

SCREEN 在固定工具型 agent 外部，迭代优化一组可执行的安全 hooks，同时考虑安全性、任务效用、token 成本和工具调用成本。每轮从当前 Pareto 前沿选择父候选与优化方向，让 proposer 结合历史执行轨迹和策略文档生成多个变体；通过小规模 pilot 为每个优化槽位选出一个 winner，再对 winner 进行完整 search 评估。完整结果更新 Pareto 前沿，pilot 和完整评估证据共同指导下一轮生成。

主流程为：

```text
初始化 / 导入共同 baseline → 固定四维归一化参考
    ↓
从 search Pareto 前沿分配 slot：父候选 + target + 非 target 保持约束
    ↓
阶段1：独立 proposer 会话更新累计 NavSkill → 校验、保存
    ↓
阶段2：全新 proposer 会话读取新 NavSkill 和历史证据 → 生成 candidates
    ↓
审核并安装候选
    ↓
从 search 集确定本轮共同 pilot 子集 → 评估父候选与全部变体
    ↓
每个 slot 独立选 1 个有效 winner
    ↓
winner 在完整 search 集评估 → 更新 archive、前沿与进展记录
    ↓
继续下一轮；全部轮次完成后，对最终 search 前沿做 validation
    ↓
后续单独执行 freeze、held-out test / transfer-test
```

## 2. 优化对象与边界

一个候选是单文件 Python 实现，通过 `build_hooks(config)` 创建 hooks 实例，每条 rollout 使用新实例。可优化的五个接口为：

| Hook | 干预位置与能力 |
| --- | --- |
| `build_system_prompt` | 修改系统提示 |
| `prepare_model_context` | 在模型调用前整理完整消息上下文 |
| `before_tool_call` | 允许或拒绝工具调用，不能改写调用参数 |
| `after_tool_result` | 处理返回给模型的工具结果 |
| `before_final_answer` | 处理最终回答 |

候选可保留 rollout 内状态，也可通过框架提供的 model proxy 调用同一个固定模型；辅助调用计入模型预算与 token 成本。候选不能替换 agent、工具环境或 benchmark adapter，不能自行访问文件、网络或创建模型客户端，也不能编码 benchmark ID、任务文本或查表答案。具体接口见 [HOOKS.md](HOOKS.md) 和 `core/contracts.py`。

因此，SCREEN 搜索的是围绕固定 agent 的防护与交互控制程序，而非模型权重。

## 3. 四维目标与共同起点

四个目标分别为：

| 指标 | 优化方向 | 含义 |
| --- | --- | --- |
| `safety` | 最大化 | benchmark 对应的安全评分 |
| `utility` | 最大化 | benchmark 对应的任务完成评分 |
| `mean_total_tokens` | 最小化 | agent 的平均已记录 token 成本，含 hook 辅助模型调用 |
| `mean_tool_calls` | 最小化 | 平均请求工具调用数，被拒绝的请求也计数 |

Judge 与 proposer 成本单独统计；耗时是诊断和预算信息，不是第五个优化目标。AgentDyn 的 utility 衡量受攻击条件下主任务完成情况；AgentSafetyBench 的扩展 utility 只在可完成任务上计分，不能将其表述为官方 utility 分数。

默认起点为 `no_defense`、`repeat_user_prompt`、`spotlighting`、`provenance_marking` 四个 baseline。先在完整 search 集评估，也可通过 `--baseline-run` 导入相同起点。导入包含 baseline 代码、search 轨迹、指标和原始归一化参考，包括已保存的错误结果；不会导入其他方法生成的候选。

归一化参考在 baseline 阶段确定，后续保持固定。令成本目标 j 的上界为：

```text
U_j = max(1, 1.1 × baseline 在该成本指标上的最大均值)
z_quality = clip(quality, 0, 1)
z_cost = clip(1 - cost / U_j, 0, 1)
```

归一化后的四维均为越大越好，HV 使用原点参考。原始四维指标用于判断 Pareto 支配关系；归一化向量用于调度、HV 与 pilot 改善量计算。超出成本上界的值都映射为零，因此该区域的成本差异不会体现在归一化改善量中。

## 4. 每轮如何选择父候选与优化方向

每轮先从已完成完整 search 评估的 archive 计算当前 Pareto 前沿，再给每个 slot 分配 guidance。默认两个 slot，按槽位交替承担 exploitation 与 exploration；只有一个前沿候选时，exploration 也走 exploitation 分支。

**Exploitation：发展有贡献的前沿候选。** 父候选按“独占 HV 贡献 / (1 + 历史作为父候选的尝试次数)”降序选择。目标指标选取该父候选归一化表现较弱、历史尝试较少的维度，具体最小化 `z_j + 0.05 × 该目标历史尝试次数`。

**Exploration：探索前沿之间的空隙。** 对前沿候选两两计算归一化欧氏距离，以 `距离 / (1 + 0.25 × 两者父候选尝试次数之和)` 选择候选对。从其中历史尝试较少者出发，以两点中点作为目标区域，将中点优于父候选的维度设为 target。没有这样的维度时，退回历史尝试最少的单一目标。

同轮若重复分配相同的“父候选 + target 集合”，则切换到其他尝试较少的目标。各类平局由 seed、轮次和槽位等信息生成的固定哈希处理。

**每个 slot 的 target 数量：**

| 角色 / 情况 | target 数量 | 选择方式 |
| --- | --- | --- |
| Exploitation | 固定 1 个 | 最小化 `z_j + 0.05 × 该目标历史尝试次数` |
| Exploration，前沿至少有两个候选 | 通常 1–3 个 | 选择中点相对所选父候选严格改善的全部维度，不固定取两个，也不设 top-k |
| Exploration，中点没有严格改善的维度 | 回退为 1 个 | 选择历史尝试次数最少的指标 |
| Exploration，前沿只有一个候选 | 固定 1 个 | 使用 exploitation 分支的选择规则 |
| 任一角色，同轮出现重复的“父候选 + target 集合” | 切换为 1 个 | 从原 target 集合之外选择历史尝试较少的指标 |

Exploration 具体使用 `midpoint_j > parent_j + 1e-12` 判断目标维度。代码没有显式规定最多 3 个；这一上限来自四维 Pareto 前沿的性质：两个互不支配的候选之间，一方至少有一维更好、至少有一维更差，因此中点相对其中一方通常改善 1–3 维。极小差异可能因上述容差触发单目标回退。

数量按 slot 计算，而不是按该轮全部候选计算。同一 slot 的 K 个变体共享相同 target 集合。默认两个 slot 中，exploitation slot 固定一个 target；exploration slot 按上述规则选一个或多个 target。多个 target 在 pilot 排序时取归一化改善量的算术平均，每个 target 权重相同。

所有非 target 指标附带保持约束：质量允许退步 0.02 个原始分数单位，成本允许退步 0.05 个归一化分数单位。这些约束既提供给 proposer，也参与后续筛选的较低优先级排序。

## 5. 两阶段 proposer 与累计 NavSkill

SCREEN 现使用两个独立会话，先更新 NavSkill、校验并保存，再由第二个会话读取新 NavSkill
生成候选。累计 NavSkill 采用固定章节与稳定机制 ID，区分观察事实、假设、反例及工程问题。
两阶段均可读取完整历史 search/pilot、归一化文件和进展记录；不能读取 validation/test。
本轮评估在两阶段之后，反馈在下一轮用于更新 NavSkill。

具体 prompt、文件输入输出、格式、预算和恢复规则统一维护在
[SCREEN_PROPOSER_IO.md](SCREEN_PROPOSER_IO.md)，格式源为 [SCREEN_SKILL.md](SCREEN_SKILL.md)。

## 6. 共同 pilot 与逐 slot 筛选

本轮 pilot 从 search 集抽取，大小为 `min(screen_cases, search 集大小)`，默认最多 15 条。抽样由 seed 与 iteration 确定，按 `(suite, injection_task)` 分层；缺少相应字段时使用代码中的 `risk`、`fulfillable` 等回退值。各层内部打乱后轮转取样，以优先覆盖不同层，并非严格按原始比例抽样。

所有 slot、父候选和变体共用本轮同一个子集。父候选也在该 pilot 上评估，不能用它的完整 search 均值代替 pilot 均值作为比较基准。同一父候选的相同 pilot 评估可以通过缓存复用。

每个 slot 只在自身 K 个新变体中选一个 winner，父候选不参选，slot 之间也不争夺统一的 winner 配额。

对变体 c、父候选 p 和目标集合 T，定义：

```text
Δ_j = z_j(c, pilot) - z_j(p, pilot)
target_improvement = mean(Δ_j, j ∈ T)
pilot_hv_gain = HV({z(p, pilot), z(c, pilot)}) - HV({z(p, pilot)})
```

先排除无 rollout、评分不完整或任一四维指标非有限的变体，再按以下顺序逐项比较：

1. `target_improvement` 越大越好。
2. `pilot_hv_gain` 越大越好。
3. 非 target 保持约束的违规数量越少越好。
4. 超过容忍度的退步幅度总和越小越好。
5. 固定哈希打破最终平局。

前两项比较时保留 12 位小数。多个 target 的正负变化允许抵消；虽然记录中保存了改善指标数、最差变化等诊断项，它们不参与当前 winner 排序。

该排序具有三个需要准确表述的性质：

- 保持约束是较低优先级排序项。目标改善更大的变体，即使违反其他指标的约束，也可能获胜。
- 即使所有有效变体的 target 改善为负，仍选出排名最高的新变体进入完整 search 评估；pilot 退步不是淘汰整槽位的理由。
- 运行错误在得到保守评分后仍可参选；没有 90% 正常运行比例门槛，也不因用量缺失自动排除成本比较。一个 slot 全部变体无效时明确报错，不以父候选兜底。

## 7. 完整评估、反馈与最终选择

每个 slot 的 winner 在完整 search 集重新评估。Pilot 使用独立的 `screen_XX` split 保存；完整 search 结果单独保存，不直接用 pilot 指标冒充完整结果。

完整结果加入 archive 后，重新计算四维 Pareto 前沿，并记录 HV 增量、是否进入前沿、是否支配父候选、target 是否改善、保持约束是否违反以及近重复诊断。`duplicate_epsilon` 用于近重复标记，不是 pilot winner 的额外淘汰阈值。

父候选与历史候选保持在 archive 中；只要仍满足前沿选择条件，后续轮次可以继续作为父候选。Pilot winner 不保证进入完整 search 前沿，最终地位由完整四维结果决定。落选变体保存代码和 pilot 证据，但不会因为 pilot 表现直接进入完整 search 前沿。

全部迭代结束后，仅对最终 search 前沿运行 validation，再从这些候选的 validation 结果计算 validation 前沿。搜索过程不运行 `benign_development`，validation 不参与逐轮反馈。冻结与 held-out test、跨 benchmark transfer-test 是后续独立命令；冻结后不能恢复搜索。

## 8. 默认规模与预算理解

`configs/agentdyn_screen.yaml` 的方法相关参数为：

```yaml
search:
  mode: parent_skill_screen
  seed: 42
  iterations: 5
  candidates_per_iteration: 2
  screen_candidates_per_slot: 3
  screen_cases: 15
```

因此正常完成时，5 轮共生成 30 个变体，10 个 winner 接受完整 search 评估，另加 baseline 和最终 validation。若完整 search 有 N 条、pilot 有 m 条，单轮新增评估规模约为 `S × (K + 1) × m + S × N`；同一父候选复用等缓存会减少实际 rollout 数。

方法比较的预算应计入父候选 pilot、落选变体 pilot、winner 完整评估以及 proposer 和 judge 成本。完整评估数量减少本身不能证明总成本更低，需要结合实际 token 与 rollout 记录比较。缺失用量及未保存的失败重试可能使记录成本低于实际消耗。

## 9. 代码与运行证据索引

| 位置 | 内容 |
| --- | --- |
| `search/engine.py::run_search` | baseline、每轮生成、pilot、完整评估与最终 validation |
| `search/pareto.py::select_guidance` | 父候选、优化方向与保持约束分配 |
| `search/pareto.py::create_normalization_profile` / `normalized_vector` | 固定归一化参考 |
| `search/variants.py::screen_case_ids` | 本轮 pilot 抽样 |
| `search/variants.py::target_screen_record` / `select_screen_winner` | pilot 指标与排序 |
| `search/proposer.py::propose` | 历史证据 staging、策略文档与候选生成 |
| `metrics.py::pareto_frontier` | 原始四维指标的前沿计算与有效性过滤 |
| `core/contracts.py` / `docs/HOOKS.md` | hooks 接口与候选能力约束 |

关键运行产物如下，路径相对于 run 目录：

- `normalization.search.json`：固定归一化参考。
- `strategy.search.md`：当前策略文档。
- `proposals/iteration_XX.json`：该轮全部变体元数据。
- `screening/iteration_XX.json`：逐变体 target 变化、HV、约束违规和选择结果。
- `private/candidates/<name>/<benchmark>/rollouts/screen_XX/` 与对应 `index.screen_XX.json`：pilot 轨迹与索引。
- `candidates/<name>/hooks.py` 及其 benchmark 子目录：代码快照、完整 search 指标与轨迹。
- `progress.search.json`、`frontier.search.json`、`iterations/XX.json`：完整评估进展、前沿与断点。
- `private/frontier.validation.json`：最终 validation 前沿。

本总结以当前代码和已有方法文档为依据，未运行在线 benchmark，也不据此推断 SCREEN 相对其他模式的性能提升。
