> SCREEN 现已采用两个独立 proposer 会话：先更新累计 NavSkill，再读取新 NavSkill 生成候选。
> 输入输出、格式、错误分类、日志及恢复协议见 [SCREEN_PROPOSER_IO.md](SCREEN_PROPOSER_IO.md)。
> 旧版“同一次调用同时生成 NavSkill 和候选”的描述已失效。

# parent_skill_screen 当前实现

本文件维护 `search.mode: parent_skill_screen` 的实际行为。排序规则由
`search/variants.py` 实现，流程由 `search/engine.py` 实现。

## 流程与输入

1. 评估初始 baseline 的 search 集，或通过 `--baseline-run` 导入共同起点。
   使用固定的 baseline 归一化参考，优化 safety、utility、token 成本和工具调用成本。
2. 每轮根据 search 历史选择父候选、slot 的 target 指标以及非 target 保持约束。
3. 第一个 Claude proposer 会话依据历史 search/pilot 更新累计 NavSkill，完成校验及保存；
   第二个独立会话读取新 NavSkill、guidance 和历史证据，生成每个 slot 的多个变体。
   `strategy.search.md` 每轮全文覆盖，旧经验须整合保留，逐轮快照另存。
   两阶段均不能读取 validation/test；本轮 pilot 尚未产生。
4. 根据 seed 与轮次确定本轮 pilot 子集，父候选和所有变体均在同一子集评估。
   每个 slot 独立选一个 winner，不在所有 slot 之间统一排名。
5. 每个 slot 的有效 winner 都运行完整 search 集，即使 pilot 上 target 退步。
   更新搜索历史和 frontier；父候选的代码和结果保留，满足后续选择条件时仍可使用。
6. 完成全部迭代后，只对最终 search frontier 做 validation，不运行
   benign_development。freeze/test 是后续独立操作。

## winner 排序（当前版本）

先排除评分不完整或四维指标非有限的记录。运行错误已有保守评分时仍可参选；
没有 90% 正常运行比例门槛，也不因用量缺失而排除已记录成本。
父候选只作为计算相对改善量和 HV 增量的参考，不参与 winner 竞争。
每个 slot 只在本轮新变体中选择。如果该 slot 全部变体评分无效，明确报错，
不以父候选代替 winner，也不选无效变体。

对有效记录按以下顺序从优到劣比较，前一项相同才比较后一项：

1. **target 改善程度**：相对 pilot 父候选，各 target 的归一化变化量取平均。
   正负变化都计入；单 target 就是该指标的变化量。不先比较改善指标的数量，
   不按非 target 的保持约束提前分组。
2. **pilot HV 增量**：`HV({父候选, 变体}) - HV({父候选})`，使用四维指标、
   共同 baseline 归一化与原点参考。只比较同一 pilot 的数据，不混入完整 search
   数据。
3. **保持约束违规数**：越少越好。
4. **保持约束超出幅度之和**：越小越好。
5. 最后用 seed、iteration、slot、候选名计算的固定哈希值确定顺序。

target 改善和 HV 增量在比较时保留 12 位小数，避免浮点计算噪声打破平局。
归一化后四个维度都越大越好：质量使用截断到 [0, 1] 的原始分数，
成本使用 `clip(1 - cost / baseline_upper_bound, 0, 1)`。因此成本降低
对应正改善；超出归一化上界的成本可能都映射为零。
保持容忍度默认是质量指标原始分数 0.02，成本归一化分数 0.05。
违规只用于第 3、4 项：target 改善更大的变体，即使损害其他指标，也优先获胜。

### pilot 退步不阻止完整评估

pilot 是小样本筛选，完整 search 上的改善方向和排名可能反转。即使全部
有效变体的 target 平均变化为负，仍选择排名最高的新变体进入完整评估。
多个 target 之间允许正负抵消。筛选不删除父候选；winner 是否进入最终
frontier，由完整 search 的四维结果决定。

## 默认配置

```yaml
search:
  mode: parent_skill_screen
  seed: 42
  iterations: 5
  candidates_per_iteration: 2   # slot 数量
  screen_candidates_per_slot: 3
  screen_cases: 15
```

每轮默认生成 6 个变体，在最多 15 个 pilot 样本上筛选，正常完成筛选时
2 个 slot 各有 1 个新变体进入完整 search。共同 baseline 导入不会重试 baseline 的错误样本；pilot
和新候选评估遵守普通缓存规则。

## 保存的证据

- `strategy.search.md`：累计 NavSkill，全文覆盖更新；逐轮版本保存在 `private/proposer_artifacts/iteration_XX_skill/`。
- `proposals/iteration_XX.json`：本轮所有生成变体的元数据。
- `candidates/<名称>/hooks.py`：该 run 独立保存的生成代码，不写入公共候选目录；
  不同 mode/run 的同名变体不会冲突，同一 run 内已有代码不可覆盖。
- `screening/iteration_XX.json`：新变体的 target 变化、HV、违规与 winner 记录。
- `private/candidates/<名称>/<benchmark>/rollouts/screen_XX/`：pilot 轨迹。
- 对应 `index.screen_XX.json`：pilot 评分、成本、错误与轨迹文件名的索引。
- `candidates/<名称>/<benchmark>/`：完整 search 评估，包含保留的父候选和新 winner。
- `iterations/XX.json`：本轮完成 checkpoint。

pilot 证据（包含落选变体）供下一轮 proposer 读取。NavSkill 在候选生成前的独立会话中更新，
当前没有 pilot 后立即再调用 proposer 修改同一批变体的步骤。
