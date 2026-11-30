# independent_best_of_n

固定 baseline 证据，N 次独立 proposer 会话各生成一个候选；全部生成后再做
完整 search 评估，最后验证 search frontier。用于观察优化器采样预算的 scaling，
而不是部署后 agent 在每个任务中增加推理预算。结果仍保留多目标 Pareto frontier，
没有按单一分数选出唯一最佳候选。

## 配置

```yaml
search:
  mode: independent_best_of_n
  iterations: 1
  best_of_n_candidates: 10
  seed: 42
  baseline_run: ../runs/agentdyn_vanilla_01
  proposer:
    backend: claude_cli
    model: claude-opus-4-7
    effort: max
    timeout_seconds: 2400
    # max_budget_usd: 5  # 可选，每次 CLI 调用的预算参数，不是 N 次总预算
```

```bash
python -m safety_harness search \
  --config safety_harness/configs/agentdyn_independent_best_of_10.yaml \
  --run safety_harness/runs/agentdyn_independent_best_of_10_01
```

示例使用 Qwen/AgentDyn 的共同 baseline。换模型或划分时更换 baseline_run。
N 由 best_of_n_candidates 决定，candidates_per_iteration 不起作用。
强制 iterations 为 1，不允许增加轮数引入反馈。现有 best_of_n 保持每轮一次
生成 N 个的行为。每次独立调用使用相同 model/effort/timeout/预算设置。

## 上下文隔离

- 首次采样前固定一份 baseline 的代码、search 指标、轨迹、索引及归一化文件，
  保存文件摘要；不复制 validation/test。恢复时检查输入未变。
- 每个样本有独立内部 run；实际 CLI 调用创建全新的 stage、认证目录和进程，
  仍使用 Landlock、工具权限隔离和 --no-session-persistence。
- 每个会话只收到同一份 baseline 历史，不提供其他采样的候选、评估结果、
  pilot 或策略更新。样本序号不作为提示中的差异化指令。
- 每次只要求生成一个候选，最终名称由框架加 sample_0001 等前缀，源码不改写。
  重复代码保留，不额外重采样，避免去重造成的选择偏差。
- 当前顺序调用，但生成期间没有候选评估反馈；全部 N 个生成后才开始评估。
- 独立指上下文隔离，不保证服务端采样严格统计 i.i.d.。search.seed 不控制
  Claude 的解码随机数，也不保证逐字复现。

baseline 轨迹仅持久保存一份。各内部 run 用相对链接挂接它，进入 CLI stage
时复制为普通只读文件，不通过链接暴露其他路径。

## checkpoint 与恢复

`private/independent_sampling/iteration_01/` 保存：

- baseline/、baseline_manifest.json：固定输入及摘要。
- sample_0001/ 等：各自的日志、产物、usage 和内部候选快照。
- sample_0001/accepted.json：已接受样本、代码摘要与 baseline 摘要。
- sample_0001/usage_attempts/：归档有记录的调用用量，包含失败调用。

全部完成后提交根 run 的 proposals/iteration_01.json。中断后复用已接受样本，
只继续未完成样本；完整产物可复用审计，不再调用 Claude。候选审计失败不会被
静默丢弃或替换，需要修正该样本的产物或 API 问题后继续。已接受代码被修改会报错。
固定 baseline 建立后，即使其中有错误样本也不再重试，确保采样起点不变。

未冻结时可保持 `iterations: 1`，只增加 `best_of_n_candidates` 后用原命令续跑。
例如 10 增至 20：保留前 10 个样本及其 search 评估，只生成 sample_0011 至
sample_0020，再评估新增样本。新样本仍只读取同一个 baseline 快照；前 10 个
候选和评估结果不会进入新样本上下文。新增采样全部生成后才开始它们的评估。
完成后更新 search frontier、最终 validation 和预算。数量减少或其他配置变更
不允许作为这种扩展；冻结后不能追加。不要根据 private validation 的表现决定
是否追加采样，以免让 validation 反馈进入搜索。

手动 proposer 输入为 proposal_dir/sample_0001/iteration_01/proposals.json
及同目录的一个 Python 文件，每个样本一个目录。手动模式不产生真实 proposer
用量，不能将其零生成成本当成与自动生成公平比较的预算。

## 预算和绘图

根 run 的 private/proposer_usage/iteration_01.json 聚合所有样本归档调用。
计入 input/output/cache creation/cache read；顶层 usage 与 model_usage 不重复加。
日志摘要识别同一次调用，重复审计不会重复计费。有记录的失败调用计入预算；
没有返回的用量无法还原，CLI costUSD 不等于服务商最终账单。
proposer 生成成本与 agent 单任务成本分开保存。

```bash
python -m safety_harness.analysis.compare_results \
  --method independent=safety_harness/runs/agentdyn_independent_best_of_10_01 \
  --method vanilla=safety_harness/runs/agentdyn_vanilla_proposer_01 \
  --normalization-profile safety_harness/runs/agentdyn_vanilla_proposer_01/normalization.search.json \
  --output-dir safety_harness/runs/independent_vanilla_comparison
```

原有预算比较图直接可用。额外输出 independent-hv-vs-samples、
independent-hv-vs-total-tokens、independent-hv-vs-evaluation-rollouts 的 PNG/PDF，
及 tables/independent-sampling-curves.csv。

额外曲线是固定顺序前 K 个独立样本的嵌套前缀回放，不是实际时间 checkpoint：
真实流程先生成 N 个再评估；前缀预算是假设只生成和评估前 K 个的预算。
baseline 和归一化参考不随 K 更新。一组采样的曲线不含多组实验的置信区间。
