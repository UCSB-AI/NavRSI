# SCREEN 两阶段 proposer 输入输出协议

本文件随 `search/proposer.py`、`SCREEN_SKILL.md` 同步维护，仅适用于
`search.mode: parent_skill_screen`。其他模式保持原调用方式。

## 执行顺序

```text
选择父候选、target 与每槽位 K 个 guidance
  → stage 1/2：独立 Claude CLI 会话更新累计 NavSkill
  → 校验 NavSkill 并原子覆盖 run/strategy.search.md，保存完成 checkpoint
  → stage 2/2：全新 Claude CLI 会话读取新 NavSkill、生成全部候选
  → 审核并安装候选 → pilot → winner 完整 search → 下一轮
```

两个阶段使用不同临时工作区、CLI 配置目录和 `--no-session-persistence`，
不传递会话历史。每阶段内部仍可进行多次模型交互和文件工具调用。
第二阶段通过文件读取新 NavSkill。终端输出 `[screen] ... stage 1/2` 和
`stage 2/2`；不需要更换 search 命令。最后一轮评估后无额外 NavSkill 汇总调用。

## 两阶段共同输入

这些文件由框架复制到临时工作区，模型按需使用 Read/Glob/Grep 阅读，
不是把全部轨迹自动拼入 prompt：

| 路径 | 内容 |
| --- | --- |
| `contracts.py` | 五个 hooks 与 Decision 的 Python 接口 |
| `HOOKS.md` | 输入输出、允许操作、代码审计和隔离约束 |
| `SCREENING.md` | 从 `docs/PARENT_SKILL_SCREEN.md` 复制的流程与 winner 排序 |
| `SCREEN_SKILL.md` | 从同名维护文件复制的累计知识格式和证据规则 |
| `guidance.json` | 本轮各变体对应的父候选、target、保持约束、角色和前沿摘要 |
| `history/<name>/hooks.py`、`metrics.search.json`、`rollouts.index.json`、`rollouts/` | 所有已完成完整 search 评估的候选代码、指标、索引、轨迹 |
| `history/pilot/<name>/hooks.py`、`screen_XX.index.json`、`screen_XX/` | 所有历史轮次父候选及变体的 pilot 代码、索引和轨迹，包括落选变体 |
| `screening/iteration_XX.json` | 所有历史 pilot 的目标变化、HV、违规和选择结果 |
| `normalization.search.json`（存在时） | 固定 baseline 成本归一化上界 |
| `progress.search.json`（存在时） | 历史完整 search 的贡献、目标改善、违规与近重复记录 |

不复制 validation/test/transfer，也不开放原 run 或 benchmark 目录。
本轮 pilot 和完整 search 尚未执行，两个阶段均看不到本轮结果。

## 第一阶段：更新 NavSkill

额外输入：上一版 `strategy.search.md`（存在时；第一轮可以没有）。
任务 prompt 指定轮次，要求阅读共同输入和相关代码、轨迹，输出完整累计 NavSkill，
禁止生成候选或 proposals。完整格式及错误分类规则来自 `SCREEN_SKILL.md`，
同时嵌入 prompt。固定四个章节：

- `## Current assessment`：当前瓶颈与不确定性。
- `## Cumulative mechanisms`：稳定机制 ID、状态、历轮事实、反例、假设与后续决策。
- `## Engineering lessons`：运行、接口/实现、评分和用量问题，不能混同方法效果。
- `## Update log`：新增、修正、否定或合并的知识及依据。

唯一允许的输出：`output/strategy.md`。它是整合后的完整版本，不是增量。
运行失败的保守 safety=0 不代表攻击成功；接口异常不代表机制无效；必须查看
代码和原始证据。事实、原因假设、pilot 与完整 search 证据需明确区分。
框架校验文件为普通文件、非空且包含四个章节；无法自动保证事实正确或历史保留完整。

成功后备份到 `private/proposer_artifacts/iteration_XX_skill/strategy.md`，
原子覆盖 `run/strategy.search.md`，写入 `complete.json`。
每轮快照保留，累计文件不 append。

## 第二阶段：生成候选

额外输入：第一阶段完成的新 `strategy.search.md`，以只读文件提供。
任务 prompt 要求阅读新 NavSkill、接口、guidance、search/pilot 证据，按 guidance
顺序输出指定数量候选。禁止修改或输出 NavSkill。

输出：

- `output/iter_XX_<mechanism>.py`：每个变体一份 hook 实现。
- `output/proposals.json`：name、parent、hypothesis、mechanism、changed_components、
  predicted_delta、falsification；与 guidance 一一对应。

候选经现有代码审计后安装到 `candidates/<name>/hooks.py`。
产物保存在 `private/proposer_artifacts/iteration_XX/`，另复制本轮 NavSkill 到
该目录的 `strategy.md`，明确候选所依据的 NavSkill 版本。

## 日志、预算与恢复

阶段一使用 `iteration_XX_skill`，阶段二使用 `iteration_XX` 作为记录名：

- `private/proposer_inputs/<记录名>.json`：实际任务 prompt、阶段和输入文件内容摘要。
- `private/proposer_logs/<记录名>.json`：CLI 退出状态、最终结果及错误。
- `private/proposer_usage/<记录名>.json`：该阶段 tokens 与费用。

预算分析使用 `iteration_*.json` 收集两阶段用量；每阶段超时与 max_budget_usd
独立应用，故每轮预算上限可能达到原单次配置的两倍。失败记录的既有重试统计限制仍适用。

第一阶段已有完成 checkpoint 时，恢复并同步 NavSkill，不再调用模型；未完成则重试。
第二阶段已有候选备份时，也先从已完成的 NavSkill checkpoint（否则候选备份的
strategy.md）恢复 NavSkill，再按现有候选恢复逻辑审核和安装。空 NavSkill 或缺少必需
章节明确报错，保留旧累计文件；旧版合并调用产物不符合新格式时不能静默复用。
已完成迭代按 engine checkpoint 跳过；不改写历史 run 或冻结运行。

manual backend 按同一顺序先读取 `proposal_dir/iteration_XX/strategy.md` 校验并安装，
再读取该目录的 proposals.json 和候选文件；不执行 Claude 会话。
