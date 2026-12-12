> SCREEN 现已采用两个独立 proposer 会话：先更新累计 NavSkill，再读取新 NavSkill 生成候选。
> 输入输出、格式、错误分类、日志及恢复协议见 [SCREEN_PROPOSER_IO.md](SCREEN_PROPOSER_IO.md)。
> 旧版“同一次调用同时生成 NavSkill 和候选”的描述已失效。

# Parent NavSkill screening

Set `search.mode: parent_skill_screen`, `screen_cases` and
`screen_candidates_per_slot`. Each guidance slot generates multiple variants
from one parent. A fixed search-only pilot evaluates them against the targeted
utility or cost direction; pilot evidence is provisional.

Ranking prioritizes mean normalized target improvement, then hypervolume gain,
then preservation violations and deterministic tie-breaking. Negative-improvement
variants remain selectable when every scored variant is worse. Unscored variants
cannot win. The selected variant receives a full search evaluation; the existing
parent remains available to the Pareto archive.

Validation and test evidence never enter screening or proposal feedback.
