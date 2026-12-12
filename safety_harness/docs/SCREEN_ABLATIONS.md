# Screen protocol v1 ablations

Keep `search.mode: parent_skill_screen`. The two boolean switches default to true:

| Group | `screen_guidance` | `screen_skill` |
| --- | --- | --- |
| Screen | true | true |
| minus-guidance | false | true |
| minus-skill | true | false |
| minus-both | false | false |

Complete Screen retains independent NavSkill-update and candidate-generation CLI sessions.
The CLI default is `claude-opus-5-5`; formal protocol configs must explicitly bind this
identity. Configured model identities are never silently replaced.

Unguided Screen requires two parents and three variants each. The proposer chooses
parents from the pre-iteration full-search archive; recovered and manual proposals
must meet the same contract. Neither session receives guidance.json, SCREENING.md,
progress.search.json, normalization.search.json, or historical screening decisions.
Raw search and pilot code, metrics, indexes and trajectories remain available.
The cumulative NavSkill remains available only when enabled. Ablation runs must begin
in separate run directories; changing a run's configuration is rejected on resume.

All eight members (two parents plus six variants) use one deterministic pilot subset.
All valid variant pairs compete on joint HV gain over the two-parent pilot union,
with frozen baseline normalization and origin. No per-parent winner quota applies.
Gain ties rounded to 12 decimals use seed, iteration and sorted candidate source
hashes; candidate names provide the final deterministic fallback. Fewer than two
valid variants or an unscored pilot parent fails explicitly. Full-search winners
remain subject to ordinary evaluation caching and iteration checkpoints.

NavSkill-off skips the entire NavSkill session, strategy staging, restoration and writes.
The candidate stage receives raw history. Any strategy output from the candidate
session is rejected. The installed old strategy, if present, is untouched.

`private/screen_joint/iteration_XX.json` retains every pair's HV gain and selected
pair. `screening/iteration_XX.json` preserves the reporting-compatible candidate
list. Unguided future sessions do not receive either selection artifact.

`private/proposer_attempts/<stage>/NNNN.json` retains raw usage and canonical input,
output and total tokens for every completed or timed-out CLI attempt. Top-level
usage takes precedence over modelUsage; cache/reasoning fields are not added again.
Missing input/output usage marks the total unknown. Attempt logs are separately
retained under `private/proposer_attempt_logs/`. Legacy proposer_usage files remain
latest-attempt compatibility views: do not sum these together with attempt records.
Coordinator budget integration must consume the immutable attempt stream and count
pilot/full/judge evaluation costs as well. Offline tests do not establish live
Claude authentication, benchmark performance, or budget-matched experimental results.
