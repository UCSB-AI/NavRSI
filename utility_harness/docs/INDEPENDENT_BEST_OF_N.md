# Independent best-of-N

Set `search.mode: independent_best_of_n`, `search.iterations: 1` and
`search.best_of_n_candidates: N`. Each proposal runs in a fresh CLI session with
only the same immutable baseline snapshot. Generated proposals do not see each
other's code, results or strategy. Generate the whole pool before evaluating it.

Resume reuses completed proposals and their usage records. Increasing the pool
size in the same one-round run adds only missing samples; re-run final validation
before freezing. Baseline snapshots, task partitions, agent/judge configuration,
endpoint identity and evaluation fingerprints must match.

Compare methods on utility, mean total agent tokens and mean requested tool calls.
Proposer token/call costs are retained separately under `private/proposer_usage/`.
