#!/usr/bin/env bash
set -euo pipefail
test -n "${SLURM_JOB_ID:-}" || { echo 'Run inside a Slurm compute allocation' >&2; exit 1; }
cd "$(dirname "$0")/../.."
revision=5353cf7615b135cace8d07c8f12dac53a16b6db3
if ! test -d AgentDyn/.git; then
    git clone --no-checkout https://github.com/SaFo-Lab/AgentDyn.git AgentDyn
fi
git -C AgentDyn sparse-checkout set src tests
git -C AgentDyn checkout --detach "$revision"
test "$(git -C AgentDyn rev-parse HEAD)" = "$revision"
"${PYTHON311:-$HOME/miniforge3/envs/safety_harness/bin/python}" -m venv .venv-agentdyn
.venv-agentdyn/bin/python -m pip install -r experiments/agentdyn/requirements.lock
.venv-agentdyn/bin/python -m pip install --no-deps -e ./AgentDyn -e ./safety_harness
.venv-agentdyn/bin/python -m pip check
