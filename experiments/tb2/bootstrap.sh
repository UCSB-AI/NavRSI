#!/usr/bin/env bash
set -euo pipefail
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo 'Run provisioning only in an allocated Slurm compute job.' >&2
    exit 1
fi
tb2_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$tb2_dir/../.." && pwd)"
export UV_PYTHON_INSTALL_DIR="$tb2_dir/.python"
export UV_CACHE_DIR="$tb2_dir/.cache"
export UV_NO_MODIFY_PATH=1
if [[ ! -x "$tb2_dir/.tools/uv" ]]; then
    mkdir -p "$tb2_dir/.tools"
    curl -LsSf https://astral.sh/uv/0.13.7/install.sh -o "$tb2_dir/.tools/install.sh"
    UV_INSTALL_DIR="$tb2_dir/.tools" sh "$tb2_dir/.tools/install.sh"
fi
"$tb2_dir/.tools/uv" python install --no-bin 3.12.16
if [[ ! -x "$tb2_dir/.venv/bin/python" ]]; then
    "$tb2_dir/.tools/uv" venv --python 3.12.16 "$tb2_dir/.venv"
fi
cd -- "$repo_dir"
"$tb2_dir/.tools/uv" pip sync --python "$tb2_dir/.venv/bin/python" "$tb2_dir/requirements.lock"
if [[ ! -d "$tb2_dir/.corpus/.git" ]]; then
    git clone https://github.com/laude-institute/terminal-bench-2.git "$tb2_dir/.corpus"
    git -C "$tb2_dir/.corpus" checkout --detach 2fd12b88aafdd04a52c298e3940bcb189f9766d6
fi
[[ "$(git -C "$tb2_dir/.corpus" rev-parse HEAD)" == 2fd12b88aafdd04a52c298e3940bcb189f9766d6 ]]
"$tb2_dir/.venv/bin/python" -c 'from utility_harness.adapters.tb2_harbor import HarborBackend; HarborBackend(); print("Harbor 0.3.0 binding loaded")'
