#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
uv=/home/smorce/.local/bin/uv
if [[ ! -x .venv/bin/python ]]; then
    "$uv" venv --python 3.12 .venv
fi
"$uv" pip sync --python .venv/bin/python requirements.txt
