#!/bin/bash
set -euo pipefail
args=("$@")
if [[ " $* " == *' -p '* ]]; then
    args+=(--effort low)
fi
/usr/bin/timeout --kill-after=5s 150s /home/smorce/.npm-global/bin/claude "${args[@]}" \
    2> >(/usr/bin/tee -a "$SMOKE_LOG_DIR/claude.stderr.log" >&2) \
    | /usr/bin/tee -a "$SMOKE_LOG_DIR/claude.jsonl"
