#!/usr/bin/env bash
# usage: run_one.sh <results_dir>
set -uo pipefail
PY=/home/smorce/agent-manager-projects/qwen-shinka-engine/task/qwen/.venv/bin/python
D=$1; mkdir -p "$D"
snap() { echo "== $1 $(date -Is)"; /usr/lib/wsl/lib/nvidia-smi; echo "-- other python/GPU processes:"; ps -eo pid,etime,args | grep -E "\.venv/bin/python" | grep -v grep | cut -c1-300 || true; }
snap "nvidia-smi before" > "$D/nvidia_smi_before.log" 2>&1
CMD="$PY task/qwen/evaluate.py --program_path task/qwen/initial.py --results_dir $D"
echo "command: $CMD" > "$D/run.log"
$CMD 2>&1 | tee -a "$D/run.log"
rc=${PIPESTATUS[0]}; echo "exit=$rc" | tee -a "$D/run.log"
snap "nvidia-smi after" > "$D/nvidia_smi_after.log" 2>&1
exit $rc
