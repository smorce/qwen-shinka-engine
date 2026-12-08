set -euo pipefail; PY=/home/smorce/agent-manager-projects/qwen-shinka-engine/task/qwen/.venv/bin/python; unset LM_HEAD_ARTIFACTS_DIR; cmp task/qwen/evaluate.py task/qwen_bigmoves/evaluate.py; cmp task/qwen/prompts_evolve.json task/qwen_bigmoves/prompts_evolve.json; cmp task/qwen/prompts_holdout.json task/qwen_bigmoves/prompts_holdout.json; git diff --quiet df462bb682a0 -- task/qwen/evaluate.py task/qwen/initial.py task/qwen/prompts_evolve.json task/qwen/prompts_holdout.json; T=$(mktemp -d); for i in 1 2 3; do timeout 175 "$PY" task/qwen_bigmoves/evaluate.py --program_path task/qwen_bigmoves/initial.py --results_dir "$T/r$i" > "$T/r$i.log" 2>&1 || { tail -n 60 "$T/r$i.log"; exit 1; }; done; grep -h "Timed" $T/r*.log; "$PY" - "$T" <<'EOF'
import json, statistics, sys
T = sys.argv[1]
base = json.load(open("task/qwen/bigmoves/BASELINE.json"))["median_tok_per_sec"]
c = [json.load(open(f"{T}/r{i}/correct.json")) for i in (1, 2, 3)]
m = [json.load(open(f"{T}/r{i}/metrics.json")) for i in (1, 2, 3)]
assert all(x["correct"] for x in c), c
for x in m:
    p = x["public"]
    assert x["combined_score"] > 0 and p["token_match_rate"] >= 0.98 and p["ppl_ratio"] <= 1.01, x
s = statistics.median(x["combined_score"] for x in m)
print("seed median", s, "baseline", base, [x["combined_score"] for x in m])
assert s >= base, (s, base)
EOF
