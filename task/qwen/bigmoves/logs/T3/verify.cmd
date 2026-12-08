set -euo pipefail; PY=/home/smorce/agent-manager-projects/qwen-shinka-engine/task/qwen/.venv/bin/python; T=$(mktemp -d); test -f task/qwen/bigmoves/bench_baseline.json; timeout 300 "$PY" task/qwen/scripts/bench_lm_head.py run --head reference --out "$T/ref.json" > "$T/log" 2>&1 || { tail -n 60 "$T/log"; exit 1; }; "$PY" - "$T/ref.json" <<'EOF'
import sys
import json, re, pathlib
def load(p):
    return {x["id"]: x["text"] for x in json.load(open(p))["prompts"]}
def grams(t):
    t = re.sub(r"\s+", " ", t).strip().lower()
    return {t[i:i+40] for i in range(max(1, len(t)-39))}
def disjoint(a, others):
    assert not set(a) & set(others), set(a) & set(others)
    G = set().union(*[grams(t) for t in others.values()]) if others else set()
    bad = [i for i, t in a.items() if grams(t) & G]
    assert not bad, bad
for p in (sys.argv[1], "task/qwen/bigmoves/bench_baseline.json"):
    d = json.load(open(p))
    for k in ("schema_version", "model_revision", "vocab_size", "hidden_size", "hidden_cache", "head", "bases", "timing", "vram"):
        assert k in d, (p, k)
    assert d["head"] == "reference" and d["vocab_size"] == 248320 and d["hidden_cache"]["steps"] == 10000
    b = d["bases"]["reference"]
    for k in ("bound_violations", "token_id_mismatches", "top1_logit_bf16_mismatches"):
        assert b[k] == 0, (p, k, b[k])
    for k in ("stage1_survivor_rate", "full_eval_rate"):
        assert {"p50", "p95", "max"} <= set(b[k]), (p, k)
    t = d["timing"]
    assert t["iters"] == 2000 and t["reference_ms"]["p50"] > 0 and t["head_ms"]["p50"] > 0 and "ratio_p50" in t
    assert d["vram"]["max_memory_allocated_mib"] > 0
vp = json.load(open("task/qwen/scripts/verify_prompts.json"))
ver = load("task/qwen/scripts/verify_prompts.json")
assert len(ver) * vp["max_new_tokens"] == 10000, (len(ver), vp["max_new_tokens"])
others = {}
for p in ("task/qwen/prompts_evolve.json", "task/qwen/prompts_holdout.json", "task/qwen/scripts/calib_prompts.json"):
    if pathlib.Path(p).exists():
        others.update(load(p))
disjoint(ver, others)
print("OK")
EOF
