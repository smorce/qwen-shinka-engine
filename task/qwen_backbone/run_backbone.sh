#!/bin/bash
set -euo pipefail
exec </dev/null
export PATH=/home/smorce/.npm-global/bin:/home/smorce/.local/bin:/usr/bin:/bin
task_dir="$(cd -- "$(/usr/bin/dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$task_dir/../.." && pwd)"
cd -- "$root"

if [[ $# != 1 || ! "$1" =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: /bin/bash task/qwen_backbone/run_backbone.sh GENS" >&2
    exit 2
fi
gens="$1"
out="$task_dir/results/backbone"
/usr/bin/mkdir -p -- "$task_dir/results"
if [[ -d "$out" ]]; then
    /usr/bin/mkdir -p -- "$out/reruns"
    out="$out/reruns/$(/usr/bin/date -u +%Y%m%dT%H%M%S%NZ)"
fi
/usr/bin/mkdir -- "$out"
exec > >( /usr/bin/tee "$out/run.log" ) 2>&1

server="/home/smorce/agent-manager-local/swarm-worktrees/3d058adee98b/T2/task/embedding/run_server.sh"  # embedding venv exists only in the T2 worktree
server_started=0
runtime=
finish() {
    local status=$?
    if (( server_started )); then
        /bin/bash "$server" stop || { if (( status == 0 )); then status=1; fi; }
    fi
    if [[ -n "$runtime" ]]; then
        /usr/bin/rm -rf -- "$runtime"
    fi
    printf '%s\n' "$status" > "$out/EXIT"
    printf 'EXIT=%s\n' "$status"
    exit "$status"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# ログに出すのは変数名と unset 状態だけとする。
required_unset=(
    OPENAI_API_KEY OPENAI_BASE_URL CODEX_API_KEY LOCAL_OPENAI_API_KEY
    ANTHROPIC_API_KEY ANTHROPIC_AUTH_TOKEN ANTHROPIC_BASE_URL CLAUDE_CODE_OAUTH_TOKEN
    GEMINI_API_KEY GOOGLE_API_KEY GOOGLE_APPLICATION_CREDENTIALS
    CLAUDE_CODE_USE_BEDROCK CLAUDE_CODE_USE_VERTEX CLAUDE_CODE_USE_FOUNDRY
    AWS_PROFILE ANTHROPIC_CUSTOM_HEADERS HF_TOKEN HEADLESS_CLAUDE_AUTH
    CLAUDE_CONFIG_DIR CLOUDSDK_CONFIG GOOGLE_CLOUD_PROJECT GOOGLE_CLOUD_LOCATION
    GOOGLE_GENAI_USE_VERTEXAI
)
pattern='^(AWS_|ANTHROPIC_|AZURE_OPENAI_|OPENAI_|LOCAL_OPENAI_|GEMINI_|GOOGLE_GENAI_|CLOUDSDK_AUTH_|CLAUDE_CODE_(USE_|OAUTH|SKIP_.*AUTH|ENABLE_GATEWAY)|HEADLESS_.*AUTH)|(^((GOOGLE|CODEX|HF|HUGGING_?FACE)_).*(KEY|TOKEN|ENDPOINT|BASE_URL))|(_API_?KEY|_ACCESS_TOKEN|_AUTH_TOKEN|_OAUTH_TOKEN|_BEARER_TOKEN|_CLIENT_SECRET)$'
unset "${required_unset[@]}"
while IFS= read -r name; do
    if [[ "$name" =~ $pattern ]]; then
        unset "$name"
        required_unset+=("$name")
    fi
done < <(compgen -e)
for name in "${required_unset[@]}"; do
    if [[ -v "$name" ]]; then
        printf 'Credential variable remains set: %s\n' "$name" >&2
        exit 1
    fi
    printf '%s=<unset>\n' "$name"
done > "$out/environment.log"
export PYTHON_DOTENV_DISABLED=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1
unset EMBEDDING_HF_HOME EMBEDDING_MODEL_DIR UV_PROJECT_ENVIRONMENT

for directory in "$out" "$root/task/embedding" "$root/shinka"; do
    while [[ "$directory" != / ]]; do
        if [[ -e "$directory/.env" || -L "$directory/.env" ]]; then
            printf 'Dotenv file exists: %s/.env\n' "$directory" >&2
            exit 1
        fi
        directory="${directory%/*}"
        directory="${directory:-/}"
    done
done

venv_dir="$root/task/qwen/.venv"
python="$venv_dir/bin/python"
# shinka venv exists only in the Flight-2 T2 worktree (production runs used it there too).
shinka_venv="/home/smorce/agent-manager-local/swarm-worktrees/3d058adee98b/T2/task/qwen/.venv/shinka"
shinka_python="$shinka_venv/bin/python"
runner="$shinka_venv/bin/shinka_run"
codex=/home/smorce/.npm-global/bin/codex
claude=/home/smorce/.npm-global/bin/claude
export SHINKA_ANTIGRAVITY_BINARY=/home/smorce/.local/bin/agy
export SHINKA_HEADLESS_COMMAND='/usr/bin/npx --offline -y @roberttlange/headless@0.6.1'
export SHINKA_HEADLESS_TIMEOUT=180
for file in "$task_dir"/{evaluate.py,initial.py,prompts_evolve.json,prompts_holdout.json} \
    "$root/task/embedding/dedup.py" "$server" "$task_dir/run_backbone.sh" \
    "$root/task/qwen/results/check_billing.py"; do
    if [[ ! -s "$file" || ! -r "$file" ]]; then
        printf 'Missing input: %s\n' "$file" >&2
        exit 1
    fi
    /usr/bin/sha256sum "$file"
done > "$out/inputs.sha256"
for executable in "$python" "$shinka_python" "$runner" "/home/smorce/agent-manager-local/swarm-worktrees/3d058adee98b/T2/task/embedding/.venv/bin/python" \
    "$codex" "$claude" "$SHINKA_ANTIGRAVITY_BINARY" /usr/bin/npx; do
    if [[ ! -x "$executable" ]]; then
        printf 'Missing executable: %s\n' "$executable" >&2
        exit 1
    fi
    printf 'Executable: %s\n' "$executable"
done

/usr/bin/cat > "$out/config.yaml" <<YAML
max_evaluation_jobs: 1
max_proposal_jobs: 1
max_db_workers: 1
evo:
  num_generations: $gens
  llm_models: ["headless/codex@gpt-6.2-sol"]
  llm_dynamic_selection: ucb
  llm_dynamic_selection_kwargs:
    seed: 12
  task_sys_msg: >-
    Optimize Qwen3.5-0.8B greedy decoding throughput in CUDA BF16.
    The program decodes with ONE CUDA graph per step over static
    buffers (static KV / DeltaNet state, GPU position counter) plus an
    exact INT8-screened LM head inside the same graph. You may rewrite
    the ENTIRE EVOLVE-BLOCK (patch type full) or return one
    SEARCH/REPLACE block (patch type diff); follow the format the user
    message requests. Open areas: fusing kernels inside the graph
    (DeltaNet state update / gate / conv shift, FFN projections and
    SwiGLU, attention RoPE + static KV write, Add+RMSNorm), the EOS
    readback period K (batching token readbacks), in-place workspace
    reuse. Hard constraints: keep the decode_greedy signature and
    return contract; the evaluator requires at least 98% token
    agreement and at most 1.01x reference perplexity, then scores
    median decode tokens per second. Do NOT break the graph skeleton:
    static buffer addresses and shapes, the capture/replay lifecycle,
    the prefill-to-static handoff, or the eager fallback for over-long
    inputs. Do NOT weaken the INT8 head bounds, margins or final
    full-precision rescoring. Generated tokens must be identical between the return_logits=False and return_logits=True modes (the evaluator checks this); keep both modes on the same code path. Prefer small, local diff changes over full rewrites of this large program: every full rewrite in the previous run failed correctness. No torch.compile (known dead end on this
    hybrid DeltaNet model). Do not use tools, do not read or list
    files, and do not ask questions. The full current program is in
    the user message. Reply with the patch as plain text only.
  patch_types: [full, diff]
  patch_type_probs: [0.25, 0.75]
  max_patch_resamples: 2
  max_patch_attempts: 2
  max_novelty_attempts: 1
  embedding_model: "local/nomic-ai/CodeRankEmbed@http://localhost:18080/v1"
  novelty_llm_models: null
  code_embed_sim_threshold: 1.0
  meta_rec_interval: null
db:
  num_islands: 1
  archive_size: 64
  num_archive_inspirations: 1
  num_top_k_inspirations: 1
job:
  python_executable: "$python"
  time: "00:03:00"
YAML

"$python" - "$task_dir" <<'PY'
import ast
import json
from pathlib import Path
import sys

task = Path(sys.argv[1])
for name in ("evaluate.py", "initial.py"):
    ast.parse((task / name).read_bytes(), filename=name)
for name in ("prompts_evolve.json", "prompts_holdout.json"):
    prompts = json.loads((task / name).read_text())["prompts"]
    if not prompts or not all(item["text"] for item in prompts):
        sys.exit(f"No usable prompts in {name}.")
PY
/usr/lib/wsl/lib/nvidia-smi --query-gpu=name,memory.free --format=csv
# This run uses Codex only (Claude weekly-limited, Antigravity weekly quota 0% until 2026-12-13).
# The shared checker verifies all three providers and exits nonzero if any is unavailable;
# record its full evidence, then gate on the provider this run actually uses.
"$shinka_python" "$root/task/qwen/results/check_billing.py" \
    "$out" "$codex" "$claude" "$SHINKA_ANTIGRAVITY_BINARY" </dev/null || true
"$shinka_python" - "$out/billing_preflight.json" <<'PYEOF'
import json, sys
report = json.load(open(sys.argv[1]))
codex = report["providers"]["codex"]
if not codex.get("ok") or not codex.get("ordinary_usage_allowed"):
    sys.exit("Codex billing/quota could not be verified for this run.")
print("Codex-only billing gate passed (other providers recorded in billing_preflight.json).")
PYEOF

# headless がプロンプト用に開いた stdin を引数へ移し、実 CLI は /dev/null で起動する。
# ラッパーの stdout にも元のストリームを渡し、headless の応答処理を保つ。
runtime=$(/usr/bin/mktemp -d "$venv_dir/smoke.XXXXXXXX")
export SMOKE_LOG_DIR="$out"
/usr/bin/cat > "$runtime/codex" <<'CODEX'
#!/bin/bash
set -euo pipefail
args=("$@")
if [[ "${args[-1]:-}" == - ]]; then
    args[-1]="$(</dev/stdin)"
fi
/home/smorce/.npm-global/bin/codex -c 'forced_login_method="chatgpt"' \
    -c 'model_provider="openai"' "${args[@]}" </dev/null \
    2> >(/usr/bin/tee -a "$SMOKE_LOG_DIR/codex.stderr.log" >&2) \
    | /usr/bin/tee -a "$SMOKE_LOG_DIR/codex.jsonl"
CODEX
/usr/bin/cat > "$runtime/claude" <<'CLAUDE'
#!/bin/bash
set -euo pipefail
args=("$@")
if [[ " $* " == *' -p '* ]]; then
    args+=(--effort low --setting-sources '' --strict-mcp-config --tools '' --disable-slash-commands)
fi
/usr/bin/timeout --kill-after=5s 150s /home/smorce/.npm-global/bin/claude "${args[@]}" \
    2> >(/usr/bin/tee -a "$SMOKE_LOG_DIR/claude.stderr.log" >&2) \
    | /usr/bin/tee -a "$SMOKE_LOG_DIR/claude.jsonl"
CLAUDE
/usr/bin/chmod +x "$runtime/codex" "$runtime/claude"
/usr/bin/sha256sum "$runtime/codex" "$runtime/claude" > "$out/wrappers.sha256"
export PATH="$runtime:$PATH"
export CLAUDE_CODE_BIN="$runtime/claude"

export EMBEDDING_MODEL=nomic-ai/CodeRankEmbed EMBEDDING_PORT=18080 EMBEDDING_THREADS=4
export EMBEDDING_LOG_DIR="$out"
if ! /usr/bin/curl --noproxy '*' --max-time 2 -fsS http://localhost:18080/health -o "$out/health.json"; then
    /bin/bash "$server" start
    server_started=1
    for (( probe=0; probe<60; probe++ )); do
        if /usr/bin/curl --noproxy '*' --max-time 2 -fs http://localhost:18080/health -o "$out/health.json"; then
            break
        fi
        /bin/bash "$server" status >/dev/null
        /usr/bin/sleep 2
    done
fi
"$python" - "$out/health.json" <<'PY'
import json
from pathlib import Path
import sys

health = json.loads(Path(sys.argv[1]).read_text())
expected = {
    "status": "ok", "model": "nomic-ai/CodeRankEmbed",
    "revision": "3c4b60807d71f79b43f3c4363786d9493691f8b1", "device": "cpu",
    "dimensions": 768, "hf_auth_header_sent": False,
}
if any(health.get(key) != value for key, value in expected.items()):
    sys.exit("Unexpected CodeRankEmbed server health response.")
print("CodeRankEmbed health check passed.")
PY

cmd=("$runner" --task-dir "$task_dir" --results_dir "$out/shinka"
     --num_generations "$gens" --config-fname "$out/config.yaml")
printf '%q ' /usr/bin/timeout --kill-after=15s 105m "${cmd[@]}"
printf '< /dev/null\n'
run_status=0
/usr/bin/timeout --kill-after=15s 105m "${cmd[@]}" </dev/null || run_status=$?
printf '%s\n' "$run_status" > "$out/SHINKA_EXIT"
printf 'shinka_run EXIT=%s\n' "$run_status"

"$python" - "$out" <<'PY'
import json, sqlite3, sys
from contextlib import closing
from pathlib import Path

out = Path(sys.argv[1])
db_path = out / "shinka/programs.sqlite"
programs = []
with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)) as db:
    db.row_factory = sqlite3.Row
    for row in db.execute(
        "SELECT id, generation, correct, combined_score, metadata "
        "FROM programs ORDER BY generation, id"
    ):
        programs.append({
            "id": row["id"], "generation": row["generation"],
            "model": json.loads(row["metadata"] or "{}").get("model_name"),
            "correct": bool(row["correct"]),
            "combined_score": row["combined_score"],
        })
best = {}
for p in programs:
    if p["correct"] and p["generation"] > 0:
        m = p["model"] or "?"
        if p["combined_score"] > best.get(m, {}).get("combined_score", -1):
            best[m] = p
summary = {"programs": programs, "best_correct_mutations": best}
(out / "backbone_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
for p in programs:
    print(f"gen {p['generation']} {p['model']} correct={p['correct']} "
          f"score={p['combined_score']}")
print("BEST:", json.dumps(best, ensure_ascii=False))
PY
exit "$run_status"
