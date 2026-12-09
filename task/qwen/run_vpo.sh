#!/bin/bash
set -euo pipefail
exec </dev/null
export PATH=/home/smorce/.npm-global/bin:/home/smorce/.local/bin:/usr/bin:/bin
task_dir="$(cd -- "$(/usr/bin/dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$task_dir/../.." && pwd)"
cd -- "$root"

if [[ $# != 2 || ! "$1" =~ ^(control|vpo)$ || ! "$2" =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: task/qwen/run_vpo.sh {control|vpo} GENS (positive integer)" >&2
    exit 2
fi
mode="$1"
gens="$2"
calibration="$task_dir/vpo_calibration2.json"
threshold=$(/usr/bin/python3 - "$calibration" <<'PYTHON'
import json
import math
import sys
from pathlib import Path

try:
    calibration = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    if calibration.get("decision") == "STOP":
        sys.exit("VPO calibration STOP. Control and VPO runs are disabled.")
    if calibration.get("decision") != "PROCEED" or calibration.get("metric") != "jaccard_diff":
        raise ValueError("expected PROCEED with metric jaccard_diff")
    threshold = calibration.get("threshold")
    if type(threshold) not in (int, float) or not math.isfinite(threshold):
        raise ValueError("expected a finite numeric threshold")
except (AttributeError, OSError, ValueError, OverflowError) as error:
    sys.exit(f"Invalid VPO calibration: {error}")
print(repr(threshold))
PYTHON
)
# 同じ作業コピーで control の起動と VPO 設定の作成が交差しないようにする。
exec {task_lock}<"$task_dir"
if ! /usr/bin/flock -n "$task_lock"; then
    printf 'Another VPO round 2 launcher is using task directory: %s\n' "$task_dir" >&2
    exit 1
fi
diversity_config="$task_dir/diversity.json"
if [[ -e "$diversity_config" || -L "$diversity_config" ]]; then
    printf 'Diversity configuration already exists: %s\n' "$diversity_config" >&2
    exit 1
fi

out="$task_dir/results/vpo2_control"
if [[ "$mode" == vpo ]]; then
    out="$task_dir/results/vpo2_trial"
fi
/usr/bin/mkdir -p -- "$task_dir/results"
if ! /usr/bin/mkdir -- "$out" 2>/dev/null; then
    if [[ ! -d "$out" || -L "$out" ]]; then
        printf 'Cannot create results directory: %s\n' "$out" >&2
        exit 1
    fi
    /usr/bin/mkdir -p -- "$out/reruns"
    out=$(/usr/bin/mktemp -d -- "$out/reruns/$(/usr/bin/date -u +%Y%m%dT%H%M%S%NZ).XXXXXXXX")
fi
out="$(cd -- "$out" && pwd -P)"
exec > >(/usr/bin/tee "$out/run.log") 2>&1
printf 'Results directory: %s\n' "$out"
printf 'Mode: %s, generations: %s, calibration: PROCEED (%s)\n' "$mode" "$gens" "$threshold"

runtime=
runner_pid=
run_status=not_started
finish() {
    local status=$?
    trap '' HUP INT TERM
    if [[ -n "$runner_pid" ]]; then
        kill -TERM "$runner_pid" 2>/dev/null || true
        run_status=0
        wait "$runner_pid" || run_status=$?
    fi
    if [[ -n "$runtime" ]]; then
        # 専用ディレクトリの設定と同一 inode の場合に限り削除する。
        if [[ ! -L "$diversity_config" && "$diversity_config" -ef "$runtime/diversity.json" ]]; then
            /usr/bin/rm -- "$diversity_config" || status=1
        fi
        /usr/bin/rm -rf -- "$runtime" || status=1
    fi
    printf '%s\n' "$run_status" > "$out/SHINKA_EXIT"
    printf 'SHINKA_EXIT=%s\n' "$run_status"
    printf '%s\n' "$status" > "$out/EXIT"
    printf 'EXIT=%s\n' "$status"
    exit "$status"
}
trap finish EXIT
trap 'exit 129' HUP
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

for directory in "$out" "$root/shinka"; do
    while [[ "$directory" != / ]]; do
        if [[ -e "$directory/.env" || -L "$directory/.env" ]]; then
            printf 'Dotenv file exists: %s/.env\n' "$directory" >&2
            exit 1
        fi
        directory="${directory%/*}"
        directory="${directory:-/}"
    done
done

qwen_python="$task_dir/.venv/bin/python"
shinka_python="$task_dir/.venv/shinka/bin/python"
codex=/home/smorce/.npm-global/bin/codex
claude=/home/smorce/.npm-global/bin/claude
export SHINKA_HEADLESS_COMMAND='/usr/bin/npx --offline -y @roberttlange/headless@0.6.1'
export SHINKA_HEADLESS_TIMEOUT=180
export PYTHONPATH="$root/shinka"
for file in "$task_dir"/{evaluate.py,initial.py,prompts_evolve.json,prompts_holdout.json,run_vpo.sh,results/check_billing.py} \
    "$calibration" "$root/shinka/shinka"/{cli/run.py,core/async_runner.py,core/diversity_metric.py}; do
    if [[ ! -s "$file" || ! -r "$file" ]]; then
        printf 'Missing input: %s\n' "$file" >&2
        exit 1
    fi
    /usr/bin/sha256sum "$file"
done > "$out/inputs.sha256"
for executable in "$qwen_python" "$shinka_python" "$codex" "$claude" /usr/bin/npx; do
    if [[ ! -x "$executable" ]]; then
        printf 'Missing executable: %s\n' "$executable" >&2
        exit 1
    fi
done

"$shinka_python" - "$root/shinka/shinka" <<'PYTHON'
import sys
from pathlib import Path

import shinka
from shinka.core import async_runner, diversity_metric
from shinka.cli import run

expected = Path(sys.argv[1]).resolve()
for module in (shinka, async_runner, diversity_metric, run):
    location = Path(module.__file__).resolve()
    if not location.is_relative_to(expected):
        sys.exit(f"Expected vendored Shinka under {expected}, loaded {location}.")
print(f"Shinka Python: {sys.executable}, package: {shinka.__file__}")
PYTHON
"$qwen_python" - "$task_dir" <<'PYTHON'
from pathlib import Path
import sys

task = Path(sys.argv[1]).resolve()
if Path(sys.prefix).resolve().parent != task:
    sys.exit(f"Qwen evaluation Python must use the task-local environment: {task}")
print(f"Qwen evaluation Python: {sys.executable}")
PYTHON

optimisation_line="Make one local speed optimization and return one SEARCH/REPLACE block."
reply_block="    Reply with the SEARCH/REPLACE block as plain text only."
if [[ "$mode" == vpo ]]; then
    optimisation_line="Make one local optimization for your declared specialisation and return one SEARCH/REPLACE block."
    reply_block="    Start your <DESCRIPTION> section with exactly one declaration line chosen from
    Specialisation: speed, Specialisation: memory, and Specialisation: simplicity.
    If Recent failures to avoid contains a Specialisations to avoid list,
    choose a label outside that list. Keep the declaration in DESCRIPTION
    and return the SEARCH/REPLACE block as plain text."
fi

/usr/bin/cat > "$out/config.yaml" <<YAML
max_evaluation_jobs: 1
max_proposal_jobs: 1
max_db_workers: 1
evo:
  num_generations: $gens
  llm_models: ["headless/codex@gpt-6.2-sol", "headless/claude@claude-opus-5-5"]
  llm_dynamic_selection: ucb
  llm_dynamic_selection_kwargs:
    seed: 12
  task_sys_msg: >-
    Optimize Qwen3.5-0.8B greedy decoding throughput in CUDA BF16.
    $optimisation_line
    Limit SEARCH to one to four contiguous lines copied from the selected
    current program in the user message. Before answering, check that this
    exact text appears once inside its EVOLVE-BLOCK. Preserve indentation
    and all spaces. Use the exact markers without a Markdown code fence.
    Avoid changing the decode algorithm or introducing CUDA graph capture.
    Known dead end: wrapping the model or model.forward in torch.compile
    (any mode, including fullgraph) fails evaluation on this hybrid
    DeltaNet model; do not propose it. Prefer small, local changes.
    Do not use tools, do not read or list files, and do not ask
    questions. The full current program is in the user message.
$reply_block
    Edit only inside the EVOLVE-BLOCK; preserve the markers and all bytes
    outside them. Preserve the model, dtype, token outputs, logits, KV cache,
    shapes and EOS behavior. The evaluator requires at least 98% token
    agreement and at most 1.01x reference perplexity, then scores median
    decode tokens per second. Avoid changes specific to evaluation prompts.
  patch_types: [diff]
  patch_type_probs: [1.0]
  max_patch_resamples: 2
  max_patch_attempts: 2
  max_novelty_attempts: 1
  embedding_model: null
  novelty_llm_models: null
  code_embed_sim_threshold: 1.0
  meta_rec_interval: null
db:
  num_islands: 1
  archive_size: 64
  num_archive_inspirations: 1
  num_top_k_inspirations: 1
job:
  python_executable: "$qwen_python"
  time: "00:03:00"
YAML

"$qwen_python" - "$task_dir" <<'PY'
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
/usr/bin/sha256sum "$out/config.yaml" >> "$out/inputs.sha256"
gpu_query=/usr/lib/wsl/lib/nvidia-smi
if [[ ! -x "$gpu_query" ]]; then
    gpu_query="$(command -v nvidia-smi)" || { echo "Missing executable: nvidia-smi" >&2; exit 1; }
fi
"$gpu_query" --query-gpu=name,memory.free --format=csv

# 既存の契約確認から、使用する二つのプロバイダーの検査を呼び出す。
"$shinka_python" - "$task_dir/results/check_billing.py" "$out" "$codex" "$claude" <<'PYTHON'
import json
import runpy
import sys
from datetime import datetime, timezone
from pathlib import Path

path, output, codex, claude = sys.argv[1:]
checks = runpy.run_path(path)
report = {"checked_at": datetime.now(timezone.utc).isoformat(), "providers": {}}
for name, binary in (("codex", codex), ("claude", claude)):
    evidence = report["providers"][name] = {}
    try:
        checks[f"check_{name}"](binary, evidence)
    except Exception as error:
        evidence.update(ok=False, error=str(error))
    else:
        evidence["ok"] = True
report["ok"] = all(provider["ok"] for provider in report["providers"].values())
result = json.dumps(report, ensure_ascii=False, indent=2)
(Path(output) / "billing_preflight.json").write_text(result + "\n", encoding="utf-8")
print(result, flush=True)
if not report["ok"]:
    sys.exit("Billing or included usage could not be verified. Mutation generation was not started.")
PYTHON

# headless がプロンプト用に開いた stdin を引数へ移し、実 CLI は /dev/null で起動する。
# ラッパーの stdout にも元のストリームを渡し、headless の応答処理を保つ。
runtime=$(/usr/bin/mktemp -d "$task_dir/.vpo2.XXXXXXXX")
export VPO_LOG_DIR="$out"
/usr/bin/cat > "$runtime/provider" <<'PROVIDER'
#!/bin/bash
set -euo pipefail
provider="${0##*/}"
args=("$@")
for (( i=0; i+1<${#args[@]}; i++ )); do
    if [[ "${args[i]}" == --model && "${args[i+1]}" =~ ^[a-zA-Z0-9._-]+$ ]]; then
        printf '%s\t%s\n' "$provider" "${args[i+1]}" >> "$VPO_LOG_DIR/models_used.tsv"
        break
    fi
done
if [[ "$provider" == codex ]]; then
    if (( ${#args[@]} )) && [[ "${args[-1]}" == - ]]; then
        args[-1]="$(</dev/stdin)"
    fi
    /home/smorce/.npm-global/bin/codex -c 'forced_login_method="chatgpt"' \
        -c 'model_provider="openai"' "${args[@]}" </dev/null \
        2> >(/usr/bin/tee -a "$VPO_LOG_DIR/codex.stderr.log" >&2) \
        | /usr/bin/tee -a "$VPO_LOG_DIR/codex.jsonl"
    exit
fi
if [[ " $* " == *' -p '* ]]; then
    args+=(--effort low --setting-sources '' --strict-mcp-config --tools '' --disable-slash-commands)
fi
/usr/bin/timeout --kill-after=5s 150s /home/smorce/.npm-global/bin/claude "${args[@]}" \
    2> >(/usr/bin/tee -a "$VPO_LOG_DIR/claude.stderr.log" >&2) \
    | /usr/bin/tee -a "$VPO_LOG_DIR/claude.jsonl"
PROVIDER
/usr/bin/chmod +x "$runtime/provider"
/usr/bin/ln -s -- provider "$runtime/codex"
/usr/bin/ln -s -- provider "$runtime/claude"
/usr/bin/sha256sum "$runtime/provider" > "$out/wrappers.sha256"
export PATH="$runtime:${shinka_python%/*}:$PATH"
export CLAUDE_CODE_BIN="$runtime/claude"

if [[ "$mode" == vpo ]]; then
    printf '{"metric":"jaccard_diff","threshold":%s}\n' "$threshold" > "$runtime/diversity.json"
    if ! /usr/bin/ln -T -- "$runtime/diversity.json" "$diversity_config"; then
        printf 'Could not exclusively create diversity configuration: %s\n' "$diversity_config" >&2
        exit 1
    fi
    /usr/bin/sha256sum "$diversity_config" >> "$out/inputs.sha256"
elif [[ -e "$diversity_config" || -L "$diversity_config" ]]; then
    printf 'Control requires an absent diversity configuration: %s\n' "$diversity_config" >&2
    exit 1
fi

cmd=("$shinka_python" -m shinka.cli.run --task-dir "$task_dir" --results_dir "$out/shinka"
     --num_generations "$gens" --config-fname "$out/config.yaml")
printf '%q ' /usr/bin/timeout --kill-after=15s 105m "${cmd[@]}"
printf '< /dev/null\n'
/usr/bin/timeout --kill-after=15s 105m "${cmd[@]}" </dev/null &
runner_pid=$!
run_status=0
wait "$runner_pid" || run_status=$?
runner_pid=

if [[ ! -f "$out/shinka/programs.sqlite" ]]; then
    if (( run_status == 0 )); then
        echo "Shinka produced no program database." >&2
        exit 1
    fi
    exit "$run_status"
fi

"$qwen_python" - "$out" <<'PY'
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
        metadata = json.loads(row["metadata"] or "{}")
        programs.append({
            "id": row["id"], "generation": row["generation"],
            "model": metadata.get("model_name"),
            "correct": bool(row["correct"]),
            "diversity_rejected": bool(metadata.get("diversity_rejected")),
            "combined_score": row["combined_score"],
        })
best = {}
for p in programs:
    if p["correct"] and not p["diversity_rejected"] and p["generation"] > 0:
        m = p["model"] or "?"
        if p["combined_score"] > best.get(m, {}).get("combined_score", -1):
            best[m] = p
summary = {"programs": programs, "best_correct_mutations": best}
(out / "vpo_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
for p in programs:
    print(f"gen {p['generation']} {p['model']} correct={p['correct']} "
          f"score={p['combined_score']} diversity_rejected={p['diversity_rejected']}")
print("BEST:", json.dumps(best, ensure_ascii=False))
PY
exit "$run_status"
