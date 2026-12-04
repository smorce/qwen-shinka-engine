#!/usr/bin/env bash
# 最小 sine_approx_headless 連携の実行スクリプト（どこから実行してもよい。内部でリポジトリルートへ移動する）。
#   bash task/logs/embedding_shinka/sine/run.sh [出力先ディレクトリ] < /dev/null
# 出力先の既定値は task/logs/embedding_shinka/sine/runs/<UTC 時刻>/ で、既存ディレクトリなら書き込まずに中止する
# （提出済みの sine/results/ と sine/run_stdout_stderr.log は上書き・削除しない）。
# 出力先に書くもの:
#   run_stdout_stderr.log    このスクリプトの全標準出力・標準エラー（実行コマンド・生出力・各 EXIT）
#   health.json              /health の応答本文
#   claude_auth_status.json  `claude auth status --json` から認証方式・課金モードのキーだけを抜き出したもの（メール等は出さない）
#   claude_stream.jsonl      headless が呼んだ Claude CLI の stream-json 生出力（claude_tee.sh 経由）
#   claude_billing_check.json  apiKeySource / authMethod / subscriptionType の検証結果
#   results/                 shinka_run の結果（programs.sqlite など）
#   sine_db_similarity.json  結果 DB の埋め込み・類似度の検証
#   EXIT                     スクリプト全体の終了コード
# 前提: EMBEDDING_LOG_DIR=task/logs/embedding_shinka EMBEDDING_MODEL=nomic-ai/CodeRankEmbed task/embedding/run_server.sh start 済み
# 最小構成: gen_0（初期個体）+ gen_1（変異 1 件）= --num_generations 2、並列数はすべて 1。
set -u
SINE_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SINE_DIR/../../../.."
ROOT="$(pwd)"
OUT="${1:-task/logs/embedding_shinka/sine/runs/$(date -u +%Y%m%dT%H%M%SZ)}"
if [ -e "$OUT" ]; then echo "ABORT: output directory already exists: $OUT" >&2; exit 98; fi
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
exec > >(tee "$OUT/run_stdout_stderr.log") 2>&1
finish() { echo "EXIT=$1"; echo "$1" > "$OUT/EXIT"; exit "$1"; }
# 実行したコマンドを引数までそのまま表示してから実行し、終了コードを表示する。
rec() { echo "\$ $(printf '%q ' "$@")"; "$@"; local rc=$?; echo "EXIT=$rc"; return $rc; }

export PATH="/home/smorce/.npm-global/bin:/home/smorce/.local/bin:$PATH"
CRED_VARS=(OPENAI_API_KEY OPENAI_ADMIN_KEY ANTHROPIC_API_KEY ANTHROPIC_AUTH_TOKEN
  GEMINI_API_KEY GOOGLE_API_KEY GOOGLE_GENAI_USE_VERTEXAI GOOGLE_APPLICATION_CREDENTIALS
  OPENROUTER_API_KEY DEEPSEEK_API_KEY AZURE_OPENAI_API_KEY LOCAL_OPENAI_API_KEY
  AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN AWS_BEARER_TOKEN_BEDROCK
  CLAUDE_CODE_OAUTH_TOKEN XAI_API_KEY HF_TOKEN HUGGING_FACE_HUB_TOKEN
  CLAUDE_CODE_USE_BEDROCK CLAUDE_CODE_USE_VERTEX ANTHROPIC_BASE_URL HEADLESS_CLAUDE_AUTH)
unset "${CRED_VARS[@]}"
CRED_RE='(_API_KEY|_ADMIN_KEY|_AUTH_TOKEN|_OAUTH_TOKEN|_BEARER_TOKEN[A-Z_]*|^AWS_ACCESS_KEY_ID|^AWS_SECRET_ACCESS_KEY|^AWS_SESSION_TOKEN)$'
export PYTHON_DOTENV_DISABLED=1
echo "### date: $(date -Iseconds)"
echo "### cwd: $ROOT"
echo "### out: $OUT"
echo "### API 認証情報・API 課金切替の unset 確認（値は出力しない）"
residual=()
for k in "${CRED_VARS[@]}"; do
  if [ -n "${!k+x}" ]; then echo "$k=<SET>"; residual+=("$k"); else echo "$k=<unset>"; fi
done
matched=$(env | cut -d= -f1 | grep -E "$CRED_RE"); grc=$?
echo "\$ env | cut -d= -f1 | grep -E '$CRED_RE'  -> grep EXIT=$grc (1 は該当なし) ${matched}"
if [ ${#residual[@]} -ne 0 ] || [ -n "$matched" ]; then echo "ABORT: API credentials still set"; finish 96; fi
for f in shinka/.env .env; do
  if [ -e "$f" ]; then echo "ABORT: dotenv file exists: $f"; finish 97; fi
done
echo "PYTHON_DOTENV_DISABLED=$PYTHON_DOTENV_DISABLED ; shinka/.env, ./.env: absent"

echo "### 埋め込みサーバ確認（HTTP 200 でなければ sine を実行しない）"
HEALTH_CMD=(curl -sS -o "$OUT/health.json" -w '%{http_code}' http://localhost:18080/health)
echo "\$ $(printf '%q ' "${HEALTH_CMD[@]}")"
http_code=$("${HEALTH_CMD[@]}"); hrc=$?
echo "curl stdout (-w '%{http_code}'): $http_code"
echo "curl EXIT=$hrc"
echo "\$ cat $OUT/health.json"; cat "$OUT/health.json" 2>/dev/null; echo
if [ "$hrc" -ne 0 ] || [ "$http_code" != "200" ]; then echo "ABORT: /health is not HTTP 200 (curl EXIT=$hrc, http_code=$http_code)"; finish 95; fi
echo "OK: /health HTTP 200"
rec /usr/lib/wsl/lib/nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv

echo "### Claude CLI の認証方式・課金モード確認（同じ環境。メール・組織 ID などの値は出さない）"
REAL_CLAUDE="$(command -v claude)"; echo "claude: $REAL_CLAUDE"; command -v npx
rec claude --version
echo "\$ claude auth status --json | python3 -I -c '<loggedIn/authMethod/apiProvider/subscriptionType/planTier だけを残す>'"
claude auth status --json | python3 -I -c '
import json, sys
d = json.load(sys.stdin)
keep = ("loggedIn", "authMethod", "apiProvider", "subscriptionType", "planTier")
out = {k: d.get(k) for k in keep}
out["omitted_keys"] = sorted(k for k in d if k not in keep)
print(json.dumps(out, ensure_ascii=False))' > "$OUT/claude_auth_status.json"
arc=("${PIPESTATUS[@]}"); echo "EXIT=${arc[0]} (claude), ${arc[1]} (filter)"
cat "$OUT/claude_auth_status.json"
if [ "${arc[0]}" -ne 0 ] || [ "${arc[1]}" -ne 0 ]; then echo "ABORT: claude auth status failed"; finish 94; fi
python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d["loggedIn"] is True and d["authMethod"]=="claude.ai" and d["apiProvider"]=="firstParty" and d["subscriptionType"] else 1)' "$OUT/claude_auth_status.json"
if [ $? -ne 0 ]; then echo "ABORT: not a claude.ai subscription login"; finish 93; fi
echo "OK: authMethod=claude.ai, apiProvider=firstParty, subscription login"

# headless は CLAUDE_BIN を優先して呼ぶ。ラッパー経由で stream-json の生出力を記録する。
export CLAUDE_BIN="$SINE_DIR/claude_tee.sh" CLAUDE_REAL_BIN="$REAL_CLAUDE" CLAUDE_STREAM_LOG="$OUT/claude_stream.jsonl"
: > "$CLAUDE_STREAM_LOG"
echo "CLAUDE_BIN=$CLAUDE_BIN CLAUDE_REAL_BIN=$CLAUDE_REAL_BIN CLAUDE_STREAM_LOG=$CLAUDE_STREAM_LOG"

CMD=(shinka/.venv/bin/shinka_run
  --task-dir shinka/examples/sine_approx_headless
  --results_dir "$OUT/results"
  --num_generations 2
  --config-fname "$SINE_DIR/config.yaml"
  --max-evaluation-jobs 1 --max-proposal-jobs 1 --max-db-workers 1
  --set "evo.embedding_model=local/nomic-ai/CodeRankEmbed@http://localhost:18080/v1")
echo "### 実行コマンド（標準入力は < /dev/null で閉じる）"
echo "\$ PYTHON_DOTENV_DISABLED=1 $(printf '%q ' "${CMD[@]}") < /dev/null"
"${CMD[@]}" < /dev/null 2>&1
rc=$?
echo "EXIT=$rc"
[ "$rc" -eq 0 ] || finish "$rc"

echo "### Claude CLI 呼び出しの認証方式検証（init.apiKeySource）"
rec python3 -I "$SINE_DIR/check_claude_stream.py" "$CLAUDE_STREAM_LOG" "$OUT/claude_auth_status.json" "$OUT/claude_billing_check.json" || finish 92

echo "### 結果 DB の埋め込み・類似度検証"
rec shinka/.venv/bin/python task/embedding/shinka_db_similarity.py \
  --db "$OUT/results/programs.sqlite" --out "$OUT/sine_db_similarity.json" || finish 91
rec /usr/lib/wsl/lib/nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv
finish 0
