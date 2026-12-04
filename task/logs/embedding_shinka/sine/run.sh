#!/usr/bin/env bash
# 最小 sine_approx_headless 連携の実行スクリプト（作業ディレクトリ: リポジトリルート）。
#   bash task/logs/embedding_shinka/sine/run.sh > task/logs/embedding_shinka/sine/run_stdout_stderr.log 2>&1 < /dev/null
# 前提: EMBEDDING_LOG_DIR=task/logs/embedding_shinka EMBEDDING_MODEL=nomic-ai/CodeRankEmbed task/embedding/run_server.sh start 済み
# 最小構成: gen_0（初期個体）+ gen_1（変異 1 件）= --num_generations 2、並列数はすべて 1。
set -u
cd "$(dirname "$0")/../../../.."
ROOT="$(pwd)"
export PATH="/home/smorce/.npm-global/bin:/home/smorce/.local/bin:$PATH"
CRED_VARS=(OPENAI_API_KEY OPENAI_ADMIN_KEY ANTHROPIC_API_KEY ANTHROPIC_AUTH_TOKEN
  GEMINI_API_KEY GOOGLE_API_KEY GOOGLE_GENAI_USE_VERTEXAI GOOGLE_APPLICATION_CREDENTIALS
  OPENROUTER_API_KEY DEEPSEEK_API_KEY AZURE_OPENAI_API_KEY LOCAL_OPENAI_API_KEY
  AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN AWS_BEARER_TOKEN_BEDROCK
  CLAUDE_CODE_OAUTH_TOKEN XAI_API_KEY HF_TOKEN)
unset "${CRED_VARS[@]}"
CRED_RE='(_API_KEY|_ADMIN_KEY|_AUTH_TOKEN|_OAUTH_TOKEN|_BEARER_TOKEN[A-Z_]*|^AWS_ACCESS_KEY_ID|^AWS_SECRET_ACCESS_KEY|^AWS_SESSION_TOKEN)$'
export PYTHON_DOTENV_DISABLED=1
echo "### date: $(date -Iseconds)"
echo "### cwd: $ROOT"
echo "### API 認証情報の unset 確認（値は出力しない）"
residual=()
for k in "${CRED_VARS[@]}"; do
  if [ -n "${!k+x}" ]; then echo "$k=<SET>"; residual+=("$k"); else echo "$k=<unset>"; fi
done
matched=$(env | cut -d= -f1 | grep -E "$CRED_RE"); grc=$?
echo "\$ env | cut -d= -f1 | grep -E '$CRED_RE'  -> grep EXIT=$grc (1 は該当なし) ${matched}"
if [ ${#residual[@]} -ne 0 ] || [ -n "$matched" ]; then
  echo "ABORT: API credentials still set"; echo "EXIT=96"; exit 96
fi
for f in shinka/.env .env; do
  if [ -e "$f" ]; then echo "ABORT: dotenv file exists: $f"; echo "EXIT=97"; exit 97; fi
done
echo "PYTHON_DOTENV_DISABLED=$PYTHON_DOTENV_DISABLED ; shinka/.env, ./.env: absent"
echo "### 埋め込みサーバ確認"
echo '$ curl -sS http://localhost:18080/health'
curl -sS -w "\nHTTP %{http_code}\n" http://localhost:18080/health || { echo "ABORT: embedding server down"; echo "EXIT=95"; exit 95; }
echo '$ /usr/lib/wsl/lib/nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv'
/usr/lib/wsl/lib/nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv; echo "EXIT=$?"
echo "### コマンド解決"
command -v claude; command -v npx
RESULTS="task/logs/embedding_shinka/sine/results"
rm -rf "$RESULTS"
CMD=(shinka/.venv/bin/shinka_run
  --task-dir shinka/examples/sine_approx_headless
  --results_dir "$RESULTS"
  --num_generations 2
  --config-fname "$ROOT/task/logs/embedding_shinka/sine/config.yaml"
  --max-evaluation-jobs 1 --max-proposal-jobs 1 --max-db-workers 1
  --set "evo.embedding_model=local/nomic-ai/CodeRankEmbed@http://localhost:18080/v1")
echo "### 実行コマンド（標準入力は < /dev/null で閉じる）"
echo "\$ PYTHON_DOTENV_DISABLED=1 ${CMD[*]} < /dev/null"
"${CMD[@]}" < /dev/null 2>&1
rc=$?
echo "EXIT=$rc"
echo '$ /usr/lib/wsl/lib/nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv'
/usr/lib/wsl/lib/nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv; echo "EXIT=$?"
exit $rc
