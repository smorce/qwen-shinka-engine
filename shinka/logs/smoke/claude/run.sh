#!/usr/bin/env bash
# headless 煙試験の実行スクリプト。使い方: bash logs/smoke/claude/run.sh（作業ディレクトリ: shinka/）
# 最小構成: gen_0（初期個体）+ gen_1（変異 1 件）= --num_generations 2、並列数はすべて 1。
set -u
AGENT="claude"
cd "$(dirname "$0")/../../.."   # shinka/ へ移動
# 非対話シェルでは ~/.local/bin と ~/.npm-global/bin が PATH に入らないため明示する
export PATH="/home/smorce/.npm-global/bin:/home/smorce/.local/bin:$PATH"
# 従量課金ゼロ: API 認証情報をすべて unset する。
# Shinka が認識する変数（shinka/shinka/model_availability.py の PROVIDER_ENV_ALTERNATIVES、
# shinka/shinka/llm/client.py、shinka/shinka/embed/client.py、local_openai_config.py）に加え、
# CLI 系の OAuth トークン変数・その他の API キーも対象にする。
CRED_VARS=(OPENAI_API_KEY OPENAI_ADMIN_KEY ANTHROPIC_API_KEY ANTHROPIC_AUTH_TOKEN
  GEMINI_API_KEY GOOGLE_API_KEY GOOGLE_GENAI_USE_VERTEXAI GOOGLE_APPLICATION_CREDENTIALS
  OPENROUTER_API_KEY DEEPSEEK_API_KEY AZURE_OPENAI_API_KEY LOCAL_OPENAI_API_KEY
  AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN AWS_BEARER_TOKEN_BEDROCK
  CLAUDE_CODE_OAUTH_TOKEN XAI_API_KEY HF_TOKEN)
unset "${CRED_VARS[@]}"
# 残存検出用の名前パターン（明示リストに無い認証情報も検出する）
CRED_RE='(_API_KEY|_ADMIN_KEY|_AUTH_TOKEN|_OAUTH_TOKEN|_BEARER_TOKEN[A-Z_]*|^AWS_ACCESS_KEY_ID|^AWS_SECRET_ACCESS_KEY|^AWS_SESSION_TOKEN)$'
# Shinka は import 時に shinka/shinka/env.py の load_shinka_dotenv() で
# <パッケージルート>/.env と <起動ディレクトリ>/.env を override=True で読み込む。
# python-dotenv 1.2.x は PYTHON_DOTENV_DISABLED が真値なら load_dotenv() を何もせず返すため、
# これを設定して .env からの API キー再読込を無効化する（コアファイルは変更しない）。
export PYTHON_DOTENV_DISABLED=1
echo "### date: $(date -Iseconds)"
echo "### cwd: $(pwd)"
echo "### API 認証情報の unset 確認（値は出力しない。すべて <unset> と表示されること）"
residual=()
for k in "${CRED_VARS[@]}"; do
  if [ -n "${!k+x}" ]; then echo "$k=<SET>"; residual+=("$k"); else echo "$k=<unset>"; fi
done
echo "\$ env | cut -d= -f1 | grep -E '$CRED_RE'"
matched=$(env | cut -d= -f1 | grep -E "$CRED_RE"); grc=$?
[ -n "$matched" ] && echo "$matched"
echo "(grep EXIT=$grc ; 1 は該当変数なし)"
if [ ${#residual[@]} -ne 0 ] || [ -n "$matched" ]; then
  echo "ABORT: API credentials still set:" ${residual[@]+"${residual[@]}"} $matched; echo "EXIT=96"; exit 96
fi
echo "### .env 再読込の防止確認"
echo "PYTHON_DOTENV_DISABLED=$PYTHON_DOTENV_DISABLED"
# 念のため .env（パッケージルート = 起動ディレクトリ = shinka/）と ../.env（リポジトリルート）の
# どちらかが存在する場合は実行を中止する
echo '$ ls -la .env ../.env'
ls -la .env ../.env 2>&1
for f in .env ../.env; do
  if [ -e "$f" ]; then echo "ABORT: dotenv file exists: $f"; echo "EXIT=97"; exit 97; fi
done
# 実行と同じ venv・環境で shinka を import し、load_shinka_dotenv() 後も認証情報が未設定であることを確認する
echo '$ .venv/bin/python - (shinka import 後の dotenv/認証情報確認)'
CRED_VARS_STR="${CRED_VARS[*]}" CRED_RE="$CRED_RE" .venv/bin/python - <<'PY' 2>&1
import os, re, sys
sys.path.insert(0, os.getcwd())
import dotenv.main as dm
import shinka
from shinka.env import load_shinka_dotenv
keys = os.environ.pop("CRED_VARS_STR").split()
pat = re.compile(os.environ.pop("CRED_RE"))
print("shinka:", shinka.__file__)
print("dotenv _load_dotenv_disabled():", dm._load_dotenv_disabled())
print("load_shinka_dotenv() candidate paths:", load_shinka_dotenv())
for k in keys:
    print(f"after import+load_shinka_dotenv {k}=", "<SET>" if k in os.environ else "<unset>")
bad = sorted({k for k in keys if k in os.environ} | {k for k in os.environ if pat.search(k)})
print("residual credential names:", bad)
sys.exit(1 if bad or not dm._load_dotenv_disabled() else 0)
PY
probe=$?
echo "dotenv probe EXIT=$probe"
if [ $probe -ne 0 ]; then echo "ABORT: dotenv/credential probe failed"; echo "EXIT=98"; exit 98; fi
echo "### コマンド解決"
echo "\$ command -v codex"; command -v codex
echo "\$ command -v claude"; command -v claude
echo "\$ command -v npx"; command -v npx
RESULTS="logs/smoke/$AGENT/results"
rm -rf "$RESULTS"
CMD=(.venv/bin/shinka_run
  --task-dir examples/sine_approx_headless
  --results_dir "$RESULTS"
  --num_generations 2
  --config-fname "$(pwd)/logs/smoke/$AGENT/config.yaml"
  --max-evaluation-jobs 1 --max-proposal-jobs 1 --max-db-workers 1
  --set evo.embedding_model=null)
echo "### 実行コマンド（標準入力は < /dev/null で閉じる）"
echo "\$ PYTHON_DOTENV_DISABLED=1 ${CMD[*]} < /dev/null"
"${CMD[@]}" < /dev/null 2>&1
rc=$?
echo "EXIT=$rc"
exit $rc
