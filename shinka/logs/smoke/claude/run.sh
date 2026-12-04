#!/usr/bin/env bash
# headless 煙試験の実行スクリプト。使い方: bash logs/smoke/claude/run.sh（作業ディレクトリ: shinka/）
# 最小構成: gen_0（初期個体）+ gen_1（変異 1 件）= --num_generations 2、並列数はすべて 1。
set -u
AGENT="claude"
cd "$(dirname "$0")/../../.."   # shinka/ へ移動
# 非対話シェルでは ~/.local/bin と ~/.npm-global/bin が PATH に入らないため明示する
export PATH="/home/smorce/.npm-global/bin:/home/smorce/.local/bin:$PATH"
# 従量課金ゼロ: API キー類をすべて unset する
unset OPENAI_API_KEY ANTHROPIC_API_KEY GEMINI_API_KEY GOOGLE_API_KEY OPENROUTER_API_KEY DEEPSEEK_API_KEY \
      CLAUDE_CODE_OAUTH_TOKEN AZURE_OPENAI_API_KEY XAI_API_KEY HF_TOKEN
# Shinka は import 時に shinka/shinka/env.py の load_shinka_dotenv() で
# <パッケージルート>/.env と <起動ディレクトリ>/.env を override=True で読み込む。
# python-dotenv 1.2.x は PYTHON_DOTENV_DISABLED が真値なら load_dotenv() を何もせず返すため、
# これを設定して .env からの API キー再読込を無効化する（コアファイルは変更しない）。
export PYTHON_DOTENV_DISABLED=1
echo "### date: $(date -Iseconds)"
echo "### cwd: $(pwd)"
echo "### API キー unset 確認（すべて <unset> と表示されること）"
for k in OPENAI_API_KEY ANTHROPIC_API_KEY GEMINI_API_KEY GOOGLE_API_KEY OPENROUTER_API_KEY DEEPSEEK_API_KEY CLAUDE_CODE_OAUTH_TOKEN; do
  echo "$k=${!k-<unset>}"
done
echo '$ env | grep -E "API_KEY|OAUTH_TOKEN" | cut -d= -f1'
env | grep -E "API_KEY|OAUTH_TOKEN" | cut -d= -f1; echo "(grep EXIT=${PIPESTATUS[1]} ; 1 は該当変数なし)"
echo "### .env 再読込の防止確認"
echo "PYTHON_DOTENV_DISABLED=$PYTHON_DOTENV_DISABLED"
# 念のため .env が存在する場合は実行を中止する（パッケージルート = 起動ディレクトリ = shinka/）
echo '$ ls -la .env ../.env'
ls -la .env ../.env 2>&1
if [ -e .env ]; then echo "ABORT: shinka/.env が存在する"; echo "EXIT=97"; exit 97; fi
# 実行と同じ venv・環境で shinka を import し、load_shinka_dotenv() 後もキーが未設定であることを確認する
echo '$ .venv/bin/python - (shinka import 後の dotenv/キー確認)'
.venv/bin/python - <<'PY' 2>&1
import os, sys
sys.path.insert(0, os.getcwd())
import dotenv.main as dm
import shinka
from shinka.env import load_shinka_dotenv
keys = ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY",
        "OPENROUTER_API_KEY", "DEEPSEEK_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN"]
print("shinka:", shinka.__file__)
print("dotenv _load_dotenv_disabled():", dm._load_dotenv_disabled())
print("load_shinka_dotenv() candidate paths:", load_shinka_dotenv())
for k in keys:
    print(f"after import+load_shinka_dotenv {k}=", os.environ.get(k, "<unset>"))
bad = [k for k in keys if k in os.environ]
sys.exit(1 if bad or not dm._load_dotenv_disabled() else 0)
PY
probe=$?
echo "dotenv probe EXIT=$probe"
if [ $probe -ne 0 ]; then echo "ABORT: dotenv/キー確認に失敗"; echo "EXIT=98"; exit 98; fi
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
