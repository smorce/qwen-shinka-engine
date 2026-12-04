#!/usr/bin/env bash
# Headless smoke run. Usage: bash logs/smoke/AGENT/run.sh  (cwd: shinka/)
set -u
AGENT="claude"
cd "$(dirname "$0")/../../.."   # -> shinka/
export PATH="/home/smorce/.npm-global/bin:/home/smorce/.local/bin:$PATH"
unset OPENAI_API_KEY ANTHROPIC_API_KEY GEMINI_API_KEY GOOGLE_API_KEY OPENROUTER_API_KEY DEEPSEEK_API_KEY \
      CLAUDE_CODE_OAUTH_TOKEN AZURE_OPENAI_API_KEY XAI_API_KEY HF_TOKEN
echo "### date: $(date -Iseconds)"
echo "### cwd: $(pwd)"
echo "### API key unset check (each must print <unset>)"
for k in OPENAI_API_KEY ANTHROPIC_API_KEY GEMINI_API_KEY GOOGLE_API_KEY OPENROUTER_API_KEY DEEPSEEK_API_KEY CLAUDE_CODE_OAUTH_TOKEN; do
  echo "$k=${!k-<unset>}"
done
echo '$ env | grep -E "API_KEY|OAUTH_TOKEN" | cut -d= -f1'
env | grep -E "API_KEY|OAUTH_TOKEN" | cut -d= -f1; echo "(grep EXIT=${PIPESTATUS[1]} ; 1 means no matching variables)"
echo "### command resolution"
echo "\$ command -v codex"; command -v codex
echo "\$ command -v claude"; command -v claude
echo "\$ command -v npx"; command -v npx
RESULTS="logs/smoke/$AGENT/results"
rm -rf "$RESULTS"
CMD=(.venv/bin/shinka_run
  --task-dir examples/sine_approx_headless
  --results_dir "$RESULTS"
  --num_generations 3
  --config-fname "$(pwd)/logs/smoke/$AGENT/config.yaml"
  --max-evaluation-jobs 1 --max-proposal-jobs 1 --max-db-workers 1
  --set evo.embedding_model=null)
echo "### run command (stdin closed with < /dev/null)"
echo "\$ ${CMD[*]} < /dev/null"
"${CMD[@]}" < /dev/null 2>&1
rc=$?
echo "EXIT=$rc"
exit $rc
