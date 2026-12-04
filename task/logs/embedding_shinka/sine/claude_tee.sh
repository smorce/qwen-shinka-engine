#!/usr/bin/env bash
# headless（@roberttlange/headless）が CLAUDE_BIN 経由で呼ぶ Claude CLI のラッパー。
# 実際の claude をそのまま実行し、stream-json の標準出力を $CLAUDE_STREAM_LOG にも追記する
# （init イベントの apiKeySource と result イベントを記録するため）。引数・標準入力・終了コードは素通し。
set -o pipefail
real="${CLAUDE_REAL_BIN:?CLAUDE_REAL_BIN is required}"
log="${CLAUDE_STREAM_LOG:?CLAUDE_STREAM_LOG is required}"
printf '{"_wrapper":"claude_tee.sh","time":"%s","argv":%s}\n' "$(date -Is)" \
  "$(python3 -I -c 'import json,sys; print(json.dumps(sys.argv[1:]))' "$real" "$@")" >> "$log"
"$real" "$@" | tee -a "$log"
exit "${PIPESTATUS[0]}"
