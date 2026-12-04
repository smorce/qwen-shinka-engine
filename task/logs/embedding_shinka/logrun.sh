#!/usr/bin/env bash
# 使い方: logrun.sh <logfile> <command...>  コマンド・生出力（stdout+stderr）・終了コードをそのまま追記する。
log="$1"; shift
{ printf '$ %s\n' "$*"; printf '# time: %s\n' "$(date -Is)"; } >> "$log"
bash -c "$*" >> "$log" 2>&1; rc=$?
printf 'EXIT=%s\n\n' "$rc" >> "$log"
exit 0
