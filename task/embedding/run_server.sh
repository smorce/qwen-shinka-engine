#!/usr/bin/env bash
set -euo pipefail

app_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
log_dir="${EMBEDDING_LOG_DIR:-$app_dir/../logs/embedding}"
port="${EMBEDDING_PORT:-18080}"
model="${EMBEDDING_MODEL:-nomic-ai/CodeRankEmbed}"
threads="${EMBEDDING_THREADS:-4}"
python="$app_dir/.venv/bin/python"
server="$app_dir/server.py"
command="${1:-}"
if [[ ! "$port" =~ ^[1-9][0-9]{0,4}$ ]] || (( port > 65535 )); then
    echo "Invalid EMBEDDING_PORT: $port" >&2
    exit 2
fi
# ポートごとのロックで起動・停止の競合を防ぐ。
exec 9>"$app_dir/.venv/server-$port.lock"
flock -x 9
pid_file="$app_dir/.venv/server-$port.pid"
is_running() {
    [[ -f "$pid_file" ]] || return 1
    read -r pid start_time < "$pid_file"
    [[ "$pid" =~ ^[1-9][0-9]*$ && -r "/proc/$pid/stat" ]] || return 1
    [[ "$(awk '{print $22}' "/proc/$pid/stat")" == "$start_time" ]] || return 1
    [[ "$(awk '{print $3}' "/proc/$pid/stat")" != Z ]] || return 1
}

case "$command" in
    start)
        if is_running; then
            echo "Server already running: PID $pid, port $port" >&2
            exit 1
        fi
        mkdir -p -- "$log_dir"
        # Hugging Face Hub へ認証情報を送らない: トークン環境変数を外し、暗黙送信を無効化し、
        # 保存済みトークン（~/.cache/huggingface/token 等）を参照しない専用 HF_HOME を使う。
        unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_TOKEN_PATH HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE HF_MODULES_CACHE
        export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
        export HF_HOME="${EMBEDDING_HF_HOME:-$app_dir/.venv/hf-home}"
        log_file="$(mktemp "$log_dir/server-$port-${model##*/}-XXXXXXXX.log")"
        printf 'model=%s\nport=%s\nthreads=%s\nCUDA_VISIBLE_DEVICES=""\nmodel_dir=%s\nHF_HOME=%s\nHF_HUB_DISABLE_IMPLICIT_TOKEN=%s\nHF_TOKEN=%s\nHF_TOKEN_PATH=%s\nHF_HOME/token=%s\n' \
            "$model" "$port" "$threads" "${EMBEDDING_MODEL_DIR:-auto (venv snapshot or Hugging Face Hub)}" \
            "$HF_HOME" "$HF_HUB_DISABLE_IMPLICIT_TOKEN" "${HF_TOKEN-<unset>}" "${HF_TOKEN_PATH-<unset>}" \
            "$([[ -e "$HF_HOME/token" ]] && echo present || echo absent)" > "$log_file"
        CUDA_VISIBLE_DEVICES="" nohup "$python" -u "$server" \
            --model "$model" --port "$port" --threads "$threads" >> "$log_file" 2>&1 < /dev/null 9>&- &
        pid=$!
        start_time="$(awk '{print $22}' "/proc/$pid/stat")"
        printf '%s %s\n' "$pid" "$start_time" > "$pid_file"
        echo "Started PID $pid on port $port. Log: $log_file"
        ;;
    stop)
        if is_running; then
            kill -TERM "$pid"
            for (( attempt=0; attempt<100; attempt++ )); do
                if ! is_running; then
                    break
                fi
                sleep 0.1
            done
            if is_running; then
                echo "Server did not stop: PID $pid" >&2
                exit 1
            fi
        fi
        rm -f -- "$pid_file"
        echo "Server stopped on port $port."
        ;;
    status)
        if is_running; then
            echo "Server running: PID $pid, port $port"
        else
            echo "No server running on port $port."
            exit 1
        fi
        ;;
    *)
        echo "Usage: $0 {start|stop|status}" >&2
        exit 2
        ;;
esac
