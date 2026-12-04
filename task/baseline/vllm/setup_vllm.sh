#!/usr/bin/env bash
# vLLM ベースライン用 venv（task/baseline/vllm/.venv-vllm）の再現手順。uv venv のみ使用。
# GPU ドライバ 528.24（CUDA 12.0）は更新しない。vLLM 既定ホイール（CUDA 13）ではなく
# GitHub リリースの CUDA 12.9 ビルド（vllm-0.32.0+cu129）と torch 2.13.0+cu129 を使い、CUDA マイナー互換で動かす。
set -euo pipefail
app_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
uv=/home/smorce/.local/bin/uv
venv="$app_dir/.venv-vllm"

# HF Hub へ認証情報を送らない: トークン環境変数を外し、暗黙送信を無効化し、トークン無しの専用 HF_HOME を使う。
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_TOKEN_PATH HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE HF_MODULES_CACHE
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HOME="$venv/hf-home"
export HF_HUB_DOWNLOAD_TIMEOUT=60
export UV_HTTP_TIMEOUT=300  # 大きなホイールの取得で既定 30s がタイムアウトしたため（attempts/ 参照）

[[ -x "$venv/bin/python" ]] || "$uv" venv --python 3.12 "$venv"
"$uv" pip install --python "$venv/bin/python" \
    --index-url https://pypi.org/simple \
    --extra-index-url https://download.pytorch.org/whl/cu129 \
    --index-strategy unsafe-best-match \
    -r "$app_dir/requirements-vllm.txt"

mkdir -p "$HF_HOME"
APP_DIR="$app_dir" "$venv/bin/python" - <<'PY'
import os, sys, torch, transformers, vllm
sys.path.insert(0, os.path.dirname(os.environ["APP_DIR"]))
import common as C
from huggingface_hub import snapshot_download
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("vllm", vllm.__version__, "transformers", transformers.__version__)
print("HF_HOME", os.environ["HF_HOME"], "token file:", os.path.exists(os.path.join(os.environ["HF_HOME"], "token")))
path = snapshot_download(C.MODEL_ID, revision=C.MODEL_REVISION, token=False)
print("snapshot", path, "revision", C.MODEL_REVISION)
assert os.path.basename(path) == C.MODEL_REVISION, (path, C.MODEL_REVISION)
PY
