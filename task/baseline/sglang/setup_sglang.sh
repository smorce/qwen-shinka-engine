#!/usr/bin/env bash
# SGLang ベースライン用 venv（task/baseline/sglang/.venv-sglang）の再現手順。uv venv のみ使用。
# GPU ドライバ 528.24（CUDA 12.0）は更新しない。SGLang 既定（CUDA 13）ではなく、sgl-project/whl の cu129 ビルドと
# torch 2.13.0+cu129 を使い、CUDA マイナー互換で動かす。依存は requirements-sglang.txt（uv pip compile 済み）で固定。
set -euo pipefail
app_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
uv=/home/smorce/.local/bin/uv
venv="$app_dir/.venv-sglang"
whl=https://raw.githubusercontent.com/sgl-project/whl/gh-pages/cu129

unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_TOKEN_PATH HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE HF_MODULES_CACHE
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HOME="$venv/hf-home"
export HF_HUB_DOWNLOAD_TIMEOUT=60
export UV_HTTP_TIMEOUT=300  # 大きなホイールの取得で既定 30s がタイムアウトしうるため（vllm/attempts/ 参照）

[[ -x "$venv/bin/python" ]] || "$uv" venv --python 3.12 "$venv"
"$uv" pip install --python "$venv/bin/python" \
    --index-url https://pypi.org/simple \
    --extra-index-url https://download.pytorch.org/whl/cu129 \
    --find-links "$whl/sglang-kernel/index.html" \
    --find-links "$whl/sgl-deep-gemm/index.html" \
    --find-links "$whl/sgl-deep-ep/index.html" \
    --index-strategy unsafe-best-match --prerelease=allow \
    --override "$app_dir/overrides-sglang.txt" \
    -r "$app_dir/requirements-sglang.txt"

mkdir -p "$HF_HOME"
APP_DIR="$app_dir" "$venv/bin/python" - <<'PY'
import os, sys, torch, transformers, sglang
sys.path.insert(0, os.path.dirname(os.environ["APP_DIR"]))
import common as C
from huggingface_hub import snapshot_download
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("sglang", sglang.__version__, "transformers", transformers.__version__)
print("HF_HOME", os.environ["HF_HOME"], "token file:", os.path.exists(os.path.join(os.environ["HF_HOME"], "token")))
path = snapshot_download(C.MODEL_ID, revision=C.MODEL_REVISION, token=False)
print("snapshot", path, "revision", C.MODEL_REVISION)
assert os.path.basename(path) == C.MODEL_REVISION, (path, C.MODEL_REVISION)
PY
