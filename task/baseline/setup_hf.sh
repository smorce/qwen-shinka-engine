#!/usr/bin/env bash
# HF Transformers ベースライン用 venv（task/baseline/.venv-hf）の再現手順。
# GPU ドライバ 528.24 / CUDA 12.0 に合わせ PyTorch は cu118 ビルドに固定する（ドライバは更新しない）。
set -euo pipefail
app_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
uv=/home/smorce/.local/bin/uv
venv="$app_dir/.venv-hf"

# HF Hub へ認証情報を送らない: トークン環境変数を外し、暗黙送信を無効化し、トークン無しの専用 HF_HOME を使う。
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HF_TOKEN_PATH HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE HF_MODULES_CACHE
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HOME="$venv/hf-home"

[[ -x "$venv/bin/python" ]] || "$uv" venv --python 3.12 "$venv"
"$uv" pip install --python "$venv/bin/python" \
    --index-url https://pypi.org/simple \
    --extra-index-url https://download.pytorch.org/whl/cu118 \
    --index-strategy unsafe-best-match \
    -r "$app_dir/requirements-hf.txt"

mkdir -p "$HF_HOME"
# 計測で使う Hub リビジョンは common.MODEL_REVISION に固定（bench_hf.py と同じ値）。
APP_DIR="$app_dir" "$venv/bin/python" - <<'PY'
import os, sys, torch, transformers
sys.path.insert(0, os.environ["APP_DIR"])
import common as C
from huggingface_hub import snapshot_download
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("transformers", transformers.__version__)
print("HF_HOME", os.environ["HF_HOME"], "token file:", os.path.exists(os.path.join(os.environ["HF_HOME"], "token")))
path = snapshot_download(C.MODEL_ID, revision=C.MODEL_REVISION, token=False)
print("snapshot", path, "revision", C.MODEL_REVISION)
assert os.path.basename(path) == C.MODEL_REVISION, (path, C.MODEL_REVISION)
PY
