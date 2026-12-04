import argparse
import base64
import json
import os
import sys

# PyTorch やモデルのコードを読み込む前に、GPU を不可視にする。
os.environ["CUDA_VISIBLE_DEVICES"] = ""
# Hugging Face Hub へ認証情報を送らない（環境変数のトークンも保存済みトークンも使わない）。
# huggingface_hub の import 前に設定する必要がある。
for _name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
    os.environ.pop(_name, None)
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

import threading
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from huggingface_hub.utils import build_hf_headers
from sentence_transformers import SentenceTransformer

NOMIC = "nomic-ai/CodeRankEmbed"
JINA = "jinaai/jina-code-embeddings-0.5b"
REVISIONS = {
    NOMIC: "3c4b60807d71f79b43f3c4363786d9493691f8b1",
    JINA: "4db235132dafbe56a8b9c5f59b59795ecf58a4a7",
}
PROMPTS = {
    NOMIC: {"document": None, "query": "query"},
    JINA: {"document": "code2code_document", "query": "code2code_query"},
}


class EmbeddingRequest(BaseModel):
    model: str
    input: str | list[str] = Field(description="One string or a non-empty list of strings")
    input_type: Literal["document", "query"] = "document"
    encoding_format: Literal["float", "base64"] = "float"


def create_app(model_id: str, threads: int, model_dir: Path | None) -> FastAPI:
    inference_lock = threading.Lock()
    # 提供元の Hub API で確認した作成日時をローカルファイルから読む。
    metadata_path = Path(__file__).with_name("model_metadata.json")
    created_at = json.loads(metadata_path.read_text(encoding="utf-8"))[model_id]["createdAt"]
    created = int(datetime.fromisoformat(created_at).timestamp())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        revision = REVISIONS[model_id]
        source = model_id
        snapshot_path = Path(model_id.split("/")[1]) / revision
        local_snapshot = Path(sys.prefix) / "model-snapshots" / snapshot_path
        if model_dir is not None:
            source = str((model_dir / snapshot_path).resolve())
            if not Path(source).is_dir():
                raise FileNotFoundError(f"Model snapshot directory does not exist: {source}")
        elif (local_snapshot / "model.safetensors").is_file():
            source = str(local_snapshot)
        local_only = source != model_id
        model_options = {"torch_dtype": torch.float32, "use_safetensors": True}
        if model_id == NOMIC:
            model_options["use_flash_attn"] = False
        else:
            model_options["attn_implementation"] = "sdpa"
        encoder = SentenceTransformer(
            source,
            device="cpu",
            revision=None if local_only else revision,
            local_files_only=local_only,
            trust_remote_code=model_id == NOMIC,
            model_kwargs=model_options,
        )
        encoder.max_seq_length = min(encoder.max_seq_length, 8192)
        encoder.eval()
        app.state.encoder = encoder
        app.state.metadata = {
            "status": "ok",
            "model": model_id,
            "revision": revision,
            "source": source,
            "device": str(encoder.device),
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "torch_version": str(torch.__version__),
            "torch_cuda_build": torch.version.cuda,
            "torch_cuda_initialized": torch.cuda.is_initialized(),
            "dtype": str(encoder.dtype),
            "threads": threads,
            "dimensions": encoder.get_sentence_embedding_dimension(),
            "max_seq_length": encoder.max_seq_length,
            "document_prefix": encoder.prompts.get(PROMPTS[model_id]["document"], ""),
            "pid": os.getpid(),
            "hf_home": os.environ.get("HF_HOME", ""),
            "hf_hub_disable_implicit_token": os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"],
            # 認証ヘッダが付かないこと（値は出さず有無のみ）。
            "hf_auth_header_sent": "authorization" in {k.lower() for k in build_hf_headers()},
        }
        yield

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    def health(request: Request):
        return request.app.state.metadata | {"torch_cuda_initialized": torch.cuda.is_initialized()}

    @app.get("/v1/models")
    def models():
        return {
            "object": "list",
            "data": [{"object": "model", "id": model_id, "created": created, "owned_by": model_id.split("/")[0]}],
        }

    @app.post("/v1/embeddings")
    def embeddings(payload: EmbeddingRequest, request: Request):
        if payload.model != model_id:
            raise HTTPException(status_code=404, detail=f"Model is not loaded: {payload.model}")
        inputs = [payload.input] if isinstance(payload.input, str) else payload.input
        if not inputs or any(not value.strip() for value in inputs):
            raise HTTPException(status_code=400, detail="Input strings must not be empty.")
        encoder = request.app.state.encoder
        prompt_name = PROMPTS[model_id][payload.input_type]
        prefix = encoder.prompts[prompt_name] if prompt_name else ""
        with inference_lock:
            vectors = encoder.encode(
                inputs, prompt=prefix, batch_size=8, normalize_embeddings=True, show_progress_bar=False
            )
            # 実際に推論へ渡す接頭辞と打ち切り長でトークンを数える。
            tokens = 0
            for start in range(0, len(inputs), 8):
                batch = [prefix + value for value in inputs[start : start + 8]]
                tokens += int(encoder.tokenize(batch)["attention_mask"].sum())
        return {
            "object": "list",
            "model": model_id,
            "data": [
                {
                    "object": "embedding",
                    "index": index,
                    "embedding": (
                        base64.b64encode(vector.astype("<f4", copy=False).tobytes()).decode("ascii")
                        if payload.encoding_format == "base64"
                        else vector.tolist()
                    ),
                }
                for index, vector in enumerate(vectors)
            ],
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
        }

    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.getenv("EMBEDDING_MODEL", NOMIC), choices=REVISIONS)
    parser.add_argument("--port", type=int, default=os.getenv("EMBEDDING_PORT", "18080"))
    parser.add_argument("--threads", type=int, default=os.getenv("EMBEDDING_THREADS", "4"))
    parser.add_argument("--model-dir", type=Path, default=os.getenv("EMBEDDING_MODEL_DIR"))
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.threads < 1:
        parser.error("Port must be between 1 and 65535 and threads must be positive.")
    uvicorn.run(create_app(args.model, args.threads, args.model_dir), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
