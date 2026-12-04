"""Shinka の埋め込みクライアント経由で task/embedding サーバへの接続を検証する。

shinka/.venv の Python で実行する（shinka パッケージを import するため）。shinka/ 配下は変更しない。

    shinka/.venv/bin/python task/embedding/shinka_check.py --out <新しい出力先>/shinka_check.json  # 提出済みログを上書きしないこと

確認内容:
  1. ``local/<model>@http://localhost:<port>/v1`` の解決結果（provider / api_model_name / base_url）
  2. 実際に HTTP で送信された JSON の ``model`` 値と、サーバ ``GET /v1/models`` の id（= server.py の model_id）の一致
  3. 別名を送ると server.py の ``payload.model != model_id`` 判定で 404 になること
  4. ``EmbeddingClient`` / ``AsyncEmbeddingClient`` で 768 次元ベクトルを取得できること
  5. 固定20組のコサイン類似度（Shinka の get_closest_k_neighbors と同じ式）と BENCHMARK の値との差
  6. 二段階判定（構文木比較＋コサイン下側閾値 0.7880）と Shinka 既定 ``> 0.99`` 判定の検出数
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
from pathlib import Path

import httpx
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dedup  # noqa: E402

from shinka.embed import AsyncEmbeddingClient, EmbeddingClient  # noqa: E402
from shinka.embed.client import resolve_embedding_backend  # noqa: E402
from shinka.edit.async_apply import get_code_embedding_async  # noqa: E402

SENT: list[dict] = []
# openai SDK が実際に使う HTTP クライアント（版により httpx の派生実装）の send をラップし、送信 JSON を記録する。
from openai._base_client import AsyncHttpxClientWrapper, SyncHttpxClientWrapper  # noqa: E402

_orig_send = SyncHttpxClientWrapper.send
_orig_async_send = AsyncHttpxClientWrapper.send


def _record(request) -> None:
    if request.url.path.endswith("/embeddings"):
        body = json.loads(request.content or b"{}")
        SENT.append({"url": str(request.url), "model": body.get("model"),
                     "n_inputs": len(body["input"]) if isinstance(body.get("input"), list) else 1,
                     "encoding_format": body.get("encoding_format"),
                     "authorization_scheme": request.headers.get("authorization", "").split(" ")[0]})


def _send(self, request, *args, **kwargs):
    _record(request)
    return _orig_send(self, request, *args, **kwargs)


async def _async_send(self, request, *args, **kwargs):
    _record(request)
    return await _orig_async_send(self, request, *args, **kwargs)


SyncHttpxClientWrapper.send = _send
AsyncHttpxClientWrapper.send = _async_send
out_http_client = f"{SyncHttpxClientWrapper.__module__}.{SyncHttpxClientWrapper.__name__} -> {SyncHttpxClientWrapper.__mro__[2].__module__}"


def shinka_cosine(a, b) -> float:
    # shinka/shinka/embed/embedding.py EmbeddingClient.get_closest_k_neighbors と同じ式
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=dedup.SHINKA_EMBEDDING_MODEL)
    ap.add_argument("--pairs", default=str(HERE / "pairs" / "code_pairs.json"))
    ap.add_argument("--benchmark-summary",
                    default=str(HERE.parent / "logs" / "embedding" / "benchmark-CodeRankEmbed-v7ydka38" / "summary.json"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out: dict = {"shinka_model_string": args.model, "http_client": out_http_client}
    failures: list[str] = []

    # 1. 解決
    resolved = resolve_embedding_backend(args.model)
    out["resolved"] = {"provider": resolved.provider, "api_model_name": resolved.api_model_name,
                       "base_url": resolved.base_url, "api_key_env_name": resolved.api_key_env_name}
    print("[1] resolved:", json.dumps(out["resolved"], ensure_ascii=False))
    if resolved.provider != "local_openai":
        failures.append("provider is not local_openai")

    base = resolved.base_url.rstrip("/")
    health = httpx.get(base.rsplit("/v1", 1)[0] + "/health", timeout=30)
    models = httpx.get(base + "/models", timeout=30)
    out["health"] = {"status": health.status_code, "body": health.json()}
    out["models"] = {"status": models.status_code, "body": models.json()}
    server_model_id = models.json()["data"][0]["id"]
    print("[1] /health:", health.status_code, json.dumps(health.json(), ensure_ascii=False))
    print("[1] /v1/models:", models.status_code, json.dumps(models.json(), ensure_ascii=False))

    # 4. 同期クライアントで 1 件
    client = EmbeddingClient(model_name=args.model)
    t0 = time.perf_counter()
    vec, cost = client.get_embedding("def decode(token): return token")
    dt = (time.perf_counter() - t0) * 1000
    norm = math.sqrt(sum(x * x for x in vec)) if vec else 0.0
    out["single_embedding"] = {"dim": len(vec), "l2_norm": norm, "cost_usd": cost, "ms": dt, "head": vec[:5]}
    print(f"[4] EmbeddingClient.get_embedding: dim={len(vec)} l2_norm={norm:.6f} cost={cost} ms={dt:.1f} head={vec[:5]}")
    if len(vec) != dedup.EMBEDDING_DIM:
        failures.append(f"dim {len(vec)} != {dedup.EMBEDDING_DIM}")

    # 2. 送信 model 値の一致
    sent_model = SENT[-1]["model"]
    out["sent_request"] = SENT[-1]
    match = sent_model == server_model_id == dedup.MODEL_ID
    out["model_param_match"] = {"sent": sent_model, "server_model_id": server_model_id, "match": match}
    print(f"[2] sent model={sent_model!r} server model_id={server_model_id!r} match={match} "
          f"(server.py: payload.model != model_id -> 404)")
    if not match:
        failures.append("model param mismatch")

    # 3. 不一致時は 404
    wrong = httpx.post(base + "/embeddings", json={"model": "CodeRankEmbed", "input": "x"}, timeout=30)
    out["mismatch_probe"] = {"sent_model": "CodeRankEmbed", "status": wrong.status_code, "body": wrong.json()}
    print(f"[3] mismatch probe model='CodeRankEmbed' -> HTTP {wrong.status_code} {wrong.text}")
    if wrong.status_code != 404:
        failures.append("mismatch probe was not 404")

    # 4b. 非同期クライアント（ShinkaEvolveRunner が使う経路）
    async def async_probe():
        aclient = AsyncEmbeddingClient(model_name=args.model)
        tmp = Path(args.out).with_suffix(".probe_program.py")
        tmp.write_text("def f(x):\n    return x * 2\n", encoding="utf-8")
        try:
            return await get_code_embedding_async(str(tmp), aclient)
        finally:
            tmp.unlink()

    avec, acost = asyncio.run(async_probe())
    out["async_embedding"] = {"dim": len(avec), "cost_usd": acost, "sent_model": SENT[-1]["model"]}
    print(f"[4] AsyncEmbeddingClient via get_code_embedding_async: dim={len(avec)} cost={acost} sent_model={SENT[-1]['model']!r}")
    if len(avec) != dedup.EMBEDDING_DIM:
        failures.append("async dim mismatch")

    # 5/6. 固定ペア
    pairs = json.loads(Path(args.pairs).read_text(encoding="utf-8"))
    bench = {p["id"]: p["cosine"] for p in json.loads(Path(args.benchmark_summary).read_text(encoding="utf-8"))["pairs"]}
    positive = {"rename_only", "comment_only"}
    rows = []
    for p in pairs:
        (l, r), _ = client.get_embedding([p["left"], p["right"]])
        c = shinka_cosine(l, r)
        reason = dedup.judge(p["left"], p["right"], c)
        rows.append({"id": p["id"], "category": p["category"], "positive": p["category"] in positive,
                     "cosine_shinka": round(c, 5), "cosine_benchmark": round(bench[p["id"]], 5),
                     "abs_diff": abs(c - bench[p["id"]]), "shinka_default_gt_0_99": c > 0.99,
                     "two_stage_reason": reason, "two_stage_candidate": dedup.is_candidate(reason)})
    print("[5] id | category | cosine(shinka) | cosine(benchmark) | >0.99 | two-stage")
    for r in rows:
        print(f"    {r['id']:<28} {r['category']:<20} {r['cosine_shinka']:.5f} {r['cosine_benchmark']:.5f} "
              f"{str(r['shinka_default_gt_0_99']):<5} {r['two_stage_reason']}")

    def confusion(key):
        tp = sum(r[key] and r["positive"] for r in rows)
        fp = sum(r[key] and not r["positive"] for r in rows)
        return {"tp": tp, "fn": sum(r["positive"] for r in rows) - tp, "fp": fp,
                "tn": sum(not r["positive"] for r in rows) - fp}

    pos = [r["cosine_shinka"] for r in rows if r["positive"]]
    neg = [r["cosine_shinka"] for r in rows if not r["positive"]]
    out["pairs"] = rows
    out["summary"] = {
        "n_pairs": len(rows),
        "max_abs_diff_vs_benchmark": max(r["abs_diff"] for r in rows),
        "positive_range": [min(pos), max(pos)], "negative_range": [min(neg), max(neg)],
        "shinka_default_0_99": confusion("shinka_default_gt_0_99"),
        "two_stage_0_7880": confusion("two_stage_candidate"),
        "embedding_requests_sent": len(SENT),
        "distinct_sent_models": sorted({s["model"] for s in SENT}),
    }
    print("[6] summary:", json.dumps(out["summary"], ensure_ascii=False))
    if out["summary"]["max_abs_diff_vs_benchmark"] > 1e-3:
        failures.append("cosine deviates from benchmark by >1e-3")
    if out["summary"]["two_stage_0_7880"] != {"tp": 8, "fn": 0, "fp": 0, "tn": 12}:
        failures.append("two-stage result differs from 8/8, fp 0")

    out["failures"] = failures
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("RESULT:", "OK" if not failures else f"FAILED {failures}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
