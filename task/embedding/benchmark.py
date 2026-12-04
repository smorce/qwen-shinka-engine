import argparse
import gzip
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np

TASK_DIR = Path(__file__).resolve().parent.parent
CATEGORIES = (
    "rename_only", "comment_only", "same_algo_diff_impl", "optimized_version", "different_algo"
)
GPU_COMMAND = "/usr/lib/wsl/lib/nvidia-smi"


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def stats(values):
    return {"min": min(values), "mean": statistics.mean(values), "max": max(values)}


def threshold_results(pairs):
    positives = [row["cosine"] for row in pairs if row["category"] in CATEGORIES[:2]]
    negatives = [row["cosine"] for row in pairs if row["category"] in CATEGORIES[2:]]

    def evaluate(threshold):
        tp = sum(score >= threshold for score in positives)
        fp = sum(score >= threshold for score in negatives)
        return {
            "threshold": threshold,
            "tp": tp,
            "fp": fp,
            "tn": len(negatives) - fp,
            "fn": len(positives) - tp,
            "balanced_accuracy": (tp / len(positives) + (len(negatives) - fp) / len(negatives)) / 2,
        }

    scores = sorted(set(positives + negatives))
    thresholds = [scores[0], *[statistics.mean(interval) for interval in zip(scores, scores[1:])]]
    thresholds.append(math.nextafter(scores[-1], math.inf))
    candidates = [evaluate(threshold) for threshold in thresholds]
    return {
        "rule": "predict rename/comment when cosine >= threshold",
        "equivalent": stats(positives),
        "meaningful_change": stats(negatives),
        "baseline_0_99": evaluate(0.99),
        "best_balanced_accuracy": max(
            candidates, key=lambda row: (row["balanced_accuracy"], -row["fp"], row["threshold"])
        ),
        "first_without_false_positives": next(row for row in candidates if not row["fp"]),
        "sweep": candidates,
    }


def gpu_snapshot(stream, stage, pid):
    stream.write(f"[{datetime.now(timezone.utc).isoformat()}] {stage}, server PID {pid}\n")
    probes = [
        [GPU_COMMAND],
        [GPU_COMMAND, "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv"],
    ]
    for command in probes:
        stream.write(f"$ {' '.join(command)}\n")
        stream.flush()
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=10, check=False)
            stream.write(result.stdout + result.stderr)
            stream.write(f"exit={result.returncode}\n")
        except (OSError, subprocess.TimeoutExpired) as error:
            stream.write(f"{error!r}\n")
    devices = []
    try:
        for fd in Path(f"/proc/{pid}/fd").iterdir():
            try:
                target = os.readlink(fd)
            except FileNotFoundError:
                continue
            if target.startswith(("/dev/dxg", "/dev/nvidia")):
                devices.append(target)
        stream.write(f"Server GPU device handles: {devices}\n\n")
    except OSError as error:
        stream.write(f"Server GPU device handles unavailable: {error!r}\n\n")
    stream.flush()


def request(client, raw, model, payload, phase, pair_id=None, repeat=None):
    started = time.perf_counter()
    entry = {
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "phase": phase,
        "pair_id": pair_id,
        "repeat": repeat,
    }
    try:
        response = client.post("/v1/embeddings", json={"model": model, "input": payload})
        latency = (time.perf_counter() - started) * 1000
        entry.update(status=response.status_code, latency_ms=latency, response=response.text)
        response.raise_for_status()
        body = response.json()
        count = 1 if isinstance(payload, str) else len(payload)
        if body["model"] != model or [row["index"] for row in body["data"]] != list(range(count)):
            raise ValueError("Embedding response model or indices do not match the request.")
        vectors = np.array([row["embedding"] for row in body["data"]], dtype=np.float64)
        if vectors.ndim != 2 or vectors.shape[1] == 0 or not np.isfinite(vectors).all():
            raise ValueError("Embedding response contains invalid vectors.")
        return vectors, latency, body["usage"]["total_tokens"]
    except Exception as error:
        entry.update(error=repr(error))
        raise
    finally:
        raw.write(json.dumps(entry, ensure_ascii=False) + "\n")
        raw.flush()


def run(args, run_dir):
    shutil.copyfile(args.pairs, run_dir / "code_pairs.json")
    source = (run_dir / "code_pairs.json").read_bytes()
    base_url = f"http://localhost:{args.port}"
    write_json(
        run_dir / "config.json",
        {
            "url": base_url,
            "model": args.model,
            "repeats": args.repeats,
            "warmups": 2,
            "batch_size_per_request": 2,
            "gpu_probe_input_count": 24,
            "input_type": "document",
            "pairs_sha256": hashlib.sha256(source).hexdigest(),
        },
    )
    pairs = json.loads(source)
    if len({pair["id"] for pair in pairs}) != len(pairs) or any(
        sum(pair["category"] == category for pair in pairs) < 4 for category in CATEGORIES
    ) or any(pair["category"] not in CATEGORIES for pair in pairs):
        raise ValueError("Expected unique pair IDs and at least four pairs in each category.")

    samples = {pair["id"]: [] for pair in pairs}
    latencies = []
    with (
        httpx.Client(base_url=base_url, timeout=120, trust_env=False) as client,
        gzip.open(run_dir / "responses.jsonl.gz", mode="wt", encoding="utf-8") as raw,
        (run_dir / "requests.jsonl").open("w") as results,
        (run_dir / "nvidia-smi.log").open("w") as gpu_log,
    ):
        for endpoint, name in (("/health", "health.json"), ("/v1/models", "models.json")):
            response = client.get(endpoint)
            (run_dir / name).write_text(response.text + "\n")
            response.raise_for_status()
        health = json.loads((run_dir / "health.json").read_text())
        if (
            health["model"] != args.model or health["device"] != "cpu"
            or health["cuda_visible_devices"] != "" or health["torch_cuda_initialized"]
        ):
            raise ValueError(f"Expected requested model on CPU: {health}")
        pid = health["pid"]
        gpu_snapshot(gpu_log, "server ready", pid)
        first = [pairs[0]["left"], pairs[0]["right"]]
        for index in range(1, 3):
            request(client, raw, args.model, first, "warmup", pairs[0]["id"], index)
        # GPU の観測専用リクエストはレイテンシ集計から外す。
        with ThreadPoolExecutor(max_workers=1) as pool:
            probe = pool.submit(request, client, raw, args.model, first * 12, "gpu_probe", pairs[0]["id"])
            gpu_snapshot(gpu_log, "during probe request", pid)
            probe.result()

        for repeat in range(1, args.repeats + 1):
            for pair in pairs:
                pair_id = pair["id"]
                vectors, latency, tokens = request(
                    client, raw, args.model, [pair["left"], pair["right"]], "measurement", pair_id, repeat
                )
                left, right = vectors
                norm = np.linalg.norm(left) * np.linalg.norm(right)
                if norm == 0:
                    raise ValueError(f"Received a zero vector for {pair_id}.")
                cosine = float(np.clip(np.dot(left, right) / norm, -1, 1))
                samples[pair_id].append(cosine)
                latencies.append(latency)
                row = {
                    "repeat": repeat, "id": pair_id, "category": pair["category"],
                    "cosine": cosine, "latency_ms": latency, "tokens": tokens,
                }
                results.write(json.dumps(row) + "\n")
                results.flush()
        gpu_snapshot(gpu_log, "after measurements, server still ready", pid)
        response = client.get("/health")
        (run_dir / "health-after.json").write_text(response.text + "\n")
        response.raise_for_status()
        if response.json()["torch_cuda_initialized"]:
            raise ValueError("CUDA initialized during measurement.")

    pair_scores = [
        {"id": pair["id"], "category": pair["category"], "cosine": statistics.mean(samples[pair["id"]])}
        for pair in pairs
    ]
    summary = {
        "model": args.model,
        "pairs": pair_scores,
        "categories": {
            category: stats([row["cosine"] for row in pair_scores if row["category"] == category])
            for category in CATEGORIES
        },
        "latency_ms": stats(latencies) | {
            "n": len(latencies),
            "median": statistics.median(latencies),
            "p95": float(np.percentile(latencies, 95)),
        },
        "thresholds": threshold_results(pair_scores),
    }
    write_json(run_dir / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--pairs", type=Path, default=TASK_DIR / "embedding/pairs/code_pairs.json")
    parser.add_argument("--log-dir", type=Path, default=TASK_DIR / "logs/embedding")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.repeats < 1:
        parser.error("Port must be between 1 and 65535 and repeats must be positive.")
    args.log_dir.mkdir(parents=True, exist_ok=True)
    model_name = args.model.rsplit("/", 1)[-1]
    run_dir = Path(tempfile.mkdtemp(prefix=f"benchmark-{model_name}-", dir=args.log_dir))
    print(run_dir, flush=True)
    run(args, run_dir)


if __name__ == "__main__":
    main()
