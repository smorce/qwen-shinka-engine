"""実推論で収集した隠れ状態を使い、LM head の一致度と時間を測る。"""

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
from torch.nn import functional as F

SCRIPTS = Path(__file__).resolve().parent
QWEN = SCRIPTS.parent
sys.path[:0] = [str(QWEN), str(SCRIPTS)]
from initial import MODEL_REVISION, load_model_and_tokenizer

ARTIFACTS = Path(sys.prefix).resolve().parent / "artifacts"
CACHE = ARTIFACTS / "bench_hidden" / MODEL_REVISION / "verify_hidden.pt"
BASES = ("Q_hidden", "Q_weight", "Q_rand")
PROMPT_IDS = [f"verify-{i:02}" for i in range(1, 41)]
NEW_TOKENS = 250
STEPS = len(PROMPT_IDS) * NEW_TOKENS
HIDDEN_SIZE = 1024
VOCAB_SIZE = 248320
WARMUP = 100
ITERS = 2000
BLOCK = 50


def command():
    return shlex.join([sys.executable, *sys.argv])


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as fp:
        tmp = Path(fp.name)
        try:
            json.dump(data, fp, ensure_ascii=False, indent=2)
            fp.write("\n")
            fp.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def grams(text):
    normalized = re.sub(r"\s+", " ", text).strip().lower()
    return {normalized[i:i + 40] for i in range(len(normalized) - 39)}


def verify_prompts():
    config = read_json(SCRIPTS / "verify_prompts.json")
    prompts = config["prompts"]
    if config["max_new_tokens"] != NEW_TOKENS or [p["id"] for p in prompts] != PROMPT_IDS:
        raise ValueError("Expected 40 ordered verify prompts with max_new_tokens=250")
    ids, seen = set(), {}
    paths = {
        QWEN / "prompts_evolve.json",
        QWEN / "prompts_holdout.json",
        SCRIPTS / "calib_prompts.json",
        ARTIFACTS.parent / "scripts" / "calib_prompts.json",
    }
    for path in sorted(paths):
        if path.exists():
            for prompt in read_json(path)["prompts"]:
                ids.add(prompt["id"])
                seen.update(dict.fromkeys(grams(prompt["text"]), f"{path}:{prompt['id']}"))
    for prompt in prompts:
        prompt_id, text = prompt["id"], prompt["text"]
        if not 300 <= len(text) <= 1500:
            raise ValueError(f"{prompt_id}: prompt length must be between 300 and 1500")
        if prompt_id in ids:
            raise ValueError(f"Duplicate prompt ID: {prompt_id}")
        fragments = grams(text)
        overlap = fragments.intersection(seen)
        if overlap:
            raise ValueError(f"{prompt_id} shares a 40-character substring with {seen[min(overlap)]}")
        ids.add(prompt_id)
        seen.update(dict.fromkeys(fragments, prompt_id))
    return prompts


class ReferenceHead:
    def __init__(self, weight):
        self.weight = weight
        self.rows = torch.arange(len(weight), device=weight.device)

    def __call__(self, h):
        return F.linear(h, self.weight).argmax(dim=-1)

    def forward_with_stats(self, h):
        logits = F.linear(h, self.weight)
        ids = logits.argmax(dim=-1)
        return ids, logits.gather(-1, ids[:, None]).squeeze(-1), {
            "stage1_survivors": len(self.rows),
            "full_eval_idx": self.rows,
        }


def load_model():
    model, tokenizer = load_model_and_tokenizer()
    weight = model.lm_head.weight
    if weight.dtype != torch.bfloat16 or weight.shape != (VOCAB_SIZE, HIDDEN_SIZE):
        raise ValueError(f"Unexpected LM head weight: {weight.dtype}, {tuple(weight.shape)}")
    return model, tokenizer


@torch.inference_mode()
def collect():
    prompts = verify_prompts()
    model, tokenizer = load_model()
    weight = model.lm_head.weight
    hidden = weight.new_empty((STEPS, HIDDEN_SIZE))
    logits = weight.new_empty(STEPS)
    tokens = torch.empty(STEPS, dtype=torch.int64, device=weight.device)
    for i, prompt in enumerate(prompts):
        input_ids = tokenizer(prompt["text"], return_tensors="pt").input_ids.to(weight.device)
        past = None
        for row in range(i * NEW_TOKENS, (i + 1) * NEW_TOKENS):
            outputs = model.model(input_ids=input_ids, past_key_values=past, use_cache=True)
            past = outputs.past_key_values
            h = outputs.last_hidden_state[:, -1, :]
            scores = F.linear(h, weight)
            token = scores.argmax(dim=-1, keepdim=True)
            hidden[row:row + 1] = h
            tokens[row:row + 1] = token[:, 0]
            logits[row:row + 1] = scores.gather(-1, token)[:, 0]
            input_ids = token
        print(f"Collected {prompt['id']} ({(i + 1) * NEW_TOKENS}/{STEPS})", flush=True)

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=CACHE.parent, delete=False) as fp:
        tmp = Path(fp.name)
        try:
            torch.save({
                "hidden": hidden.cpu(),
                "token_ids": tokens.cpu(),
                "top1_logit": logits.cpu(),
                "prompt_id": [pid for pid in PROMPT_IDS for _ in range(NEW_TOKENS)],
                "step": torch.arange(NEW_TOKENS).repeat(len(PROMPT_IDS)),
            }, fp)
            fp.flush()
            fp.seek(0)
            sha256 = hashlib.file_digest(fp, "sha256").hexdigest()
            fp.close()
            tmp.replace(CACHE)
        finally:
            tmp.unlink(missing_ok=True)
    write_json(CACHE.with_suffix(".json"), {
        "sha256": sha256, "steps": STEPS, "prompt_ids": PROMPT_IDS, "command": command(),
    })
    print(f"Saved {CACHE} (sha256={sha256})")


def read_cache(path):
    metadata = read_json(path.with_suffix(".json"))
    with path.open("rb") as fp:
        sha256 = hashlib.file_digest(fp, "sha256").hexdigest()
        if sha256 != metadata["sha256"]:
            raise ValueError(f"Hidden cache SHA-256 mismatch: {path}")
        fp.seek(0)
        data = torch.load(fp, weights_only=True, map_location="cpu")
    for key, shape, dtype in (
        ("hidden", (STEPS, HIDDEN_SIZE), torch.bfloat16),
        ("token_ids", (STEPS,), torch.int64),
        ("top1_logit", (STEPS,), torch.bfloat16),
        ("step", (STEPS,), torch.int64),
    ):
        if data[key].shape != shape or data[key].dtype != dtype:
            raise ValueError(f"Invalid hidden cache tensor: {key}")
    if (
        metadata["steps"] != STEPS
        or metadata["prompt_ids"] != PROMPT_IDS
        or data["prompt_id"] != [pid for pid in PROMPT_IDS for _ in range(NEW_TOKENS)]
        or not torch.equal(data["step"], torch.arange(NEW_TOKENS).repeat(len(PROMPT_IDS)))
    ):
        raise ValueError(f"Invalid prompt IDs or step numbers in hidden cache: {path}")
    return data, {"path": str(path), "sha256": sha256, "steps": STEPS}


def percentiles(values, include_max=False):
    values = torch.as_tensor(values, dtype=torch.float64)
    p50, p95 = torch.quantile(values, torch.tensor([0.5, 0.95], dtype=values.dtype)).tolist()
    result = {"p50": p50, "p95": p95}
    if include_max:
        result["max"] = float(values.max())
    return result


def check_reference(head, rows, cache):
    tokens, logits = [], []
    for h in rows:
        ids, top1, _ = head.forward_with_stats(h)
        tokens.append(ids)
        logits.append(top1)
    token_ids = torch.cat(tokens)
    top1_logit = torch.cat(logits)
    assert torch.equal(token_ids.cpu(), cache["token_ids"]), "Reference token IDs differ from the cache"
    return token_ids, top1_logit.view(torch.int16)


def correctness(head, rows, reference_ids, reference_bits):
    survivors, full_eval, failures = [], [], []
    for h, ref_id, ref_bits in zip(rows, reference_ids.split(1), reference_bits.split(1), strict=True):
        ids, logits, stats = head.forward_with_stats(h)
        indices = stats["full_eval_idx"].to(device=h.device)
        failures.append(torch.stack((
            ~(indices == ref_id).any(),
            (ids != ref_id).any(),
            (logits.view(torch.int16) != ref_bits).any(),
        )))
        survivors.append(stats["stage1_survivors"] / VOCAB_SIZE)
        full_eval.append(len(indices) / VOCAB_SIZE)
    bound, token, logit = torch.stack(failures).sum(dim=0).cpu().tolist()
    return {
        "bound_violations": bound,
        "token_id_mismatches": token,
        "top1_logit_bf16_mismatches": logit,
        "stage1_survivor_rate": percentiles(survivors, include_max=True),
        "full_eval_rate": percentiles(full_eval, include_max=True),
    }


def log_gpu_processes():
    smi = shutil.which("nvidia-smi") or Path("/usr/lib/wsl/lib/nvidia-smi")
    print(f"GPU process snapshot (benchmark PID {os.getpid()}): {smi}", flush=True)
    if Path(smi).is_file():
        subprocess.run([smi], check=False, timeout=10)
    else:
        print("nvidia-smi is unavailable", flush=True)
    # WSL2 では nvidia-smi のプロセス一覧から CUDA クライアントが漏れることがある。
    if Path("/dev/dxg").exists() and (fuser := shutil.which("fuser")):
        clients = subprocess.run([fuser, "/dev/dxg"], capture_output=True, text=True, timeout=10)
        print(f"WSL GPU device clients: {clients.stdout.strip()}", flush=True)


def timing(reference, head, rows):
    for h in rows[:WARMUP]:
        reference(h)
        head(h)
    torch.cuda.synchronize()
    events = [
        [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(ITERS)]
        for _ in range(2)
    ]
    log_gpu_processes()
    for block_start in range(0, ITERS, BLOCK):
        for candidate, pairs in zip((reference, head), events, strict=True):
            for i in range(block_start, block_start + BLOCK):
                start, end = pairs[i]
                start.record()
                candidate(rows[i])
                end.record()
    torch.cuda.synchronize()
    log_gpu_processes()
    reference_ms, head_ms = [
        percentiles([start.elapsed_time(end) for start, end in pairs]) for pairs in events
    ]
    return {
        "warmup": WARMUP, "iters": ITERS, "block": BLOCK,
        "reference_ms": reference_ms, "head_ms": head_ms,
        "ratio_p50": head_ms["p50"] / reference_ms["p50"],
    }


@torch.inference_mode()
def run(args, started):
    import triton

    cache, cache_info = read_cache(args.hidden_cache.resolve())
    model, _ = load_model()
    weight = model.lm_head.weight
    del model
    torch.cuda.reset_peak_memory_stats()
    reference = ReferenceHead(weight)
    rows = cache["hidden"].to(weight.device).split(1)
    bases = {}
    measured = None
    if args.head == "reference":
        metrics = correctness(
            reference, rows, cache["token_ids"].to(weight.device),
            cache["top1_logit"].to(weight.device).view(torch.int16),
        )
        assert metrics["token_id_mismatches"] == 0, "Reference token IDs differ from the cache"
        bases["reference"] = metrics
        measured = timing(reference, reference, rows)
    else:
        from screening_head import ScreeningHead

        reference_ids, reference_bits = check_reference(reference, rows, cache)
        for basis in BASES if args.basis == "all" else (args.basis,):
            head = ScreeningHead(weight, args.artifacts_dir, basis)
            bases[basis] = correctness(head, rows, reference_ids, reference_bits)
            if basis == args.timing_basis:
                measured = timing(reference, head, rows)
            del head
        if measured is None:
            head = ScreeningHead(weight, args.artifacts_dir, args.timing_basis)
            measured = timing(reference, head, rows)

    result = {
        "schema_version": 1,
        "model_revision": MODEL_REVISION,
        "vocab_size": VOCAB_SIZE,
        "hidden_size": HIDDEN_SIZE,
        "hidden_cache": cache_info,
        "head": args.head,
        "timing_basis": "reference" if args.head == "reference" else args.timing_basis,
        "bases": bases,
        "timing": measured,
        "vram": {"max_memory_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2},
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "command": command(),
        "wall_s": time.perf_counter() - started,
    }
    write_json(args.out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("collect", help="Collect verification hidden states")
    bench = commands.add_parser("run", help="Check accuracy and benchmark the LM head")
    bench.add_argument("--head", choices=("reference", "screening"), required=True)
    bench.add_argument("--basis", choices=(*BASES, "all"), default="all")
    bench.add_argument("--timing-basis", choices=BASES, default="Q_hidden")
    bench.add_argument("--out", type=Path, required=True)
    bench.add_argument("--hidden-cache", type=Path, default=CACHE)
    bench.add_argument(
        "--artifacts-dir", type=Path,
        default=os.environ.get("LM_HEAD_ARTIFACTS_DIR", ARTIFACTS / "lm_head_basis" / MODEL_REVISION),
    )
    args = parser.parse_args()
    if args.action == "collect":
        collect()
    else:
        run(args, started)


if __name__ == "__main__":
    main()
