"""INT8 種と prefill 候補の計測（profile / measure）。

使い方（メイン作業コピーの venv と既存 HF キャッシュを使う）:

  M=/home/smorce/agent-manager-projects/qwen-shinka-engine
  $M/task/qwen/.venv/bin/python -B task/qwen_prefill/prefill_bench.py profile
  $M/task/qwen/.venv/bin/python -B task/qwen_prefill/prefill_bench.py measure

profile: 種（task/qwen_quant/initial.py）だけを計測し PREFILL_PROFILE.json を書く。
measure: 種と候補（task/qwen_prefill/initial.py）を同一プロセス・GPU・ストリーム・モデルで
         交互に計測し、replica・品質・境界チェックと合わせて PREFILL_IMPL.json を書く。

候補の契約（measure が前提とするもの）:
  - 公開 decode_greedy と共通の _prefill(backbone, input_ids) を持ち、空キャッシュから
    use_cache=True でバックボーンを実行した結果（last_hidden_state と past_key_values を持つ
    HF 互換の出力）を返す。候補の計時対象はこの関数呼び出しそのもの。
  - _int8_for(model).restore() が復元 BF16 重みを一時適用するコンテキストを返す。
  - _head_for(weight) が LM head スクリーン（.b を持つ）を返す。
種は _prefill を持たないため、種の prefill は種の _decode_static と同じ
backbone(input_ids=..., past_key_values=None, use_cache=True) 呼び出しで計時する。
"""

import argparse
import datetime
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time
import uuid
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["QWEN_BACKBONE_INT8"] = "1"

TASK_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_DIR.parents[1]
QUANT_DIR = REPO_ROOT / "task" / "qwen_quant"
BACKBONE_DIR = REPO_ROOT / "task" / "qwen_backbone"
SEED_PATH = QUANT_DIR / "initial.py"
CANDIDATE_PATH = TASK_DIR / "initial.py"  # measure --candidate で試験用に差し替え可（証跡は verify-final で不合格になる）
EVOLVE_PATH = TASK_DIR / "prompts_evolve.json"
HOLDOUT_PATH = TASK_DIR / "prompts_holdout.json"
PROFILE_PATH = TASK_DIR / "PREFILL_PROFILE.json"
IMPL_PATH = TASK_DIR / "PREFILL_IMPL.json"
MODEL_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
LENGTHS = (512, 4096)
SAMPLES = 11  # 要件は5回以上（共有 GPU の揺れに備えて多めに取る）
WARMUP = 2
PAIRS = 10  # 要件は5組以上
REPLICA_TIMED = 3
STEPS = 64
COPIES = {
    "evaluate.py": BACKBONE_DIR / "evaluate.py",
    "prompts_evolve.json": BACKBONE_DIR / "prompts_evolve.json",
    "prompts_holdout.json": BACKBONE_DIR / "prompts_holdout.json",
}
# 凍結閾値（prefill_verify.py と同値。verify-final が両者の一致を検査する）。
THRESHOLDS = {
    "min_reduction_512": 0.15,
    "min_reduction_4096": 0.10,
    "max_exp_ce_delta": 1.005,
    "min_argmax_agreement_vs_seed": 0.99,
    "generated_ids_exact_both_modes": True,
    "min_replica_median_tok_s": 170.0,
}
TASK_MINUTES_AFTER_PROFILE = 115  # 次タスク 95 分 + 検証と取り込み 20 分


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_json(obj):
    data = json.dumps(obj, separators=(",", ":"), ensure_ascii=True, sort_keys=False)
    return hashlib.sha256(data.encode("ascii")).hexdigest()


def now_utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def load_module(path, name):
    """評価器と同じく、バイトコードを使わずにソースを compile/exec して別名で読み込む。"""
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    source = Path(path).read_bytes()
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def setup(seed):
    torch = seed.torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if seed.MODEL_REVISION != MODEL_REVISION:
        raise RuntimeError("Seed model revision differs from the pinned revision")
    model, tokenizer = seed.load_model_and_tokenizer()
    return torch, model, tokenizer


def environment(torch, model):
    import transformers
    import triton

    return {
        "python": sys.executable,
        "python_version": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "triton": triton.__version__,
        "device": torch.cuda.get_device_name(0),
        "cuda_runtime": torch.version.cuda,
        "dtype": str(model.dtype),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "model_id": "Qwen/Qwen3.5-0.8B",
        "model_revision": MODEL_REVISION,
        "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"),
        "qwen_backbone_int8": os.environ.get("QWEN_BACKBONE_INT8"),
        "stream": int(torch.cuda.current_stream().cuda_stream),
        "hostname_hash": hashlib.sha256(platform.node().encode()).hexdigest()[:16],
    }


def build_inputs(tokenizer):
    """prompts_evolve.json の全テキストをファイル順に改行連結し、特殊トークンなしでトークン化。"""
    prompts = json.loads(EVOLVE_PATH.read_text(encoding="utf-8"))["prompts"]
    text = "\n".join(p["text"] for p in prompts)
    base = tokenizer(text, add_special_tokens=False).input_ids
    if not base:
        raise RuntimeError("Empty tokenization of prompts_evolve.json")
    out = {}
    for length in LENGTHS:
        ids = (base * (length // len(base) + 1))[:length]
        out[length] = ids
    meta = {"source": "prompts_evolve.json texts joined with '\\n' in file order, "
                      "add_special_tokens=False, repeated as needed, first N tokens",
            "base_token_count": len(base), "repeated": {str(n): n > len(base) for n in LENGTHS}}
    return out, meta


def median(xs):
    return statistics.median(xs)


# ---------------------------------------------------------------- 計時の部品
def seed_prefill(module):
    fn = getattr(module, "_prefill", None)
    if fn is not None:
        return fn

    def call(backbone, input_ids):
        return backbone(input_ids=input_ids, past_key_values=None, use_cache=True)

    return call


def time_prefill(torch, model, module, ids_gpu):
    """復元重みの適用・パック準備は区間外。区間は空キャッシュからの prefill 呼び出しのみ。"""
    prefill = seed_prefill(module)
    pack = module._int8_for(model)
    with torch.inference_mode(), pack.restore():
        ids = ids_gpu.clone()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        start.record()
        out = prefill(model.model, ids)
        end.record()
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        event = start.elapsed_time(end) / 1e3
        if out.last_hidden_state.shape[1] != ids.shape[1]:
            raise RuntimeError("Prefill output length mismatch")
        del out
    return wall, event


def time_ttft(torch, model, module, ids_gpu):
    """公開 decode_greedy(max_new_tokens=1) の呼び出し前から第1トークンのホスト取得まで。"""
    ids = ids_gpu.clone()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = module.decode_greedy(model, ids, 1, eos_token_id=None, return_logits=False)
    token = int(out[0, 0].item())
    wall = time.perf_counter() - t0
    return wall, token


# ---------------------------------------------------------------- profile
def _category(name):
    if name.endswith(".self_attn"):
        return "self_attention"
    if name.endswith(".linear_attn"):
        return "deltanet"
    if name.endswith(".mlp"):
        return "ffn"
    return None


def profile_breakdown(torch, model, module, ids_gpu, runs):
    """モジュール境界の CUDA Event で自己注意・DeltaNet・FFN を重複なく測り、残りを「その他」とする。"""
    targets = [(n, m, _category(n)) for n, m in model.model.named_modules() if _category(n)]
    records = []
    handles = []

    def pre(cat):
        def hook(mod, args, kwargs=None):
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            records.append((cat, "start", ev))
        return hook

    def post(cat):
        def hook(mod, args, out):
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            records.append((cat, "end", ev))
        return hook

    for _, m, cat in targets:
        handles.append(m.register_forward_pre_hook(pre(cat)))
        handles.append(m.register_forward_hook(post(cat)))
    pack = module._int8_for(model)
    samples = []
    try:
        with torch.inference_mode(), pack.restore():
            for run in range(WARMUP + runs):
                records.clear()
                ids = ids_gpu.clone()
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                s.record()
                out = model.model(input_ids=ids, past_key_values=None, use_cache=True)
                e.record()
                torch.cuda.synchronize()
                wall = time.perf_counter() - t0
                del out
                total = s.elapsed_time(e) / 1e3
                parts = {"self_attention": 0.0, "deltanet": 0.0, "ffn": 0.0}
                stack = []
                for cat, kind, ev in records:
                    if kind == "start":
                        stack.append((cat, ev))
                    else:
                        c0, ev0 = stack.pop()
                        if c0 != cat or stack:
                            raise RuntimeError("Nested or unbalanced profiled modules")
                        parts[cat] += ev0.elapsed_time(ev) / 1e3
                parts["other"] = total - sum(parts.values())
                if run >= WARMUP:
                    samples.append({"hooked_event_total_s": total, "hooked_wall_s": wall,
                                    "regions_s": parts, "span_count": len(records) // 2})
    finally:
        for h in handles:
            h.remove()
    return samples


def gpu_trace(torch, model, module, ids_gpu):
    """torch.profiler（CUPTI）で GPU カーネル時間の合計を取り、区間外のアイドルを見積もる。"""
    try:
        from torch.profiler import ProfilerActivity, profile
        pack = module._int8_for(model)
        with torch.inference_mode(), pack.restore():
            ids = ids_gpu.clone()
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                out = model.model(input_ids=ids, past_key_values=None, use_cache=True)
                torch.cuda.synchronize()
            del out
        kernel_us = 0.0
        kernels = 0
        for evt in prof.events():
            dev = str(getattr(evt, "device_type", ""))
            if dev.endswith("CUDA") and evt.name and not evt.name.startswith("cuda"):
                kernel_us += evt.self_device_time_total if hasattr(evt, "self_device_time_total") \
                    else evt.self_cuda_time_total
                kernels += 1
        if kernels == 0:
            return {"available": False,
                    "reason": "torch.profiler returned no CUDA kernel events: CUPTI failed to "
                              "initialize in this process (CUPTI_ERROR_NOT_INITIALIZED under "
                              "WSL2), so no GPU trace exists; the breakdown uses module-boundary "
                              "CUDA Events and host perf_counter only"}
        return {"available": True, "kernel_time_sum_s": kernel_us / 1e6, "kernel_count": kernels,
                "note": "single traced run (profiler-on; slower host). Used only for the "
                        "GPU-busy vs event-total cross-check, not for the per-region breakdown"}
    except Exception as exc:  # 取得不能の理由を記録する
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}


def run_profile(args):
    started = now_utc()
    seed = load_module(SEED_PATH, "qwen_prefill_seed")
    torch, model, tokenizer = setup(seed)
    inputs, input_meta = build_inputs(tokenizer)
    env = environment(torch, model)
    with torch.cuda.device(0):
        seed._int8_for(model)  # パック準備は計時の外
    result = {"lengths": {}}
    for length in LENGTHS:
        ids_gpu = torch.tensor([inputs[length]], device="cuda")
        for _ in range(WARMUP):
            time_prefill(torch, model, seed, ids_gpu)
            time_ttft(torch, model, seed, ids_gpu)
        pre_wall, pre_event, ttft, tokens = [], [], [], []
        for _ in range(SAMPLES):
            # prefill と TTFT を交互に採り、共有 GPU の状態変化が両者に同じく掛かるようにする。
            w, e = time_prefill(torch, model, seed, ids_gpu)
            pre_wall.append(w)
            pre_event.append(e)
            w, tok = time_ttft(torch, model, seed, ids_gpu)
            ttft.append(w)
            tokens.append(tok)
        prof = profile_breakdown(torch, model, seed, ids_gpu, SAMPLES)
        trace = gpu_trace(torch, model, seed, ids_gpu)
        regions = {k: median([s["regions_s"][k] for s in prof])
                   for k in ("self_attention", "deltanet", "ffn", "other")}
        hooked_total = median([s["hooked_event_total_s"] for s in prof])
        entry = {
            "input_tokens": length,
            "input_ids": inputs[length],
            "input_ids_sha256": sha256_json(inputs[length]),
            "prefill": {
                "wall_s": pre_wall, "event_s": pre_event,
                "median_wall_s": median(pre_wall), "median_event_s": median(pre_event),
                "wall_minus_event_median_s": median(pre_wall) - median(pre_event),
                "relative_spread_event": (max(pre_event) - min(pre_event)) / median(pre_event),
            },
            "ttft": {"wall_s": ttft, "median_wall_s": median(ttft), "first_tokens": tokens},
            "profile": {
                "samples": prof,
                "median_regions_s": regions,
                "median_hooked_event_total_s": hooked_total,
                "hook_overhead_s": hooked_total - median(pre_event),
                "gpu_trace": trace,
            },
        }
        if trace.get("available"):
            entry["profile"]["gpu_idle_in_event_total_s"] = (
                median(pre_event) - trace["kernel_time_sum_s"])
        result["lengths"][str(length)] = entry
        print(f"L={length}: prefill event {median(pre_event)*1e3:.2f} ms wall "
              f"{median(pre_wall)*1e3:.2f} ms ttft {median(ttft)*1e3:.2f} ms regions "
              + ", ".join(f"{k}={v*1e3:.2f}ms" for k, v in regions.items()), file=sys.stderr)
    result["candidates"] = candidate_bounds(result["lengths"])
    profile = {
        "kind": "seed_prefill_profile",
        "created_utc": started,
        "finished_utc": now_utc(),
        "deadline_utc": (datetime.datetime.now(datetime.timezone.utc)
                         + datetime.timedelta(minutes=TASK_MINUTES_AFTER_PROFILE)
                         ).isoformat(timespec="seconds"),
        "seed_path": "task/qwen_quant/initial.py",
        "seed_sha256": sha256_file(SEED_PATH),
        "copies": {name: {"source": str(src.relative_to(REPO_ROOT)), "sha256": sha256_file(src)}
                   for name, src in {**COPIES, "initial.py": SEED_PATH}.items()},
        "environment": env,
        "inputs": input_meta,
        "frozen_thresholds": THRESHOLDS,
        "method": {
            "prefill": "inside _int8_for(model).restore() (pack built and weights swapped "
                       "before the interval; state transfer and LM head excluded): input clone, "
                       "torch.cuda.synchronize, perf_counter + CUDA Event record, "
                       "model.model(input_ids, past_key_values=None, use_cache=True) (fresh cache), "
                       "CUDA Event record, synchronize, perf_counter. Same process/GPU/stream; "
                       f"{WARMUP} warm-ups then {SAMPLES} samples per length, prefill and TTFT "
                       "samples interleaved. The GPU is shared with a resident llama-server "
                       "process, which causes bimodal outliers; medians are reported",
            "ttft": "warm public decode_greedy(model, ids, max_new_tokens=1, eos_token_id=None, "
                    "return_logits=False): synchronize, perf_counter before the call, until "
                    "int(out[0,0].item()) returns the first token on the host (includes weight "
                    "swap, prefill, state transfer, LM head screening)",
            "breakdown": "separate pass: forward pre/post hooks on every layer's self_attn, "
                         "linear_attn and mlp record CUDA Events on the current stream; each "
                         "module interval is summed into its category (modules are sequential "
                         "and non-nested, checked); other = hooked event total - the three "
                         "(embedding, input/post-attention RMSNorms, residual adds, final norm, "
                         "rotary embedding, mask/cache bookkeeping, inter-module host gaps). "
                         "Hook overhead = hooked total - unhooked prefill event median. "
                         "Region times include any GPU idle caused by host launch latency inside "
                         "the module; the wall-vs-event gap is NOT treated as pure Python time",
            "gpu_trace": "torch.profiler CUPTI single run; only kernel-time sum is used as a "
                         "cross-check; per-module attribution is from CUDA Events",
        },
        **result,
    }
    PROFILE_PATH.write_text(json.dumps(profile, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    print(f"wrote {PROFILE_PATH}", file=sys.stderr)


CANDIDATE_REGIONS = {
    "int8_or_fused_projection_gemm": {
        "regions": ["ffn", "self_attention", "deltanet"],
        "idea": "run prefill projections from the INT8 codes (or fused gate/up, qkv) instead of "
                "HF per-module BF16 GEMMs on restored weights; touches the projection part of "
                "FFN / attention / DeltaNet regions",
    },
    "deltanet_chunked_kernel": {
        "regions": ["deltanet"],
        "idea": "replace the HF torch fallback chunk_gated_delta_rule / causal conv with a "
                "fused Triton chunked kernel",
    },
    "attention_sdpa_backend": {
        "regions": ["self_attention"],
        "idea": "flash / efficient SDPA backend and fused RoPE for the 6 full-attention layers",
    },
    "norm_residual_fusion_and_launch_overhead": {
        "regions": ["other"],
        "idea": "fused add+RMSNorm, avoiding mask construction, CUDA graph for fixed lengths",
    },
}


def candidate_bounds(lengths):
    """候補ごとに削減可能な区間の合計（全削除時の上限）と必要短縮量を比較する。"""
    out = {"definition": "upper_bound_s = sum of the median region times the candidate can "
                         "touch (i.e. if those regions became free); required_s = threshold "
                         "x seed median prefill event time",
           "per_candidate": {}, "all_candidates": {}}
    req = {"512": THRESHOLDS["min_reduction_512"], "4096": THRESHOLDS["min_reduction_4096"]}
    for name, spec in CANDIDATE_REGIONS.items():
        per = {"regions": spec["regions"], "idea": spec["idea"]}
        for key, entry in lengths.items():
            regs = entry["profile"]["median_regions_s"]
            base = entry["prefill"]["median_event_s"]
            bound = sum(max(0.0, regs[r]) for r in spec["regions"])
            per[key] = {"upper_bound_s": bound, "upper_bound_fraction": bound / base,
                        "required_s": req[key] * base, "bound_exceeds_required": bound > req[key] * base}
        out["per_candidate"][name] = per
    stop = []
    for key, entry in lengths.items():
        base = entry["prefill"]["median_event_s"]
        regs = entry["profile"]["median_regions_s"]
        union = sum(max(0.0, v) for v in regs.values())
        ev = entry["prefill"]["event_s"]
        err = max(ev) - min(ev)
        out["all_candidates"][key] = {
            "upper_bound_s": union, "required_s": req[key] * base,
            "seed_median_event_s": base, "measurement_error_s": err,
            "non_target_cost_lower_bound_s": 0.0,
            "non_target_note": "all four regions are targeted by at least one candidate, so no "
                               "measured cost is excluded (lower bound 0)",
            "upper_bound_plus_error_below_required": union + err < req[key] * base,
        }
        if union + err < req[key] * base:
            stop.append(key)
    out["stop_rationale"] = (
        {"lengths_below_requirement": stop,
         "reason": "even removing every reducible region (plus measurement error) cannot reach "
                   "the required reduction"} if stop else None)
    out["stop_rationale_note"] = (
        "No stop rationale: across all considered candidates every region is reducible in "
        "principle, so the combined upper bound exceeds the required reduction at both lengths; "
        "a stop is only recorded when the combined bound minus non-target costs and error is "
        "below a threshold" if not stop else "")
    return out


# ---------------------------------------------------------------- measure
class Impl:
    """種・候補ごとに model.__dict__ 内のキャッシュを分離して切り替える。"""

    def __init__(self, name, module, model):
        self.name, self.module, self.model = name, module, model
        self.stash = {}

    def __enter__(self):
        d = self.model.__dict__
        for k in [k for k in d if k.startswith("_qwen")]:
            raise RuntimeError(f"Unexpected leftover cache {k}")
        d.update(self.stash)
        return self.module

    def __exit__(self, *exc):
        d = self.model.__dict__
        self.stash = {k: d.pop(k) for k in [k for k in d if k.startswith("_qwen")]}
        return False


def prefill_fn(impl):
    if impl.name == "candidate":
        fn = getattr(impl.module, "_prefill", None)
        if fn is None:
            raise RuntimeError("Candidate has no _prefill(backbone, input_ids)")
        return fn
    return seed_prefill(impl.module)


def timed_prefill(torch, model, impl, ids_gpu):
    with impl as module:
        fn = prefill_fn(impl)
        pack = module._int8_for(model)
        with torch.inference_mode(), pack.restore():
            ids = ids_gpu.clone()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            s.record()
            out = fn(model.model, ids)
            e.record()
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
            del out
    return wall, s.elapsed_time(e) / 1e3


def timed_ttft(torch, model, impl, ids_gpu):
    with impl as module:
        return time_ttft(torch, model, module, ids_gpu)


def paired(torch, model, impls, ids_gpu, fn):
    for impl in impls:  # ウォームアップ
        for _ in range(WARMUP):
            fn(torch, model, impl, ids_gpu)
    pairs = []
    for i in range(PAIRS):
        order = impls if i % 2 == 0 else impls[::-1]
        rec = {"order": [x.name for x in order]}
        for impl in order:
            rec[impl.name] = fn(torch, model, impl, ids_gpu)
        pairs.append(rec)
    return pairs


def replica(torch, model, impl, inputs):
    """QUANT_IMPL.json replica.procedure の再現（モードごとに精度ループ→1+3回計時）。"""
    with impl as module:
        decode = module.decode_greedy
        expected, modes = [], []
        with torch.inference_mode():
            for ids in inputs:
                a, logits = decode(model, ids.clone(), STEPS, eos_token_id=None, return_logits=True)
                b = decode(model, ids.clone(), STEPS, eos_token_id=None, return_logits=False)
                modes.append(bool(torch.equal(a, b)) and bool(torch.equal(logits.argmax(-1), a)))
                expected.append(a.clone())
                del logits
        runs = []
        for run in range(1 + REPLICA_TIMED):
            run_inputs = [ids.clone() for ids in inputs]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            outs = [decode(model, ids, STEPS, eos_token_id=None, return_logits=False)
                    for ids in run_inputs]
            torch.cuda.synchronize()
            sec = time.perf_counter() - t0
            match = all(torch.equal(o, x) for o, x in zip(outs, expected))
            tokens = sum(o.numel() for o in outs)
            runs.append({"run": run, "kind": "warmup" if run == 0 else "timed", "seconds": sec,
                         "tok_s": tokens / sec, "token_count": tokens,
                         "tokens_match_expected": bool(match)})
    return {"runs": runs,
            "median_decode_tok_s": median([r["tok_s"] for r in runs if r["kind"] == "timed"]),
            "modes_match": modes,
            "generated_ids": [x[0].tolist() for x in expected],
            "procedure": "same process & GPU: accuracy loop (return_logits=True then False per "
                         "holdout prompt, input.clone(), EOS disabled, 64 tokens), then 1 warm-up "
                         "+ 3 timed passes over the 4 holdout prompts with inputs cloned before "
                         "torch.cuda.synchronize()+perf_counter and synchronize after; each pass "
                         "checked token-exact against this implementation's return_logits=True "
                         "output; tok/s = 256 / seconds"}


def quality(torch, model, impl, items):
    from torch.nn import functional as F

    with impl as module:
        fn = prefill_fn(impl)
        pack = module._int8_for(model)
        per, argmaxes, nll, count, agree = [], [], 0.0, 0, 0
        with torch.inference_mode(), pack.restore():
            for it in items:
                ids, ref = it["input_ids"], it["ref_ids"]
                p, n = ids.shape[1], ref.shape[1]
                full = torch.cat([ids, ref[:, :-1]], dim=1)
                out = fn(model.model, full.clone())
                logits = F.linear(out.last_hidden_state, model.lm_head.weight)
                lp = logits[0].float().log_softmax(dim=-1)[p - 1:p - 1 + n]
                tok = -lp.gather(-1, ref[0].unsqueeze(-1)).squeeze(-1).double()
                am = lp.argmax(-1)
                s, a = float(tok.sum()), int((am == ref[0]).sum())
                nll += s
                count += int(tok.numel())
                agree += a
                argmaxes.append(am.tolist())
                per.append({"id": it["id"], "input_length": p, "first_scored_position": p - 1,
                            "last_scored_position": p - 2 + n, "scored_tokens": int(tok.numel()),
                            "nll_sum": s, "argmax_agreement": a})
                del out, logits, lp
    return {"nll_sum": nll, "token_count": count, "ce": nll / count,
            "ref_argmax_agreement": agree / count, "per_prompt": per, "argmax": argmaxes}


def seed_teacher_forced_check(torch, model, impl, items, pc):
    with impl as module:
        pack = module._int8_for(model)
        with pack.restore():
            return pc.teacher_forced(torch, model, items)


def decode_both(module, model, ids, steps, eos=None):
    a, logits = module.decode_greedy(model, ids.clone(), steps, eos_token_id=eos, return_logits=True)
    b = module.decode_greedy(model, ids.clone(), steps, eos_token_id=eos, return_logits=False)
    return a, logits, b


def boundary_checks(torch, model, impls, items, tokenizer):
    seed_i, cand_i = impls
    res = {}
    torch_ = torch
    hold = [it["input_ids"] for it in items]

    def per_impl(name, fn):
        out = {}
        for impl in impls:
            with impl as module, torch_.inference_mode():
                out[impl.name] = fn(module)
        res[name] = out
        return out

    # holdout 両モード
    def holdout(module):
        rows = []
        for ids in hold:
            a, lg, b = decode_both(module, model, ids, STEPS)
            rows.append({"modes_equal": bool(torch.equal(a, b)),
                         "argmax_equals_tokens": bool(torch.equal(lg.argmax(-1), a)),
                         "ids": a[0].tolist()})
        return rows
    h = per_impl("holdout_both_modes", holdout)
    res["holdout_both_modes"]["seed_equals_candidate"] = [
        x["ids"] == y["ids"] for x, y in zip(h["seed"], h["candidate"])]

    def one_token(module):
        ids = hold[0][:, :1]
        a, lg, b = decode_both(module, model, ids, STEPS)
        return {"modes_equal": bool(torch.equal(a, b)),
                "argmax_equals_tokens": bool(torch.equal(lg.argmax(-1), a)), "ids": a[0].tolist()}
    o = per_impl("input_one_token", one_token)
    o["seed_equals_candidate"] = o["seed"]["ids"] == o["candidate"]["ids"]

    # EOS: 種の生成列の 11 番目のトークンを EOS に指定して固定幅の埋め方を確認する。
    with seed_i as module, torch.inference_mode():
        base = module.decode_greedy(model, hold[0].clone(), STEPS, eos_token_id=None)
    eos = int(base[0, 10])
    first = int((base[0] == eos).nonzero()[0])

    def eos_check(module):
        a, lg, b = decode_both(module, model, hold[0], STEPS, eos)
        exp = base[0].tolist()[:first + 1] + [eos] * (STEPS - first - 1)
        return {"eos_token_id": eos, "first_eos_index": first, "modes_equal": bool(torch.equal(a, b)),
                "matches_expected_fill": a[0].tolist() == exp,
                "argmax_before_eos_equal": bool(torch.equal(lg[0, :first + 1].argmax(-1),
                                                            a[0, :first + 1]))}
    per_impl("eos_fixed_width", eos_check)

    def zero(module):
        a, lg, b = decode_both(module, model, hold[0], 0)
        return {"ids_shape": list(a.shape), "logits_shape": list(lg.shape),
                "false_shape": list(b.shape), "ok": a.shape == (1, 0) and b.shape == (1, 0)}
    per_impl("zero_generation", zero)

    def ctx(length):
        def f(module):
            ids = hold[0].repeat(1, length // hold[0].shape[1] + 1)[:, :length]
            a, lg, b = decode_both(module, model, ids, STEPS)
            r = {"input_length": length, "modes_equal": bool(torch.equal(a, b)),
                 "argmax_equals_tokens": bool(torch.equal(lg.argmax(-1), a)), "ids": a[0].tolist()}
            del lg
            return r
        return f
    c1 = per_impl("context_8128_static", ctx(8128))
    c1["seed_equals_candidate"] = c1["seed"]["ids"] == c1["candidate"]["ids"]
    c2 = per_impl("context_8129_eager", ctx(8129))
    c2["seed_equals_candidate"] = c2["seed"]["ids"] == c2["candidate"]["ids"]

    def batch2(module):
        ids = torch.cat([hold[0][:, :180], hold[1][:, :180]], dim=0)
        a, lg, b = decode_both(module, model, ids, STEPS)
        return {"ids_shape": list(a.shape), "modes_equal": bool(torch.equal(a, b)),
                "argmax_equals_tokens": bool(torch.equal(lg.argmax(-1), a)), "ids": a.tolist()}
    b2 = per_impl("batch2", batch2)
    b2["seed_equals_candidate"] = b2["seed"]["ids"] == b2["candidate"]["ids"]

    def overflow(module):
        head = module._head_for(model.lm_head.weight)
        before = module.decode_greedy(model, hold[0].clone(), STEPS, eos_token_id=None)
        head.b += 1e4
        try:
            a, lg, b = decode_both(module, model, hold[0], STEPS)
            e1, _, e2 = decode_both(module, model, hold[0], STEPS, eos)
            ov = int(head.overflow.item())
        finally:
            head.b -= 1e4
        after = module.decode_greedy(model, hold[0].clone(), STEPS, eos_token_id=None)
        return {"forced_by": "screen bound b += 1e4 so every row survives (> cap)",
                "overflow_value_after": ov, "modes_equal": bool(torch.equal(a, b)),
                "argmax_equals_tokens": bool(torch.equal(lg.argmax(-1), a)),
                "eos_modes_equal": bool(torch.equal(e1, e2)),
                "tokens_vs_static": float((a == before).float().mean()),
                "static_path_restored_after": bool(torch.equal(after, before))}
    per_impl("screen_overflow_and_recovery", overflow)

    def restored(module):
        params = {n: (p.data_ptr(), float(p.float().sum())) for n, p in model.named_parameters()}
        module.decode_greedy(model, hold[0].clone(), STEPS, eos_token_id=None)
        module.decode_greedy(model, hold[0].clone(), STEPS, eos_token_id=None, return_logits=True)
        after = {n: (p.data_ptr(), float(p.float().sum())) for n, p in model.named_parameters()}
        return {"parameters_identical_after_decode": params == after, "count": len(params)}
    per_impl("weight_swap_restored", restored)

    def disabled(module):
        os.environ["QWEN_BACKBONE_INT8"] = "0"
        try:
            a, lg, b = decode_both(module, model, hold[0], STEPS)
        finally:
            os.environ["QWEN_BACKBONE_INT8"] = "1"
        return {"modes_equal": bool(torch.equal(a, b)), "ids": a[0].tolist()}
    d = per_impl("int8_disabled_path", disabled)
    d["seed_equals_candidate"] = d["seed"]["ids"] == d["candidate"]["ids"]

    res["fixed_prefill_state_decode"] = fixed_state_decode(torch, model, impls, hold[0])
    return res


def fixed_state_decode(torch, model, impls, ids):
    """種の prefill 出力 1 つを固定し、両実装の decode をその状態から走らせて完全一致を照合する。"""
    seed_i = impls[0]
    with seed_i as module, torch.inference_mode():
        pack = module._int8_for(model)
        with pack.restore():
            fixed = model.model(input_ids=ids.clone(), past_key_values=None, use_cache=True)
    results = {}
    backbone = model.model
    for impl in impls:
        with impl as module, torch.inference_mode():
            orig_prefill = module.__dict__.get("_prefill")

            def fake(*args, **kwargs):
                return fixed
            backbone.forward_orig = backbone.forward
            backbone.forward = lambda *a, **k: (fixed if k.get("past_key_values") is None
                                                else backbone.forward_orig(*a, **k))
            if orig_prefill is not None:
                module._prefill = fake
            try:
                a, lg = module.decode_greedy(model, ids.clone(), STEPS, eos_token_id=None,
                                             return_logits=True)
                b = module.decode_greedy(model, ids.clone(), STEPS, eos_token_id=None)
            finally:
                if orig_prefill is not None:
                    module._prefill = orig_prefill
                del backbone.forward
                del backbone.forward_orig
            results[impl.name] = (a.clone(), lg.clone(), b.clone())
    (sa, sl, sb), (ca, cl, cb) = results["seed"], results["candidate"]
    return {"tokens_equal": bool(torch.equal(sa, ca)) and bool(torch.equal(sb, cb)),
            "logits_equal": bool(torch.equal(sl, cl)),
            "max_abs_logit_diff": float((sl.float() - cl.float()).abs().max()),
            "input_length": ids.shape[1]}


def run_measure(args):
    session = str(uuid.uuid4())
    started = now_utc()
    sys.path.insert(0, str(QUANT_DIR))
    import protocol_common as pc  # noqa: E402
    import protocol_t2 as pt2  # noqa: E402

    seed = load_module(SEED_PATH, "qwen_prefill_seed")
    cand_path = Path(args.candidate).resolve()
    cand = load_module(cand_path, "qwen_prefill_candidate")
    torch, model, tokenizer = setup(seed)
    env = environment(torch, model)
    seed_i, cand_i = Impl("seed", seed, model), Impl("candidate", cand, model)
    impls = [seed_i, cand_i]
    for impl in impls:  # パック準備は計時の外
        with impl as module:
            module._int8_for(model)
    inputs, input_meta = build_inputs(tokenizer)
    timing = {}
    for length in LENGTHS:
        ids_gpu = torch.tensor([inputs[length]], device="cuda")
        pre = paired(torch, model, impls, ids_gpu, timed_prefill)
        ttft = paired(torch, model, impls, ids_gpu, timed_ttft)
        s_ev = [p["seed"][1] for p in pre]
        c_ev = [p["candidate"][1] for p in pre]
        timing[str(length)] = {
            "input_tokens": length, "input_ids_sha256": sha256_json(inputs[length]),
            "prefill_pairs": [{"order": p["order"], "seed_wall_s": p["seed"][0],
                               "seed_event_s": p["seed"][1], "candidate_wall_s": p["candidate"][0],
                               "candidate_event_s": p["candidate"][1]} for p in pre],
            "ttft_pairs": [{"order": p["order"], "seed_wall_s": p["seed"][0],
                            "candidate_wall_s": p["candidate"][0],
                            "seed_token": p["seed"][1], "candidate_token": p["candidate"][1]}
                           for p in ttft],
            "seed_median_event_s": median(s_ev), "candidate_median_event_s": median(c_ev),
            "reduction": 1 - median(c_ev) / median(s_ev),
        }
        print(f"L={length}: seed {median(s_ev)*1e3:.2f} ms cand {median(c_ev)*1e3:.2f} ms "
              f"reduction {timing[str(length)]['reduction']:.3f}", file=sys.stderr)
    t1 = pt2.load_t1()
    items, ref_meta = pt2.items_from_t1(torch, tokenizer, t1)
    hold_inputs = [it["input_ids"] for it in items]
    rep = {impl.name: replica(torch, model, impl, hold_inputs) for impl in impls}
    q = {impl.name: quality(torch, model, impl, items) for impl in impls}
    tf = seed_teacher_forced_check(torch, model, seed_i, items, pc)
    q["seed_teacher_forced_check"] = {
        "teacher_forced_ce": tf["ce"], "teacher_forced_per_prompt": tf["per_prompt"],
        "abs_ce_diff": abs(tf["ce"] - q["seed"]["ce"]),
        "positions_equal": [
            (a["first_scored_position"], a["last_scored_position"], a["scored_tokens"]) ==
            (b["first_scored_position"], b["last_scored_position"], b["scored_tokens"])
            for a, b in zip(tf["per_prompt"], q["seed"]["per_prompt"])],
    }
    sa = sum(x == y for a, b in zip(q["seed"]["argmax"], q["candidate"]["argmax"])
             for x, y in zip(a, b))
    q["candidate_vs_seed_argmax_agreement"] = sa / q["seed"]["token_count"]
    q["exp_ce_delta"] = math.exp(q["candidate"]["ce"] - q["seed"]["ce"])
    q["reference"] = ref_meta
    checks = boundary_checks(torch, model, impls, items, tokenizer)
    impl_json = {
        "kind": "prefill_measure",
        "session_id": session,
        "measured_started_utc": started,
        "measured_utc": now_utc(),
        "outcome": "measured",
        "seed_path": "task/qwen_quant/initial.py",
        "candidate_path": "task/qwen_prefill/initial.py",
        "seed_sha256": sha256_file(SEED_PATH),
        "candidate_sha256": sha256_file(cand_path),
        "profile_sha256": sha256_file(PROFILE_PATH) if PROFILE_PATH.exists() else None,
        "environment": env,
        "inputs": input_meta,
        "thresholds": THRESHOLDS,
        "timing": timing,
        "replica": rep,
        "quality": q,
        "checks": checks,
    }
    out = Path(args.out)
    if out.exists():
        old = json.loads(out.read_text(encoding="utf-8"))
        impl_json = {**{k: v for k, v in old.items() if k not in impl_json}, **impl_json}
    out.write_text(json.dumps(impl_json, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    print(f"wrote {out}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("profile")
    m = sub.add_parser("measure")
    m.add_argument("--out", default=str(IMPL_PATH))
    m.add_argument("--candidate", default=str(CANDIDATE_PATH))
    args = parser.parse_args()
    {"profile": run_profile, "measure": run_measure}[args.cmd](args)


if __name__ == "__main__":
    main()
