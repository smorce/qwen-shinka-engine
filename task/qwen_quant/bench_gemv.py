"""Qwen3.5 重み量子化スパイク：batch 1 融合 dequant＋GEMV のマイクロベンチと decode 推計。

使い方（task/qwen/.venv の Python で実行する）:
    python bench_gemv.py bench --scheme INT8 --out /abs/path/bench_int8.json

assemble() は公式評価の metrics.json/correct.json とベンチ JSON を読み、QUANT_SPIKE.json の
quality/speed エントリを組み立てる補助関数（推奨と理由は呼び出し側で付ける）。

bench は sys.prefix をこのディレクトリの .venv に設定してから initial.py（seed エンジン）を読み込む。
評価とベンチを同じ GPU で同時に実行しないこと。
"""

import argparse
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import sys

TASK_DIR = Path(__file__).resolve().parent

import triton  # noqa: E402
import triton.language as tl  # noqa: E402

# 代表形状（記載順が同距離時の優先順位になる）。
REPRESENTATIVES = (
    ("linear_attn", "in_proj_a"),
    ("linear_attn", "in_proj_qkv"),
    ("mlp", "down_proj"),
)
TARGETS = (
    ("linear_attn", ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")),
    ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
    ("mlp", ("gate_proj", "up_proj", "down_proj")),
)
WARMUP_REPLAYS = 3
WARMUP_MS = 300.0
TIMED_BATCHES = 10
MIN_CALLS_PER_GRAPH = 192
STEP_WARMUP_BATCHES = 2
STEP_TIMED_BATCHES = 10
CONFIGS = (
    # (BLOCK_N, BLOCK_K, num_warps)
    (4, 1024, 4), (8, 512, 4), (8, 1024, 4), (16, 256, 4), (16, 512, 4),
    (32, 128, 4), (32, 256, 4), (64, 128, 4), (16, 512, 8), (32, 256, 8),
)


def _setup():
    sys.prefix = str(TASK_DIR / ".venv")
    sys.path.insert(0, str(TASK_DIR))
    import initial  # noqa: E402

    return initial


@triton.jit
def fused_dequant_gemv(q, scale, x, y, N, K: tl.constexpr,
                       BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    valid = rows < N
    s = tl.load(scale + rows, mask=valid, other=1.0)
    acc = tl.zeros((BLOCK_N, BLOCK_K), tl.float32)
    for start in tl.static_range(0, K, BLOCK_K):
        cols = start + tl.arange(0, BLOCK_K)
        cmask = cols < K
        w = tl.load(q + rows[:, None] * K + cols[None, :],
                    mask=valid[:, None] & cmask[None, :], other=0)
        # 品質測定と同じく FP32 で逆スケーリングして BF16 に丸め、FP32 で積和する。
        w = (w.to(tl.float32) * s[:, None]).to(tl.bfloat16).to(tl.float32)
        h = tl.load(x + cols, mask=cmask, other=0.0).to(tl.float32)
        acc += w * h[None, :]
    tl.store(y + rows, tl.sum(acc, axis=1).to(tl.bfloat16), mask=valid)


def quantize(weight, scheme, torch):
    w = weight.float()
    amax = w.abs().amax(dim=1, keepdim=True)
    if scheme == "INT8":
        scale = torch.where(amax > 0, amax / 127, torch.ones_like(amax))
        q = torch.clamp(torch.round(w / scale), -127, 127).to(torch.int8)
    else:
        fmax = torch.finfo(torch.float8_e4m3fn).max
        scale = torch.where(amax > 0, amax / fmax, torch.ones_like(amax))
        q = torch.clamp(w / scale, -fmax, fmax).to(torch.float8_e4m3fn)
    restored = (q.float() * scale).to(torch.bfloat16)
    return q.contiguous(), scale.reshape(-1).contiguous(), restored


def time_graph(torch, body, calls):
    """body をグラフに捕捉し、replay を CUDA イベントで計時する（1呼び出しあたり ms）。"""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        body()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        body()
    # GPU クロックを定常状態にするため、回数と時間の両方でウォームアップする。
    warm = 0
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    while True:
        graph.replay()
        warm += 1
        end.record()
        end.synchronize()
        if warm >= WARMUP_REPLAYS and start.elapsed_time(end) >= WARMUP_MS:
            break
    raw = []
    for _ in range(TIMED_BATCHES):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        raw.append(start.elapsed_time(end))
    del graph
    per_call = [value / calls for value in raw]
    return {
        "calls_per_replay": calls,
        "warmup_replays": warm,
        "warmup_min_ms": WARMUP_MS,
        "batches": TIMED_BATCHES,
        "batch_ms_raw": raw,
        "per_call_ms_raw": per_call,
        "per_call_ms_median": median(per_call),
    }


def collect(model):
    """対象線形層を (形状) と (所有者.名前) で集める。1 decode step に各層を1回ずつ呼ぶ。"""
    by_name, by_shape = {}, {}
    for index, layer in enumerate(model.model.layers):
        for owner, names in TARGETS:
            module = getattr(layer, owner, None)
            if module is None:
                continue
            for name in names:
                linear = getattr(module, name, None)
                if linear is None:
                    continue
                shape = tuple(linear.weight.shape)
                by_name.setdefault(f"{owner}.{name}", []).append((index, linear.weight))
                by_shape.setdefault(shape, []).append((f"{owner}.{name}", index, linear.weight))
    return by_name, by_shape


def make_inputs(torch, weights, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return [
        torch.randn(1, w.shape[1], device="cuda", generator=generator).to(torch.bfloat16)
        for w in weights
    ]


def bench_bf16(torch, F, weights, xs):
    rounds = max(1, math.ceil(MIN_CALLS_PER_GRAPH / len(weights)))

    keep = []

    def body_pure():
        keep.clear()
        for _ in range(rounds):
            for w, x in zip(weights, xs):
                keep.append(F.linear(x, w))

    result = time_graph(torch, body_pure, rounds * len(weights))
    result["rounds"] = rounds
    result["weights_cycled"] = len(weights)
    return result


def bench_fused(torch, triton, kernel, packs, xs, config):
    block_n, block_k, warps = config
    outs = [torch.empty(q.shape[0], device="cuda", dtype=torch.bfloat16) for q, _, _ in packs]
    rounds = max(1, math.ceil(MIN_CALLS_PER_GRAPH / len(packs)))

    def launch(q, s, x, out):
        n, k = q.shape
        kernel[(triton.cdiv(n, block_n),)](q, s, x, out, n, k, block_n, block_k, num_warps=warps)

    def body():
        for _ in range(rounds):
            for (q, s, _), x, out in zip(packs, xs, outs):
                launch(q, s, x, out)

    return launch, outs, body, rounds


def compare(torch, F, launch, packs, xs):
    worst = {"max_abs_err": 0.0, "max_rel_err_vs_max": 0.0, "exact_fraction": 0.0,
             "max_abs_err_fp64_fused": 0.0, "max_abs_err_fp64_flinear": 0.0}
    exact, total = 0, 0
    for (q, s, restored), x in zip(packs, xs):
        out = torch.empty(q.shape[0], device="cuda", dtype=torch.bfloat16)
        launch(q, s, x, out)
        ref = F.linear(x, restored)[0]
        truth = (restored.double() @ x[0].double())
        diff = (out.float() - ref.float()).abs()
        worst["max_abs_err"] = max(worst["max_abs_err"], diff.max().item())
        worst["max_rel_err_vs_max"] = max(
            worst["max_rel_err_vs_max"], (diff.max() / ref.float().abs().max()).item())
        worst["max_abs_err_fp64_fused"] = max(
            worst["max_abs_err_fp64_fused"], (out.double() - truth).abs().max().item())
        worst["max_abs_err_fp64_flinear"] = max(
            worst["max_abs_err_fp64_flinear"], (ref.double() - truth).abs().max().item())
        exact += (out == ref).sum().item()
        total += out.numel()
    worst["exact_fraction"] = exact / total
    # 合格条件：F.linear（BF16 復元重み）との最大誤差が出力最大値の 1% 以下で、
    # FP64 真値に対する誤差が F.linear の誤差の 2 倍＋BF16 1ulp 相当以内。
    worst["passed"] = (
        worst["max_rel_err_vs_max"] <= 0.01
        and worst["max_abs_err_fp64_fused"] <= 2 * worst["max_abs_err_fp64_flinear"] + 1e-2
    )
    return worst


def step_baseline(initial, model, tokenizer, torch):
    """seed BF16 エンジンの定常 decode：prefill 後の CUDA Graph replay を計時する。"""
    holdout = json.loads((TASK_DIR / "prompts_holdout.json").read_text(encoding="utf-8"))
    prompt = holdout["prompts"][0]
    steps = holdout["max_new_tokens"]
    input_ids = tokenizer(prompt["text"], return_tensors="pt").input_ids.to("cuda")
    head = initial._head_for(model.lm_head.weight)
    state = initial._static_for(model, head)
    state.ensure_capacity(steps)  # capture（計時区間外）
    replays = steps - 1
    raw = []
    for batch in range(STEP_WARMUP_BATCHES + STEP_TIMED_BATCHES):
        out = state.backbone(input_ids=input_ids, past_key_values=None, use_cache=True)
        state.stage_prefill(out, input_ids.shape[1])  # prefill（計時区間外）
        del out
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(replays):
            state.graph.replay()
        end.record()
        end.synchronize()
        if batch >= STEP_WARMUP_BATCHES:
            raw.append(start.elapsed_time(end) / replays)
        # 最終コピー（history から結果への複製）は計時区間外で行う。
        _ = state.history[:steps].clone()
    torch.cuda.synchronize()
    return {
        "prompt_id": prompt["id"],
        "input_tokens": int(input_ids.shape[1]),
        "replays_per_batch": replays,
        "warmup_batches": STEP_WARMUP_BATCHES,
        "timed_batches": STEP_TIMED_BATCHES,
        "step_ms_raw": raw,
        "step_ms_median": median(raw),
        "excluded_from_timing": ["graph capture", "prefill + stage_prefill", "final history copy"],
        "reported_official_tok_s": 161.8,
        "reported_official_note": "既報の公式評価値（seed BF16 エンジン、ホールドアウト全件）。本計測とは別条件。",
    }


def run_bench(scheme, out_path):
    initial = _setup()
    torch = initial.torch
    import transformers
    from torch.nn import functional as F

    kernel = fused_dequant_gemv
    torch.backends.cuda.matmul.allow_tf32 = False
    model, tokenizer = initial.load_model_and_tokenizer()
    report = {"scheme": scheme}
    with torch.inference_mode():
        # 1) seed BF16 エンジンの定常 decode 基準（元の BF16 重みのまま）。
        report["baseline_step"] = step_baseline(initial, model, tokenizer, torch)
        torch.cuda.synchronize()

        by_name, by_shape = collect(model)
        # 2) 全形状の BF16 F.linear（元重み）1呼び出し時間 b_s。実層の重みを巡回する。
        inventory = []
        for shape, entries in by_shape.items():
            weights = [w for _, _, w in entries]
            xs = make_inputs(torch, weights, 1)
            timing = bench_bf16(torch, F, weights, xs)
            names = {}
            for name, _, _ in entries:
                names[name] = names.get(name, 0) + 1
            inventory.append({
                "shape": list(shape),
                "out_features": shape[0], "in_features": shape[1],
                "modules": names,
                "calls_per_step": len(entries),
                "bf16_call_ms": timing["per_call_ms_median"],
                "bf16_timing": timing,
            })
            torch.cuda.synchronize()

        # 3) 代表形状の融合 dequant＋GEMV。
        reps = []
        for owner, name in REPRESENTATIVES:
            key = f"{owner}.{name}"
            weights = [w for _, w in by_name[key]]
            shape = tuple(weights[0].shape)
            xs = make_inputs(torch, weights, 2)
            packs = [quantize(w, scheme, torch) for w in weights]
            bf16 = bench_bf16(torch, F, weights, xs)
            trials = []
            for config in CONFIGS:
                if config[1] > shape[1] * 2:
                    continue
                launch, outs, body, rounds = bench_fused(torch, triton, kernel, packs, xs, config)
                check = compare(torch, F, launch, packs, xs)
                trial = {"config": {"BLOCK_N": config[0], "BLOCK_K": config[1], "num_warps": config[2]},
                         "error": check}
                if check["passed"]:
                    timing = time_graph(torch, body, rounds * len(packs))
                    timing["rounds"] = rounds
                    trial["timing"] = timing
                trials.append(trial)
                torch.cuda.synchronize()
            timed = [t for t in trials if "timing" in t]
            best = min(timed, key=lambda t: t["timing"]["per_call_ms_median"]) if timed else None
            entry = {
                "module": key,
                "shape": list(shape),
                "weights_cycled": len(weights),
                "weight_cycling": f"{len(weights)} 層の実重みを層順に巡回し、グラフ内で複数周繰り返す",
                "bf16_flinear_original_weights": bf16,
                "fused_trials": trials,
                "selected_config": best["config"] if best else None,
                "fused_call_ms": best["timing"]["per_call_ms_median"] if best else None,
                "bf16_call_ms": bf16["per_call_ms_median"],
            }
            entry["ratio"] = (entry["fused_call_ms"] / entry["bf16_call_ms"]) if best else None
            entry["error_vs_flinear_restored_bf16"] = best["error"] if best else None
            reps.append(entry)
            del packs
            torch.cuda.empty_cache()

    for entry in reps:
        same = next(i for i in inventory if i["shape"] == entry["shape"])
        entry["inventory_bf16_call_ms"] = same["bf16_call_ms"]
        entry["bf16_consistency_rel_diff"] = entry["bf16_call_ms"] / same["bf16_call_ms"] - 1
    report["representative_shapes"] = reps
    report["projection"] = project(report["baseline_step"]["step_ms_median"], inventory, reps)
    report["shape_inventory"] = inventory
    props = torch.cuda.get_device_properties(0)
    report["conditions"] = {
        "gpu": props.name,
        "gpu_memory_gib": props.total_memory / 2**30,
        "l2_cache_mib": getattr(props, "L2_cache_size", 0) / 2**20,
        "torch": torch.__version__, "cuda": torch.version.cuda, "triton": triton.__version__,
        "transformers": transformers.__version__, "python": platform.python_version(),
        "model": initial.MODEL_ID, "revision": initial.MODEL_REVISION,
        "timing": "CUDA Graph に捕捉した呼び出し列の replay を CUDA イベントで計時し、呼び出し数で割る",
        "warmup_replays_min": WARMUP_REPLAYS, "warmup_min_ms": WARMUP_MS, "timed_batches": TIMED_BATCHES,
        "min_calls_per_graph": MIN_CALLS_PER_GRAPH,
        "inputs": "各層ごとに固定シードの N(0,1) 乱数を BF16 に丸めた [1, in_features] 活性化",
        "weight_cycling": "形状（または代表モジュール）に属する全層の実重みを層順に巡回。小さい形状は合計が L2 に収まるため、キャッシュの影響を受けうる",
        "tf32": False,
    }
    Path(out_path).write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                              encoding="utf-8")
    proj = report["projection"]
    print(json.dumps({"baseline_step_ms": proj["baseline_step_ms"],
                      "projected_step_ms": proj["projected_step_ms"],
                      "projected_tok_s": proj["projected_tok_s"],
                      "ratios": {r["module"]: r["ratio"] for r in reps}}, indent=2))


def project(t_bf16, inventory, reps):
    lines, total_delta, linear_sum = [], 0.0, 0.0
    usable = [r for r in reps if r["ratio"] is not None]
    for item in inventory:
        out_f, in_f = item["out_features"], item["in_features"]
        distances = [
            (abs(math.log2(out_f) - math.log2(r["shape"][0])) + abs(math.log2(in_f) - math.log2(r["shape"][1])), i)
            for i, r in enumerate(usable)
        ]
        dist, index = min(distances)  # 同距離なら記載順で先のもの
        rep = usable[index]
        n, b, r = item["calls_per_step"], item["bf16_call_ms"], rep["ratio"]
        delta = n * b * (r - 1)
        total_delta += delta
        linear_sum += n * b
        lines.append({
            "shape": item["shape"], "modules": item["modules"],
            "assigned_representative": rep["module"], "manhattan_log2_distance": dist,
            "extrapolated": dist > 0,
            "n_s": n, "b_s_ms": b, "r_s": r,
            "n_s_b_s_ms": n * b,
            "delta_ms": delta,
            "substitution": f"{n} * {b:.6f} * ({r:.4f} - 1) = {delta:.6f}",
        })
    t_est = t_bf16 + total_delta
    valid = t_est > 0 and linear_sum <= t_bf16
    reasons = []
    if t_est <= 0:
        reasons.append("T_est が正にならない")
    if linear_sum > t_bf16:
        reasons.append("独立計時した BF16 線形層の合計が実測ステップ時間を上回る")
    return {
        "formula": "T_est = T_BF16 + sum_s n_s * b_s * (r_s - 1); tok/s = 1000 / T_est",
        "baseline_step_ms": t_bf16,
        "baseline_tok_s": 1000 / t_bf16,
        "per_shape": lines,
        "sum_n_s_b_s_ms": linear_sum,
        "sum_delta_ms": total_delta,
        "t_est_ms": t_est,
        "projected_step_ms": t_est if valid else None,
        "projected_tok_s": (1000 / t_est) if valid else None,
        "change_rate_step": (t_est / t_bf16 - 1),
        "change_rate_tok_s": (t_bf16 / t_est - 1) if t_est > 0 else None,
        "valid": valid,
        "invalid_reasons": reasons,
        "caveats": [
            "未試作形状の r_s は log2 形状距離が最小の代表形状から外挿した値である",
            "マイクロベンチは線形層単体を連続実行しており、実 decode では他カーネルとの間で L2 の内容が入れ替わる。小さい形状（in_proj_a/b 等）は巡回しても全重みが L2 に収まり、キャッシュの影響を受ける",
            "融合カーネルは実エンジン（_StaticDecoder の CUDA Graph）に未統合であり、起動数・融合境界・グラフ内のスケジューリングの影響は推計に含まれない",
        ],
    }


def assemble(quality_args, speed_args, out_path=None):
    quality = {}
    for item in quality_args:
        scheme, directory = item.split("=", 1)
        directory = Path(directory)
        metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        correct = json.loads((directory / "correct.json").read_text(encoding="utf-8"))
        public = metrics["public"]
        ratio, match = public["ppl_ratio"], public["token_match_rate"]
        quality[scheme] = {
            "metrics": metrics,
            "correct": correct,
            "results_dir": str(directory),
            "relaxed_gate_passed": ratio is not None and ratio <= 1.03 and match >= 0.90,
            "strict_gate_passed": ratio is not None and ratio <= 1.01 and match >= 0.98,
            "ppl_ratio_null_due_to_nonfinite_candidate_ppl": ratio is None,
        }
    speed = {}
    for item in speed_args:
        scheme, path = item.split("=", 1)
        bench = json.loads(Path(path).read_text(encoding="utf-8"))
        proj = bench["projection"]
        speed[scheme] = {
            "representative_shapes": bench["representative_shapes"],
            "shape_inventory": bench["shape_inventory"],
            "baseline_step_ms": proj["baseline_step_ms"],
            "baseline_step_measurement": bench["baseline_step"],
            "projected_step_ms": proj["projected_step_ms"],
            "projected_tok_s": proj["projected_tok_s"],
            "projection": proj,
            "conditions": bench["conditions"],
            "raw_bench_file": str(path),
        }
    return quality, speed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    bench = sub.add_parser("bench")
    bench.add_argument("--scheme", choices=("INT8", "FP8"), required=True)
    bench.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "bench":
        run_bench(args.scheme, args.out.resolve())


if __name__ == "__main__":
    main()
