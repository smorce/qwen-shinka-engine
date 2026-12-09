"""T2: 誤差の局在化とライブラリ照合の実行入口。

使い方（メイン側 venv の Python と既存 HF キャッシュを読み取り利用する）:

  M=/home/smorce/agent-manager-projects/qwen-shinka-engine
  $M/task/qwen/.venv/bin/python -B task/qwen_quant/protocol_t2.py \
      --prefix /tmp/qwen_t2_prefix --hf-home $M/task/qwen/.venv/hf-home \
      --torchao-path /tmp/t2_torchao_pkgs

torchao は元の venv を変えずに一時ディレクトリへ導入したもの（uv pip install --target）を
--torchao-path で sys.path の末尾に足して読み込む。
結果は QUANT_PROTOCOL.json に task="T2" の要素として追記する（T1 の要素は変更しない）。
"""

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import protocol_common as pc  # noqa: E402
import protocol_recurrence as pr  # noqa: E402

TASK = "T2"
LENGTHS = (1, 16, 64, 128, 256, 512, 1024, 2048)
EXCL_ORDER = ("all", "attention", "deltanet")  # 同値時の優先順
CLASSES = {"ffn": ("ffn",), "attention": ("attention",), "deltanet": ("deltanet",),
           "all": ("attention", "ffn", "deltanet")}
GATE_LOG = math.log(pc.MAX_DEGRADATION_RATIO)
JUMP_MIN_REL = 0.01
JUMP_FACTOR = 2.0
NULL_LAYER = "not localized in this condition (layer localization is recorded in layers/int8/*)"
SPEED_METHOD = ("teacher-forced scoring of all holdout prompts (one forward each, 256 scored "
                "tokens); torch.cuda.synchronize before/after; 1 warm-up + 3 timed runs; "
                "tokens/s = 256 / wall time; median of the 3; peak = torch.cuda."
                "max_memory_allocated after reset_peak_memory_stats, over the 3 timed runs")


# ---------------------------------------------------------------- 共通
def load_t1():
    data = json.loads(pc.PROTOCOL_PATH.read_text(encoding="utf-8"))
    return {r["test_id"]: r for r in data if r.get("task") == "T1"}


def items_from_t1(torch, tokenizer, t1):
    """T1 の固定参照（control/bf16 に保存したトークン列）から採点入力を組み立てる。"""
    ref = t1["control/bf16"]["measurements"]["reference"]
    holdout = pc.load_holdout()
    items = []
    for prompt, ref_ids in zip(holdout["prompts"], ref["reference_ids"]):
        ids = tokenizer(prompt["text"], return_tensors="pt").input_ids.to("cuda")
        items.append({"id": prompt["id"], "input_ids": ids,
                      "ref_ids": torch.tensor([ref_ids], device="cuda")})
    in_hash = pc.sha256_json([it["input_ids"][0].tolist() for it in items])
    ref_hash = pc.sha256_json(ref["reference_ids"])
    if in_hash != t1["control/bf16"]["measurements"]["input_ids_sha256"]:
        raise RuntimeError("Tokenized holdout inputs differ from the T1 control")
    if ref_hash != ref["reference_ids_sha256"]:
        raise RuntimeError("Stored T1 reference ids do not match their hash")
    return items, {"input_ids_sha256": in_hash, "reference_ids_sha256": ref_hash,
                   "holdout_file_sha256": pc.sha256_file(pc.HOLDOUT_PATH),
                   "input_lengths": [it["input_ids"].shape[1] for it in items]}


def timed(torch, fn, runs=3):
    """CUDA 同期付きで fn（採点）を計測する。ウォームアップ1回＋計測3回。"""
    fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times, results = [], []
    for _ in range(runs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        results.append(res)
    peak = torch.cuda.max_memory_allocated() / 2 ** 20
    tokens = results[-1]["token_count"]
    tps = [tokens / t for t in times]
    speed = {"method": SPEED_METHOD, "scored_tokens": tokens, "wall_s": times,
             "tokens_per_s_runs": tps, "median_scored_tokens_per_s": statistics.median(tps),
             "runs_identical_ce": len({r["ce"] for r in results}) == 1}
    memory = {"peak_allocated_mib": peak, "scope": "same timed scope as speed"}
    return results[-1], speed, memory


def class_targets_desc(classes):
    return [f"{pc.CLASS_TARGETS[c][0]}.{{{','.join(pc.CLASS_TARGETS[c][1])}}}.weight"
            for c in classes]


def quality_meas(result, control_ce, control_id, ref_meta, env, applied, **extra):
    m = {
        "kind": "quality",
        "ce": result["ce"], "control_ce": control_ce, "control_test_id": control_id,
        "nll_sum": result["nll_sum"], "token_count": result["token_count"],
        "teacher_forced_argmax_agreement": result["argmax_agreement"],
        "per_prompt": result["per_prompt"],
        "reference_ids_sha256": ref_meta["reference_ids_sha256"],
        "input_ids_sha256": ref_meta["input_ids_sha256"],
        "holdout_file_sha256": ref_meta["holdout_file_sha256"],
        "scoring": "T1 scoring (protocol_common.teacher_forced): one forward over "
                   "input+ref[:-1], logits at P-1..P+62 score the 64 T1 reference tokens",
        "applied_names": sorted(applied), "applied_count": len(applied),
        "environment": env,
    }
    m.update(extra)
    return m


def q_record(test_id, meas, *, scheme, targets, exclusions, compute, scaling, hypothesis,
             speed=None, memory=None, verdict=None, first_layer=None, null_reasons=None):
    q = pc.quality_numbers(meas["ce"], meas["control_ce"])
    nr = {"first_anomalous_layer": NULL_LAYER,
          "speed": "not timed for this record", "memory": "not timed for this record"}
    nr.update(null_reasons or {})
    return pc.record(
        TASK, test_id, scheme=scheme, targets=targets, exclusions=exclusions,
        compute_precision=compute, scaling_method=scaling,
        teacher_forced_ppl=q["teacher_forced_ppl"], degradation_ratio=q["degradation_ratio"],
        ce_increase=q["ce_increase"], memory=memory, speed=speed,
        first_anomalous_layer=first_layer, hypothesis=hypothesis, measurements=meas,
        verdict=verdict or q["verdict"], null_reasons=nr)


def apply_class(torch, module, model, snap, classes, fmt):
    pc.restore(torch, model, snap)
    names = pc.class_target_names(model, classes)
    applied = pc.apply_quant(torch, module, model, names, fmt)
    ex = pc.exclusion_check(torch, model, snap, applied)
    ok = sorted(applied) == names and ex["unchanged_parameters_identical"] \
        and not ex["applied_but_unchanged"]
    return applied, names, ex, ok


# ---------------------------------------------------------------- 0. 参照・対照の再確認
def run_control(torch, model, tokenizer, snap, t1, items, ref_meta):
    pc.restore(torch, model, snap)
    _, regen = pc.build_reference(torch, model, tokenizer)
    res, speed, mem = timed(torch, lambda: pc.teacher_forced(torch, model, items))
    t1c = t1["control/bf16"]["measurements"]
    info = {
        "regenerated_reference_ids_sha256": regen["reference_ids_sha256"],
        "regenerated_matches_t1": regen["reference_ids_sha256"] == ref_meta["reference_ids_sha256"],
        "t2_control_ce": res["ce"], "t1_control_ce": t1c["ce"],
        "t2_control_equals_t1": res["ce"] == t1c["ce"] and res["nll_sum"] == t1c["nll_sum"],
    }
    if not info["t2_control_equals_t1"]:
        raise RuntimeError(f"T2 BF16 control does not reproduce T1: {info}")
    return res, speed, mem, info


# ---------------------------------------------------------------- (d) FP8
def run_fp8(torch, module, model, snap, items, ref_meta, env, ctrl_ce, control_info):
    records = []
    for cls in ("ffn", "attention", "deltanet", "all"):
        classes = CLASSES[cls]
        applied, names, ex, ok = apply_class(torch, module, model, snap, classes, "fp8-e4m3fn")
        dtypes = sorted({str(p.dtype) for n, p in model.named_parameters() if n in set(applied)})
        res, speed, mem = timed(torch, lambda: pc.teacher_forced(torch, model, items))
        meas = quality_meas(
            res, ctrl_ce, "T1:control/bf16", ref_meta, env, applied,
            apply_path="candidate_quant._quant_dequant(scheme='FP8') on explicit target list, "
                       "applied to the original BF16 weights after a full restore",
            expected_names_match=sorted(applied) == names, expected_count=len(names),
            exclusion_check=ex, applied_weight_dtypes_after_restore=dtypes,
            dequantized_then_bf16_compute=True, control_rerun=control_info)
        records.append(q_record(
            f"fp8/excl/{cls}", meas, scheme="FP8 E4M3FN symmetric (weight-only, fake-quant)",
            targets=class_targets_desc(classes), exclusions=pc.EXCLUSIONS,
            compute="weights quantized to FP8 E4M3FN codes and dequantized (FP32 multiply) back "
                    "to BF16; all model compute in BF16 (TF32 off); no FP8 kernels are used",
            scaling="per-output-channel symmetric absmax, scale=max|w|/448 (FP32), zero row scale=1",
            hypothesis=f"FP8 E4M3FN on {cls} with T1 exclusions keeps degradation within 1.03",
            speed=speed, memory=mem, verdict=None if ok else "fail"))
    pc.restore(torch, model, snap)
    return records


# ---------------------------------------------------------------- (e) 再帰精度 2x2
def _trace_chunk_ops(torch, model, items, mode):
    """チャンク再帰関数の内部演算の出力 dtype を TorchFunctionMode で観測する（1 層・1 件）。"""
    from torch.overrides import TorchFunctionMode

    layer = next(lyr.linear_attn for lyr in model.model.layers
                 if lyr.layer_type == "linear_attention")
    seen = {}
    orig = layer.chunk_gated_delta_rule

    class Mode(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            name = getattr(func, "__name__", str(func))
            if isinstance(out, torch.Tensor) and name in (
                    "exp", "cumsum", "matmul", "__matmul__", "mul", "__mul__", "sub", "__sub__",
                    "add", "__add__", "to", "sum", "rsqrt"):
                seen.setdefault(name, set()).add(str(out.dtype))
            return out

    def wrapped(*a, **k):
        with Mode():
            return orig(*a, **k)

    layer.chunk_gated_delta_rule = wrapped
    try:
        with pr.recurrence_precision(torch, model, mode), torch.inference_mode():
            it = items[0]
            model(input_ids=torch.cat([it["input_ids"], it["ref_ids"][:, :-1]], dim=1))
    finally:
        layer.chunk_gated_delta_rule = orig
    return {k: sorted(v) for k, v in sorted(seen.items())}


def _logits_all(torch, model, items):
    outs = []
    with torch.inference_mode():
        for it in items:
            full = torch.cat([it["input_ids"], it["ref_ids"][:, :-1]], dim=1)
            outs.append(model(input_ids=full).logits[0].float())
    return outs


def run_recurrence(torch, module, model, snap, items, ref_meta, env, t1):
    backend = pr.backend_info(model)
    # 通常バックエンドと代替経路 BF16 の差（無量子化）
    pc.restore(torch, model, snap)
    native = _logits_all(torch, model, items)
    native_res = pc.teacher_forced(torch, model, items)
    with pr.recurrence_precision(torch, model, "bf16"):
        alt = _logits_all(torch, model, items)
    diffs = [float((a - b).abs().max()) for a, b in zip(native, alt)]
    backend_diff = {
        "native_ce": native_res["ce"],
        "logits_bitwise_equal": all(torch.equal(a, b) for a, b in zip(native, alt)),
        "logits_max_abs_diff_per_prompt": diffs,
    }
    del native, alt
    conds = {}
    for prec in ("bf16", "fp32"):
        for quant in ("unquantized", "int8"):
            pc.restore(torch, model, snap)
            if quant == "int8":
                applied, names, ex, ok = apply_class(torch, module, model, snap, ("deltanet",), "int8")
            else:
                applied, names, ex, ok = [], [], pc.exclusion_check(torch, model, snap, []), True
            obs = {}
            with pr.recurrence_precision(torch, model, prec, observe=obs):
                res, speed, mem = timed(torch, lambda: pc.teacher_forced(torch, model, items))
                if quant == "unquantized" and prec == "bf16":
                    alt_res = res
            chunk_ops = _trace_chunk_ops(torch, model, items, prec)
            conds[(prec, quant)] = dict(res=res, speed=speed, mem=mem, applied=applied,
                                        names=names, ex=ex, ok=ok, obs=obs, chunk_ops=chunk_ops)
    pc.restore(torch, model, snap)
    backend_diff["alternate_bf16_ce"] = alt_res["ce"]
    backend_diff["ce_alternate_minus_native"] = alt_res["ce"] - native_res["ce"]
    ce = {k: v["res"]["ce"] for k, v in conds.items()}
    contrasts = {
        "precision_diff_unquantized": ce[("fp32", "unquantized")] - ce[("bf16", "unquantized")],
        "precision_diff_int8": ce[("fp32", "int8")] - ce[("bf16", "int8")],
        "quant_diff_bf16": ce[("bf16", "int8")] - ce[("bf16", "unquantized")],
        "quant_diff_fp32": ce[("fp32", "int8")] - ce[("fp32", "unquantized")],
    }
    contrasts["interaction_quant_diff_fp32_minus_bf16"] = (
        contrasts["quant_diff_fp32"] - contrasts["quant_diff_bf16"])
    contrasts["definition"] = ("all values are CE differences (nats/token) on the fixed T1 "
                               "reference; interaction = quant_diff_fp32 - quant_diff_bf16")
    contrasts["ce"] = {f"{p}/{q}": v for (p, q), v in ce.items()}
    ctrl_ce = ce[("bf16", "unquantized")]
    records = []
    for (prec, quant), c in conds.items():
        pair_ctrl = ce[(prec, "unquantized")]
        meas = quality_meas(
            c["res"], ctrl_ce, "T2:recurrence/bf16/unquantized", ref_meta, env, c["applied"],
            precision_mode=prec, quantization=quant,
            expected_names_match=sorted(c["applied"]) == c["names"] if quant == "int8" else True,
            expected_count=len(c["names"]), exclusion_check=c["ex"],
            int8_target_matches_t1_deltanet=(sorted(c["applied"]) == sorted(
                t1["int8/excl/deltanet"]["measurements"]["applied_names"])) if quant == "int8" else None,
            observed_dtypes=c["obs"], forced_fp32_points=list(pr.FORCED_FP32) if prec == "fp32" else [],
            chunk_rule_internal_op_dtypes=c["chunk_ops"], backend=backend,
            backend_difference=backend_diff, contrasts=contrasts,
            pair_comparison={"pair_control_test_id": f"recurrence/{prec}/unquantized",
                             "pair_control_ce": pair_ctrl, "pair_ce_increase": c["res"]["ce"] - pair_ctrl,
                             "pair_degradation_ratio": math.exp(c["res"]["ce"] - pair_ctrl)},
            unchanged_in_both_modes="input ids, T1 reference, projection weights (BF16 or the same "
                                    "INT8-dequantized BF16), conv1d (BF16), q/k l2norm (BF16), "
                                    "default position ids, no padding mask, fresh cache "
                                    "(prefill path, no previous state), chunk_size=64")
        records.append(q_record(
            f"recurrence/{prec}/{quant}", meas,
            scheme="BF16 (unquantized)" if quant == "unquantized" else "INT8 symmetric (T1 deltanet set)",
            targets=[] if quant == "unquantized" else class_targets_desc(("deltanet",)),
            exclusions=[] if quant == "unquantized" else pc.EXCLUSIONS,
            compute=("BF16 model; GatedDeltaNet via the alternate path with normal precision "
                     "(beta sigmoid BF16, recurrence output rounded to BF16 before the gate)"
                     if prec == "bf16" else
                     "BF16 model; in GatedDeltaNet the beta sigmoid, softplus, A exp, decay, "
                     "recurrence state/update/output and the output gate (norm, weight, silu, "
                     "product) forced to FP32; out_proj input cast to BF16"),
            scaling="none" if quant == "unquantized" else
            "per-output-channel symmetric absmax, scale=max|w|/127, zero row scale=1",
            hypothesis=f"{prec} recurrence with {quant} weights keeps degradation within 1.03 of "
                       "the BF16 unquantized run on the same alternate path",
            speed=c["speed"], memory=c["mem"], verdict=None if c["ok"] else "fail"))
    return records


# ---------------------------------------------------------------- (f) 長さ
def select_best(t1):
    ces = {c: t1[f"int8/excl/{c}"]["measurements"]["ce"] for c in ("deltanet", "attention", "all")}
    low = min(ces.values())
    best = next(c for c in EXCL_ORDER if ces[c] == low)
    return best, ces


def select_worst(t1):
    cands = {tid: r["ce_increase"] for tid, r in t1.items()
             if r["measurements"].get("kind") == "quality" and not tid.startswith("control/")}
    worst = max(cands, key=lambda k: cands[k])
    return worst, cands


def build_length_contexts(tokenizer, length):
    holdout = pc.load_holdout()
    toks = [tokenizer(p["text"]).input_ids for p in holdout["prompts"]]
    n = len(toks)
    out = []
    for i in range(n):
        seq = list(toks[i])
        j = i
        while len(seq) < length:
            j = (j - 1) % n  # 対象の直前に巡回順の前のプロンプトを積む（対象 i の前は i-1, i-2, ...）
            if j == i:
                continue
            seq = list(toks[j]) + seq
        out.append(seq[-length:])
    return out


def _capture_layers(torch, model, positions_slice):
    caps = {}
    hooks = []
    for idx, layer in enumerate(model.model.layers):
        def hook(mod, args, out, idx=idx):
            h = out[0] if isinstance(out, tuple) else out
            caps[idx] = h[0, positions_slice].float().clone()
        hooks.append(layer.register_forward_hook(hook))
    return caps, hooks


def _length_run(torch, model, contexts, items):
    """各プロンプトで文脈＋参照[:-1] を流し、最後 64 位置の logits と層出力を返す。"""
    outs = []
    with torch.inference_mode():
        for ctx, it in zip(contexts, items):
            ctx_t = torch.tensor([ctx], device="cuda")
            ref = it["ref_ids"]
            full = torch.cat([ctx_t, ref[:, :-1]], dim=1)
            n = ref.shape[1]
            caps, hooks = _capture_layers(torch, model, slice(-n, None))
            try:
                logits = model(input_ids=full, logits_to_keep=n).logits[0].float()
            finally:
                for h in hooks:
                    h.remove()
            lp = logits.log_softmax(-1)
            nll = -lp.gather(-1, ref[0].unsqueeze(-1)).squeeze(-1).double()
            outs.append({"logits": logits, "nll": nll, "layers": caps, "full_len": full.shape[1],
                         "first_scored_position": full.shape[1] - n,
                         "full_sha256": pc.sha256_json(full[0].tolist())})
    return outs


def _cos_rows(a, b):
    a, b = a.double(), b.double()
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1))


def run_lengths(torch, module, model, tokenizer, snap, items, ref_meta, env, t1):
    best, ces = select_best(t1)
    classes = CLASSES[best]
    records = []
    for L in LENGTHS:
        contexts = build_length_contexts(tokenizer, L)
        pc.restore(torch, model, snap)
        base = _length_run(torch, model, contexts, items)
        applied, names, ex, ok = apply_class(torch, module, model, snap, classes, "int8")
        quant = _length_run(torch, model, contexts, items)
        pc.restore(torch, model, snap)
        per_prompt, pos_cos, first_ce, first_cos = [], [], [], []
        layer_rel_all = [[0.0, 0.0] for _ in model.model.layers]
        layer_rel_first = [[0.0, 0.0] for _ in model.model.layers]
        bf_nll = q_nll = 0.0
        count = 0
        for it, b, q in zip(items, base, quant):
            cos = _cos_rows(b["logits"], q["logits"])
            pos_cos.append(cos)
            bs, qs = float(b["nll"].sum()), float(q["nll"].sum())
            bf_nll += bs
            q_nll += qs
            count += int(b["nll"].numel())
            first_ce.append(float(q["nll"][0] - b["nll"][0]))
            first_cos.append(float(cos[0]))
            for li in range(len(layer_rel_all)):
                hb, hq = b["layers"][li].double(), q["layers"][li].double()
                layer_rel_all[li][0] += float((hq - hb).pow(2).sum())
                layer_rel_all[li][1] += float(hb.pow(2).sum())
                layer_rel_first[li][0] += float((hq[0] - hb[0]).pow(2).sum())
                layer_rel_first[li][1] += float(hb[0].pow(2).sum())
            per_prompt.append({
                "id": it["id"], "context_length": L, "input_length": L,
                "first_scored_position": b["first_scored_position"],
                "tokens_before_first_scored_token": b["first_scored_position"] + 1,
                "last_scored_position": b["full_len"] - 1, "scored_tokens": int(b["nll"].numel()),
                "bf16_nll_sum": bs, "int8_nll_sum": qs, "nll_sum": qs,
                "mean_logit_cosine": float(cos.mean()),
                "first_prediction_ce_diff": first_ce[-1], "first_prediction_cosine": first_cos[-1],
                "input_sha256_bf16": b["full_sha256"], "input_sha256_int8": q["full_sha256"],
            })
        cos_mat = torch.stack(pos_cos)  # [prompts, 64]
        bf_ce, q_ce = bf_nll / count, q_nll / count
        layer_types = list(model.config.layer_types)
        rel_all = [math.sqrt(a / b) if b > 0 else None for a, b in layer_rel_all]
        rel_first = [math.sqrt(a / b) if b > 0 else None for a, b in layer_rel_first]
        meas = {
            "kind": "length", "selected_condition": f"int8/excl/{best}",
            "selection": {"rule": "minimum T1 CE among int8/excl/{all,attention,deltanet}; ties "
                                  "resolved all > attention > deltanet", "t1_ce": ces},
            "context_length": L,
            "context_construction": "holdout prompts tokenized in file order; for target i the "
                                    "other prompts are prepended in cyclic order (i-1, i-2, ...) "
                                    "and the target prompt is last; the last L tokens are kept",
            "ce": q_ce, "control_ce": bf_ce, "control_test_id": f"BF16 at context length {L}",
            "nll_sum": q_nll, "bf16_nll_sum": bf_nll, "token_count": count,
            "per_prompt": per_prompt,
            "mean_logit_cosine": float(cos_mat.mean()),
            "logit_cosine_by_scored_position": [float(x) for x in cos_mat.mean(0)],
            "first_prediction_ce_diff_mean": sum(first_ce) / len(first_ce),
            "first_prediction_cosine_mean": sum(first_cos) / len(first_cos),
            "layer_types": layer_types,
            "layer_output_rel_l2_scored_positions": rel_all,
            "layer_output_rel_l2_first_prediction": rel_first,
            "reference_ids_sha256": ref_meta["reference_ids_sha256"],
            "holdout_file_sha256": ref_meta["holdout_file_sha256"],
            "inputs_identical_bf16_int8": all(
                p["input_sha256_bf16"] == p["input_sha256_int8"] for p in per_prompt),
            "positions_and_mask": "same input tensor for BF16 and INT8; default position ids "
                                  "0..L+62; no attention mask (all tokens valid); fresh cache",
            "logits": "logits_to_keep=64 (scored positions only), FP32 log_softmax; cosine over "
                      "the full 248320-token vocabulary in FP64",
            "applied_names": sorted(applied), "applied_count": len(applied),
            "expected_names_match": sorted(applied) == names, "exclusion_check": ex,
            "environment": env,
        }
        records.append(q_record(
            f"length/int8/{L}", meas, scheme="INT8 symmetric", targets=class_targets_desc(classes),
            exclusions=pc.EXCLUSIONS,
            compute="BF16 model compute (TF32 off); INT8 weights dequantized FP32 -> BF16",
            scaling="per-output-channel symmetric absmax, scale=max|w|/127, zero row scale=1",
            hypothesis=f"With {L} context tokens the INT8 {best} condition stays within 1.03 of "
                       "BF16 at the same length",
            verdict=None if ok else "fail",
            null_reasons={"speed": "length sweep is not a timed comparison",
                          "memory": "length sweep is not a timed comparison"}))
        print(f"length {L}: bf16 {bf_ce:.6f} int8 {q_ce:.6f} cos {float(cos_mat.mean()):.6f}",
              file=sys.stderr)
        del base, quant
        torch.cuda.empty_cache()
    return records


# ---------------------------------------------------------------- (g) 層
def _layer_pass(torch, model, items, replace=None):
    """各層の入力・出力を全位置で記録する。replace={層番号: 入力リスト} で入力を差し替える。"""
    ins = [dict() for _ in items]
    outs = [dict() for _ in items]
    with torch.inference_mode():
        for k, it in enumerate(items):
            hooks = []
            for idx, layer in enumerate(model.model.layers):
                def pre(mod, args, kwargs, idx=idx, k=k):
                    if replace is not None and idx in replace:
                        args = (replace[idx][k].unsqueeze(0).to(args[0].dtype),) + tuple(args[1:])
                    ins[k][idx] = args[0][0].clone()
                    return args, kwargs

                def post(mod, args, out, idx=idx, k=k):
                    h = out[0] if isinstance(out, tuple) else out
                    outs[k][idx] = h[0].clone()
                hooks.append(layer.register_forward_pre_hook(pre, with_kwargs=True))
                hooks.append(layer.register_forward_hook(post))
            try:
                full = torch.cat([it["input_ids"], it["ref_ids"][:, :-1]], dim=1)
                model(input_ids=full)
            finally:
                for h in hooks:
                    h.remove()
    return ins, outs


def _compare(torch, ref_outs, outs, idx):
    num = den = 0.0
    pos_rel, pos_cos = [], []
    for r, o in zip(ref_outs, outs):
        a, b = r[idx].double(), o[idx].double()
        num += float((b - a).pow(2).sum())
        den += float(a.pow(2).sum())
        pr_ = ((b - a).norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-30))
        pos_rel.append(pr_)
        pos_cos.append(_cos_rows(a, b))
    rel = torch.cat(pos_rel)
    cos = torch.cat(pos_cos)
    q = torch.quantile(rel.float(), torch.tensor([0.5, 0.9, 0.99], device=rel.device)).tolist()
    p0 = torch.stack([x[0] for x in pos_rel])
    buckets = {}
    for lo, hi in ((1, 16), (16, 64), (64, 128), (128, 192), (192, 10 ** 9)):
        vals = [x[lo:hi] for x in pos_rel if x.shape[0] > lo]
        if vals:
            buckets[f"{lo}-{min(hi, 10**4) - 1}"] = float(torch.cat(vals).mean())
    return {
        "rel_l2": math.sqrt(num / den) if den > 0 else None,
        "mean_position_cosine": float(cos.mean()), "min_position_cosine": float(cos.min()),
        "position_rel_l2": {"p50": q[0], "p90": q[1], "p99": q[2], "max": float(rel.max()),
                            "position_0_mean": float(p0.mean()),
                            "bucket_mean_by_position": buckets},
    }


def find_jump(rels, noise):
    prev = 0.0  # 埋め込みは除外対象で BF16 と同一なので、層0の直前の誤差は 0
    for i, r in enumerate(rels):
        if r > noise[i] and r >= JUMP_MIN_REL and r >= JUMP_FACTOR * prev:
            return i
        prev = r
    return None


def run_layers(torch, module, model, snap, items, env, t1):
    best, _ = select_best(t1)
    worst, worst_cands = select_worst(t1)
    conds = [("layers/int8/best", f"int8/excl/{best}")]
    if worst != f"int8/excl/{best}":
        conds.append(("layers/int8/worst", worst))
    pc.restore(torch, model, snap)
    ref_in, ref_out = _layer_pass(torch, model, items)
    _, rep_out = _layer_pass(torch, model, items)
    n_layers = len(model.model.layers)
    noise = [_compare(torch, ref_out, rep_out, i)["rel_l2"] for i in range(n_layers)]
    del rep_out
    types_ = list(model.config.layer_types)
    records = []
    for test_id, cond in conds:
        rec_t1 = t1[cond]
        parts = cond.split("/")
        if parts[0] not in ("int8",) or parts[1] != "excl":
            raise RuntimeError(f"Unsupported layer condition {cond}")
        classes = CLASSES[parts[2]]
        applied, names, ex, ok = apply_class(torch, module, model, snap, classes, "int8")
        _, q_out = _layer_pass(torch, model, items)
        layers = []
        for i in range(n_layers):
            c = _compare(torch, ref_out, q_out, i)
            c.update({"layer": i, "layer_type": types_[i], "bf16_rerun_rel_l2": noise[i]})
            layers.append(c)
        rels = [x["rel_l2"] for x in layers]
        jump = find_jump(rels, noise)
        incs = [rels[i] - (rels[i - 1] if i else 0.0) for i in range(n_layers)]
        max_inc = max(range(n_layers), key=lambda i: incs[i])
        target = jump if jump is not None else max_inc
        probe = [i for i in (target - 1, target, target + 1) if 0 <= i < n_layers]
        reinput = []
        for i in probe:
            _, ri_out = _layer_pass(torch, model, items, replace={i: [x[i] for x in ref_in]})
            c = _compare(torch, ref_out, ri_out, i)
            normal = layers[i]["rel_l2"]
            reinput.append({
                "layer": i, "layer_type": types_[i], "normal_input_rel_l2": normal,
                "reference_reinput_rel_l2": c["rel_l2"],
                "reinput_mean_position_cosine": c["mean_position_cosine"],
                "new_error_fraction": c["rel_l2"] / normal if normal else None,
                "propagated_rel_l2_estimate": max(normal - c["rel_l2"], 0.0),
                "bf16_rerun_rel_l2": noise[i],
            })
            del ri_out
        tgt = next(r for r in reinput if r["layer"] == target)
        supported = (jump is not None and tgt["reference_reinput_rel_l2"] > noise[target]
                     and tgt["reference_reinput_rel_l2"] >= 0.5 * tgt["normal_input_rel_l2"])
        pc.restore(torch, model, snap)
        meas = {
            "kind": "layers", "condition": cond, "condition_t1_ce_increase": rec_t1["ce_increase"],
            "selection": {"best_rule": "minimum T1 CE among int8/excl/{all,attention,deltanet}, "
                                       "ties all > attention > deltanet",
                          "worst_rule": "largest ce_increase among T1 non-control quality records",
                          "worst_candidates": worst_cands},
            "input": "T1 teacher-forced inputs (prompt + T1 reference[:-1]) for all holdout "
                     "prompts, all positions",
            "definitions": {
                "rel_l2": "||H_int8 - H_bf16|| / ||H_bf16|| over all positions and prompts (FP64)",
                "first_jump": "first layer whose rel_l2 exceeds the BF16 rerun rel_l2, is >= 0.01 "
                              "and >= 2x the previous layer (layer 0 compares with 0: embeddings "
                              "are excluded and identical)",
                "reinput": "INT8 model, the probed layer's input replaced by the BF16 reference "
                           "input of that layer (same residual stream input; position embeddings, "
                           "mask and fresh cache come from the same forward); output compared "
                           "with the BF16 output of that layer",
                "supported": "first_jump exists, its reinput rel_l2 exceeds BF16 noise and is "
                             ">= 0.5x its normal-input rel_l2 (error generated in that layer)",
            },
            "bf16_rerun_rel_l2": noise, "layers": layers,
            "first_jump_layer": jump, "max_increase_layer": max_inc,
            "rel_l2_increase_by_layer": incs, "probed_layer": target, "reinput": reinput,
            "jump_supported_by_reinput": supported,
            "applied_names": sorted(applied), "applied_count": len(applied),
            "expected_names_match": sorted(applied) == names, "exclusion_check": ex,
            "environment": env,
        }
        records.append(pc.record(
            TASK, test_id, scheme="INT8 symmetric", targets=class_targets_desc(classes),
            exclusions=pc.EXCLUSIONS,
            compute_precision="BF16 model compute (TF32 off); INT8 weights dequantized FP32 -> BF16",
            scaling_method="per-output-channel symmetric absmax, scale=max|w|/127",
            teacher_forced_ppl=None, degradation_ratio=None, ce_increase=None,
            memory=None, speed=None, first_anomalous_layer=target if supported else None,
            hypothesis=f"A single decoder layer generates a jump in hidden-state error under {cond}",
            measurements=meas,
            verdict="pass" if ok else "fail",
            null_reasons={
                "teacher_forced_ppl": f"layer comparison; quality is in T1:{cond}",
                "degradation_ratio": f"layer comparison; quality is in T1:{cond}",
                "ce_increase": f"layer comparison; quality is in T1:{cond}",
                "memory": "layer comparison is not timed", "speed": "layer comparison is not timed",
                "first_anomalous_layer": "no layer met the jump definition with re-input support",
            }))
        print(f"{test_id} ({cond}): jump={jump} max_inc={max_inc} supported={supported}",
              file=sys.stderr)
    return records


# ---------------------------------------------------------------- (h) ライブラリ
def library_target(t1):
    fails = {tid: r["ce_increase"] for tid, r in t1.items()
             if r["measurements"].get("kind") == "quality" and not tid.startswith("control/")
             and r["verdict"] == "fail"}
    if fails:
        return max(fails, key=lambda k: fails[k]), "largest CE increase among failing T1 conditions"
    return "int8/excl/all", "all T1 quality conditions pass the gate, so all"


def _dispatch_ops(torch, fn):
    from torch.utils._python_dispatch import TorchDispatchMode

    ops = []

    class Mode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            dts = [str(a.dtype) for a in args if isinstance(a, torch.Tensor)]
            od = str(out.dtype) if isinstance(out, torch.Tensor) else None
            ops.append({"op": str(func), "input_dtypes": dts, "output_dtype": od})
            return out

    with Mode():
        fn()
    return ops


def run_library(torch, module, model, snap, items, ref_meta, env, t1, ctrl, torchao_path):
    target_id, target_rule = library_target(t1)
    cls = target_id.split("/")[-1]
    classes = CLASSES[cls]
    records = []
    # in-house の同スコープ再測定
    applied, names, ex, ok = apply_class(torch, module, model, snap, classes, "int8")
    # 計測スコープのピークメモリに含めないよう、比較用の in-house 復元重みは CPU に置く
    inhouse_w = {n: p.detach().to("cpu", copy=True) for n, p in model.named_parameters()
                 if n in set(applied)}
    in_res, in_speed, in_mem = timed(torch, lambda: pc.teacher_forced(torch, model, items))
    pc.restore(torch, model, snap)
    inhouse = {"ce": in_res["ce"], "ce_increase": in_res["ce"] - ctrl["ce"],
               "t1_ce": t1[target_id]["measurements"]["ce"],
               "equals_t1": in_res["ce"] == t1[target_id]["measurements"]["ce"],
               "speed": in_speed, "memory": in_mem}
    control_timing = {"ce": ctrl["ce"], "speed": ctrl["speed"], "memory": ctrl["memory"]}

    # torchao
    info = {"path": torchao_path}
    try:
        if torchao_path:
            sys.path.append(torchao_path)
        import torchao
        from torchao.quantization import quantize_, int8_weight_only
        info.update(version=torchao.__version__, file=torchao.__file__)
    except Exception as e:  # noqa: BLE001
        info.update(error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
        torchao = None
    if torchao is not None:
        target_set = set(names)
        mods = {n: m for n, m in model.named_modules()}
        failed = []
        for n in sorted(target_set):
            mod = mods[n[: -len(".weight")]]
            try:
                quantize_(mod, int8_weight_only(), filter_fn=lambda m, fqn: isinstance(m, torch.nn.Linear))
            except Exception as e:  # noqa: BLE001
                failed.append({"name": n, "error": f"{type(e).__name__}: {e}"})
        from torchao.dtypes import AffineQuantizedTensor
        quantized = sorted(n for n in target_set
                           if isinstance(mods[n[: -len('.weight')]].weight, AffineQuantizedTensor))
        params_now = dict(model.named_parameters())
        outside_changed = []
        for n, p in params_now.items():
            if n in target_set:
                continue
            if not (p.dtype == snap[n].dtype and torch.equal(p.detach().cpu(), snap[n])):
                outside_changed.append(n)
        head_same = torch.equal(model.lm_head.weight.detach().cpu(), snap["model.embed_tokens.weight"])
        # 方式差: torchao の復元重みと in-house 復元重み、元重みとの比較
        per_tensor = []
        scale_dtypes, qmin, qmax = set(), 0, 0
        for n in sorted(target_set):
            w = mods[n[: -len('.weight')]].weight
            impl = w.tensor_impl
            codes, scale = impl.int_data, impl.scale
            scale_dtypes.add(str(scale.dtype))
            qmin, qmax = min(qmin, int(codes.min())), max(qmax, int(codes.max()))
            deq = w.dequantize().double()
            orig = snap[n].to("cuda").double()
            ih = inhouse_w[n].to("cuda").double()
            per_tensor.append({
                "name": n,
                "torchao_rel_l2_vs_original": float((deq - orig).norm() / orig.norm()),
                "inhouse_rel_l2_vs_original": float((ih - orig).norm() / orig.norm()),
                "torchao_vs_inhouse_rel_l2": float((deq - ih).norm() / ih.norm()),
            })
        lin_name = sorted(target_set)[0][: -len(".weight")]
        x = torch.randn(1, 3, mods[lin_name].in_features, device="cuda", dtype=torch.bfloat16)
        with torch.inference_mode():
            ops = _dispatch_ops(torch, lambda: mods[lin_name](x))
        ao_res, ao_speed, ao_mem = timed(torch, lambda: pc.teacher_forced(torch, model, items))
        # 元に戻す（量子化サブクラスの重みを BF16 Parameter に差し戻す）
        for n in target_set:
            mod = mods[n[: -len('.weight')]]
            mod.weight = torch.nn.Parameter(snap[n].to("cuda"), requires_grad=False)
        pc.restore(torch, model, snap)
        restored_ok = pc.exclusion_check(torch, model, snap, [])["unchanged_parameters_identical"]
        def mean(k):
            return sum(t[k] for t in per_tensor) / len(per_tensor)
        integrity = (quantized == sorted(target_set) and not failed and not outside_changed
                     and head_same and restored_ok)
        meas = quality_meas(
            ao_res, ctrl["ce"], "T1:control/bf16", ref_meta, env, quantized,
            library="torchao", library_info=info, target_condition=target_id,
            target_rule=target_rule, expected_names_match=quantized == sorted(target_set),
            expected_count=len(target_set),
            same_applied_set_as_t1=quantized == sorted(t1[target_id]["measurements"]["applied_names"]),
            shapes_failed=failed, uncompared_scope=[f["name"] for f in failed],
            exclusion_check={"unchanged_parameters_identical": not outside_changed and head_same,
                             "changed_outside_targets": outside_changed,
                             "lm_head_identical": head_same,
                             "method": "every non-target parameter compared bitwise with the "
                                       "BF16 snapshot; lm_head (tied to embed_tokens) checked"},
            restored_after_run=restored_ok,
            method={
                "torchao_config": "int8_weight_only() (Int8WeightOnlyConfig, group_size=None "
                                  "-> per output channel), PlainLayout, eager (no torch.compile)",
                "torchao_scale_dtype": sorted(scale_dtypes),
                "torchao_code_range_observed": [qmin, qmax],
                "torchao_scale_rule": "choose_qparams_affine SYMMETRIC: scale = max|w| / "
                                      "((quant_max - quant_min)/2) = max|w|/127.5, codes in "
                                      "[-128, 127], eps=finfo(float32).eps",
                "inhouse_scale_rule": "scale = max|w|/127 (FP32), codes clamped to [-127, 127], "
                                      "dequantized to BF16 weights before a BF16 matmul",
                "torchao_compute": "y = mm(x_bf16, codes.to(bf16)) * scale (activation BF16, no "
                                   "activation quantization, no outlier path)",
                "linear_dispatch_ops_sample": {"module": lin_name, "ops": ops},
                "weight_error_mean_rel_l2": {"torchao_vs_original": mean("torchao_rel_l2_vs_original"),
                                             "inhouse_vs_original": mean("inhouse_rel_l2_vs_original"),
                                             "torchao_vs_inhouse": mean("torchao_vs_inhouse_rel_l2")},
                "per_tensor": per_tensor,
            },
            inhouse_same_scope=inhouse, control_same_scope=control_timing)
        records.append(q_record(
            "library/torchao/int8", meas, scheme="torchao INT8 weight-only (per-channel symmetric)",
            targets=class_targets_desc(classes), exclusions=pc.EXCLUSIONS,
            compute="BF16 activations; torchao AffineQuantizedTensor INT8 codes cast to BF16 in "
                    "the matmul, then multiplied by the BF16 per-channel scale",
            scaling="per-output-channel symmetric, scale=max|w|/127.5 (torchao), codes [-128,127]",
            hypothesis="An independent library implementation of per-channel INT8 weight-only "
                       "on the same set gives a CE increase comparable to the in-house one",
            speed=ao_speed, memory=ao_mem, verdict=None if integrity else "fail"))
    else:
        records.append(pc.record(
            TASK, "library/torchao/int8", scheme="torchao INT8 weight-only",
            targets=class_targets_desc(classes), exclusions=pc.EXCLUSIONS,
            compute_precision=None, scaling_method=None, teacher_forced_ppl=None,
            degradation_ratio=None, ce_increase=None, memory=None, speed=None,
            first_anomalous_layer=None, hypothesis="torchao could be loaded",
            measurements={"kind": "library_blocked", "library": "torchao", "load": info,
                          "environment": env}, verdict="blocked",
            null_reasons={k: f"torchao load failed: {info.get('error')}" for k in (
                "compute_precision", "scaling_method", "teacher_forced_ppl", "degradation_ratio",
                "ce_increase", "memory", "speed", "first_anomalous_layer")}))

    # bitsandbytes（既存 venv のみ）
    bnb = {"python": sys.executable, "sys_prefix_venv": os.environ.get("VIRTUAL_ENV"),
           "search_path_excludes_torchao_tmp": True}
    saved = list(sys.path)
    sys.path[:] = [p for p in sys.path if p != torchao_path]
    try:
        import bitsandbytes  # noqa: F401
        bnb["import"] = "ok"
        bnb["version"] = bitsandbytes.__version__
    except Exception as e:  # noqa: BLE001
        bnb["import"] = "failed"
        bnb["exception_type"] = type(e).__name__
        bnb["exception"] = str(e)
        bnb["traceback"] = traceback.format_exc()
    finally:
        sys.path[:] = saved
    venv_site = Path(sys.executable).resolve().parents[1] / "lib"
    bnb["venv_has_bitsandbytes_dist"] = any(
        p.name.startswith("bitsandbytes") for p in venv_site.glob("python*/site-packages/*"))
    if bnb["import"] == "ok":
        reason = ("bitsandbytes imported but the GPU forward measurement is not implemented in "
                  "this run")
        verdict = "blocked"
    else:
        reason = f"bitsandbytes cannot be loaded from the existing venv: {bnb['exception_type']}: {bnb['exception']}"
        verdict = "blocked"
    records.append(pc.record(
        TASK, "library/bitsandbytes/int8", scheme="bitsandbytes LLM.int8 / Linear8bitLt",
        targets=class_targets_desc(classes), exclusions=pc.EXCLUSIONS,
        compute_precision=None, scaling_method=None, teacher_forced_ppl=None,
        degradation_ratio=None, ce_increase=None, memory=None, speed=None,
        first_anomalous_layer=None,
        hypothesis="bitsandbytes INT8 can be loaded and run on the GPU from the existing venv",
        measurements={"kind": "library_blocked", "library": "bitsandbytes", "load": bnb,
                      "target_condition": target_id, "environment": env,
                      "policy": "only the existing venv is allowed for bitsandbytes; nothing installed"},
        verdict=verdict,
        null_reasons={k: reason for k in (
            "compute_precision", "scaling_method", "teacher_forced_ppl", "degradation_ratio",
            "ce_increase", "memory", "speed", "first_anomalous_layer")}))
    return records


# ---------------------------------------------------------------- 仮説の照合
def _spearman(xs, ys):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for k, i in enumerate(order):
            r[i] = float(k)
        return r
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else 0.0


def synthesize(t1, recs, env):
    """各仮説を具体的な測定値で支持・反証・未確定に分類する（規則は measurements に記載）。"""
    by = {r["test_id"]: r for r in recs}
    ev = []

    def e(src, path, value):
        ev.append({"source": src, "path": path, "value": value})
        return {"source": src, "path": path, "value": value}

    hyps = []
    # H1 実装の不具合（in-house が標準ライブラリより悪い）
    ao = by.get("library/torchao/int8")
    band = abs(t1["int8-fixed/excl/all"]["measurements"]["ce"] - t1["int8/excl/all"]["measurements"]["ce"])
    if ao and ao["verdict"] != "blocked":
        ih = ao["measurements"]["inhouse_same_scope"]["ce_increase"]
        ta = ao["ce_increase"]
        if ih <= ta + band:
            st = "refuted"
        elif ih > ta + 3 * band:
            st = "supported"
        else:
            st = "undetermined"
        evid = [e("T2:library/torchao/int8", "measurements.inhouse_same_scope.ce_increase", ih),
                e("T2:library/torchao/int8", "ce_increase", ta),
                e("T1:int8/excl/all", "measurements.ce", t1["int8/excl/all"]["measurements"]["ce"]),
                e("T1:int8-fixed/excl/all", "measurements.ce",
                  t1["int8-fixed/excl/all"]["measurements"]["ce"])]
    else:
        st, evid = "undetermined", []
    hyps.append({"id": "H1-implementation-defect",
                 "statement": "The in-house INT8 implementation degrades quality more than an "
                              "independent library (torchao) on the same targets",
                 "rule": "band = |CE(int8-fixed/excl/all) - CE(int8/excl/all)| (T1); refuted if "
                         "inhouse ce_increase <= torchao ce_increase + band; supported if > "
                         "torchao + 3*band; otherwise undetermined",
                 "status": st, "evidence": evid})
    # H2 scale の 1ulp 丸め異常が品質に効く
    diffs = []
    evid = []
    for c in ("deltanet", "attention", "all"):
        a = t1[f"int8/excl/{c}"]["measurements"]["ce"]
        b = t1[f"int8-fixed/excl/{c}"]["measurements"]["ce"]
        diffs.append(b - a)
        evid += [e(f"T1:int8/excl/{c}", "measurements.ce", a),
                 e(f"T1:int8-fixed/excl/{c}", "measurements.ce", b)]
    thr = 0.1 * GATE_LOG
    if max(abs(d) for d in diffs) < thr and not (all(d < 0 for d in diffs) or all(d > 0 for d in diffs)):
        st = "refuted"
    elif all(d < -thr for d in diffs):
        st = "supported"
    else:
        st = "undetermined"
    hyps.append({"id": "H2-scale-rounding",
                 "statement": "The 1-ulp scale rounding found by T1 measurably changes quality",
                 "rule": "d = CE(int8-fixed) - CE(int8) per class; refuted if max|d| < 0.1*ln(1.03) "
                         "and signs are mixed; supported if every d < -0.1*ln(1.03); else undetermined",
                 "status": st, "evidence": evid, "differences": diffs})
    # H3 FP32 再帰との交互作用
    rc = by.get("recurrence/fp32/int8")
    if rc:
        c = rc["measurements"]["contrasts"]
        qb, qf, inter = c["quant_diff_bf16"], c["quant_diff_fp32"], c["interaction_quant_diff_fp32_minus_bf16"]
        mag = max(abs(qb), abs(qf))
        if abs(inter) < 0.1 * mag:
            st = "refuted"
        elif abs(qb) > 0 and abs(inter) >= 0.5 * abs(qb):
            st = "supported"
        else:
            st = "undetermined"
        evid = [e("T2:recurrence/fp32/int8", "measurements.contrasts.quant_diff_bf16", qb),
                e("T2:recurrence/fp32/int8", "measurements.contrasts.quant_diff_fp32", qf),
                e("T2:recurrence/fp32/int8",
                  "measurements.contrasts.interaction_quant_diff_fp32_minus_bf16", inter),
                e("T2:recurrence/fp32/int8", "measurements.contrasts.precision_diff_unquantized",
                  c["precision_diff_unquantized"])]
    else:
        st, evid = "undetermined", []
    hyps.append({"id": "H3-fp32-recurrence-interaction",
                 "statement": "The INT8 DeltaNet degradation depends on the recurrence precision "
                              "(BF16 rounding in the recurrence amplifies INT8 error)",
                 "rule": "refuted if |interaction| < 0.1*max(|quant_bf16|,|quant_fp32|); supported "
                         "if |interaction| >= 0.5*|quant_bf16|; otherwise undetermined",
                 "status": st, "evidence": evid})
    # H4 長さとともに誤差が増える
    lens = [by.get(f"length/int8/{L}") for L in LENGTHS]
    if all(lens):
        incs = [r["ce_increase"] for r in lens]
        coss = [r["measurements"]["mean_logit_cosine"] for r in lens]
        rho = _spearman([math.log(L) for L in LENGTHS], incs)
        rho_c = _spearman([math.log(L) for L in LENGTHS], coss)
        if rho >= 0.6 and rho_c <= -0.6:
            st = "supported"
        elif rho <= 0 and rho_c >= 0:
            st = "refuted"
        else:
            st = "undetermined"
        evid = []
        for L, r in zip(LENGTHS, lens):
            evid.append(e(f"T2:length/int8/{L}", "ce_increase", r["ce_increase"]))
            evid.append(e(f"T2:length/int8/{L}", "measurements.mean_logit_cosine",
                          r["measurements"]["mean_logit_cosine"]))
        hyps.append({"id": "H4-length-accumulation",
                     "statement": "INT8 error grows with context length",
                     "rule": "Spearman(log L, ce_increase) >= 0.6 and Spearman(log L, cosine) <= -0.6 "
                             "-> supported; <= 0 and >= 0 -> refuted; else undetermined",
                     "status": st, "spearman_ce_increase": rho, "spearman_cosine": rho_c,
                     "evidence": evid})
        # H5 先頭からの誤差（スケールバグ）
        fc = [r["measurements"]["first_prediction_cosine_mean"] for r in lens]
        checks_pass = all(t1[f"check/int8/{c}"]["verdict"] == "pass" for c in (
            "scale", "direction", "axis", "broadcast", "max", "double-scale", "precision", "rounding"))
        if min(fc) >= 0.99 and checks_pass:
            st = "refuted"
        elif min(fc) < 0.9:
            st = "supported"
        else:
            st = "undetermined"
        evid = [e(f"T2:length/int8/{L}", "measurements.first_prediction_cosine_mean",
                  r["measurements"]["first_prediction_cosine_mean"]) for L, r in zip(LENGTHS, lens)]
        evid += [e(f"T1:check/int8/{c}", "verdict", t1[f"check/int8/{c}"]["verdict"]) for c in (
            "scale", "direction", "axis", "broadcast", "max", "double-scale", "precision", "rounding")]
        hyps.append({"id": "H5-scale-bug-from-first-token",
                     "statement": "A scale/broadcast bug corrupts logits from the first prediction",
                     "rule": "refuted if every length's first-prediction logit cosine >= 0.99 and "
                             "all T1 check/int8/* (except save-load) pass; supported if any < 0.9; "
                             "else undetermined (the first-token difference alone is not used)",
                     "status": st, "evidence": evid})
    # H6 特定層での跳ね
    lay = [by[t] for t in ("layers/int8/best", "layers/int8/worst") if t in by]
    if lay:
        sup = [r for r in lay if r["first_anomalous_layer"] is not None]
        max_re = max(x["reference_reinput_rel_l2"] for r in lay for x in r["measurements"]["reinput"])
        if sup:
            st = "supported"
        elif all(r["measurements"]["first_jump_layer"] is None for r in lay) and max_re < JUMP_MIN_REL:
            st = "refuted"
        else:
            st = "undetermined"
        evid = []
        for r in lay:
            evid.append(e(f"T2:{r['test_id']}", "measurements.first_jump_layer",
                          r["measurements"]["first_jump_layer"]))
            evid.append(e(f"T2:{r['test_id']}", "first_anomalous_layer", r["first_anomalous_layer"]))
            for k, x in enumerate(r["measurements"]["reinput"]):
                evid.append(e(f"T2:{r['test_id']}", f"measurements.reinput[{k}].reference_reinput_rel_l2",
                              x["reference_reinput_rel_l2"]))
        hyps.append({"id": "H6-single-layer-jump",
                     "statement": "A specific decoder layer generates a jump in hidden-state error",
                     "rule": "supported if a layers record has a re-input-supported first jump; "
                             "refuted if no record meets the jump definition and every re-input "
                             "rel_l2 < 0.01; else undetermined",
                     "status": st, "evidence": evid})
    # H7 FP8 E4M3FN は INT8 より劣化が大きい
    f8 = [by.get(f"fp8/excl/{c}") for c in ("ffn", "attention", "deltanet", "all")]
    if all(f8):
        pairs = []
        evid = []
        for c, r in zip(("ffn", "attention", "deltanet", "all"), f8):
            i8 = t1[f"int8/excl/{c}"]["ce_increase"]
            pairs.append(r["ce_increase"] - i8)
            evid += [e(f"T2:fp8/excl/{c}", "ce_increase", r["ce_increase"]),
                     e(f"T1:int8/excl/{c}", "ce_increase", i8)]
        st = "supported" if all(p > 0 for p in pairs) else (
            "refuted" if all(p <= 0 for p in pairs) else "undetermined")
        hyps.append({"id": "H7-fp8-worse-than-int8",
                     "statement": "FP8 E4M3FN (3 mantissa bits) degrades more than INT8 on the "
                                  "same targets",
                     "rule": "supported if fp8 ce_increase > T1 int8 ce_increase for all four "
                             "classes; refuted if <= for all; else undetermined",
                     "status": st, "evidence": evid, "differences": pairs})
    return pc.record(
        TASK, "synthesis/hypotheses", scheme="cross-check", targets=[], exclusions=[],
        compute_precision=None, scaling_method=None, teacher_forced_ppl=None,
        degradation_ratio=None, ce_increase=None, memory=None, speed=None,
        first_anomalous_layer=None,
        hypothesis="Hypotheses about the INT8 error source classified by measured values",
        measurements={"kind": "synthesis", "hypotheses": hyps,
                      "method_limit_statement": "not made: no measurement in T1/T2 isolates a "
                                                "limit of per-channel weight-only INT8 itself "
                                                "(every INT8 condition passes the 1.03 gate)",
                      "environment": env},
        verdict="not_applicable",
        null_reasons={k: "synthesis record" for k in (
            "compute_precision", "scaling_method", "teacher_forced_ppl", "degradation_ratio",
            "ce_increase", "memory", "speed", "first_anomalous_layer")})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", required=True, help="temporary sys.prefix (hf-home symlink)")
    parser.add_argument("--hf-home", required=True, help="existing HF cache to read")
    parser.add_argument("--torchao-path", default="", help="temporary torchao install dir")
    parser.add_argument("--only", default="fp8,recurrence,length,layers,library,synthesis")
    args = parser.parse_args()
    started = time.perf_counter()
    pc.setup_prefix(args.prefix, args.hf_home)
    module, cand_sha = pc.load_candidate()
    torch = module.torch
    torch.backends.cuda.matmul.allow_tf32 = False
    env = pc.environment(torch, module, cand_sha)
    env["platform"] = platform.platform()
    t1 = load_t1()
    model, tokenizer = module.load_model_and_tokenizer()
    snap = pc.snapshot(model)
    items, ref_meta = items_from_t1(torch, tokenizer, t1)
    parts = args.only.split(",")
    ctrl_res, ctrl_speed, ctrl_mem, control_info = run_control(
        torch, model, tokenizer, snap, t1, items, ref_meta)
    control_info.update(speed=ctrl_speed, memory=ctrl_mem)
    ctrl = {"ce": ctrl_res["ce"], "speed": ctrl_speed, "memory": ctrl_mem}
    print(f"control reproduced: {control_info['t2_control_equals_t1']}", file=sys.stderr)
    records = []
    steps = [
        ("fp8", lambda: run_fp8(torch, module, model, snap, items, ref_meta, env, ctrl["ce"],
                                control_info)),
        ("recurrence", lambda: run_recurrence(torch, module, model, snap, items, ref_meta, env, t1)),
        ("length", lambda: run_lengths(torch, module, model, tokenizer, snap, items, ref_meta, env, t1)),
        ("layers", lambda: run_layers(torch, module, model, snap, items, env, t1)),
        ("library", lambda: run_library(torch, module, model, snap, items, ref_meta, env, t1, ctrl,
                                        args.torchao_path)),
    ]
    for name, fn in steps:
        if name not in parts:
            continue
        t0 = time.perf_counter()
        out = fn()
        for r in out:
            r["measurements"]["step_wall_s"] = time.perf_counter() - t0
            if r["ce_increase"] is not None:
                print(f"{r['test_id']}: CE={r['measurements']['ce']:.6f} "
                      f"ratio={r['degradation_ratio']:.6f} {r['verdict']}", file=sys.stderr)
        records += out
        pc.write_protocol(records, TASK)
    if "synthesis" in parts:
        existing = [r for r in json.loads(pc.PROTOCOL_PATH.read_text(encoding="utf-8"))
                    if r.get("task") == TASK]
        merged = {r["test_id"]: r for r in existing}
        merged.update({r["test_id"]: r for r in records})
        syn = synthesize(t1, list(merged.values()), env)
        records.append(syn)
        for h in syn["measurements"]["hypotheses"]:
            print(f"{h['id']}: {h['status']}", file=sys.stderr)
    total = pc.write_protocol(records, TASK)
    print(f"wrote {len(records)} T2 records ({total} total) in "
          f"{time.perf_counter() - started:.1f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
