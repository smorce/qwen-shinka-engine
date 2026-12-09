"""T1: 量子化の整合性と除外リストの検証の実行入口。

使い方（メイン側 venv の Python と既存 HF キャッシュを読み取り利用する）:

  M=/home/smorce/agent-manager-projects/qwen-shinka-engine
  $M/task/qwen/.venv/bin/python -B task/qwen_quant/protocol_t1.py \
      --prefix /tmp/qwen_t1_prefix --hf-home $M/task/qwen/.venv/hf-home

結果は task/qwen_quant/QUANT_PROTOCOL.json の task="T1" の要素として書き出す
（他タスクの要素は保持する）。
"""

import argparse
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import protocol_common as pc  # noqa: E402

TASK = "T1"
CHECKS = ("scale", "direction", "axis", "broadcast", "max", "double-scale",
          "precision", "rounding", "save-load")
NULL_QUALITY = "not a teacher-forced quality test"
NULL_MEMORY = ("not measured: T1 dequantizes back to BF16 weights in place, so weight memory "
               "and decode kernels are unchanged")
NULL_SPEED = NULL_MEMORY


# ---------------------------------------------------------------- 比較
def same(expected, observed, tol):
    """期待値と実測値の比較（数値は絶対許容差 tol、その他は完全一致）。検証器と同じ規則。"""
    if isinstance(expected, bool) or isinstance(observed, bool):
        return expected is observed
    if isinstance(expected, (int, float)) and isinstance(observed, (int, float)):
        return math.isfinite(observed) and abs(expected - observed) <= tol
    if isinstance(expected, list) and isinstance(observed, list):
        return len(expected) == len(observed) and all(
            same(e, o, tol) for e, o in zip(expected, observed))
    return expected == observed


def check_item(name, expected, observed, tol=0.0, note=""):
    return {"name": name, "expected": expected, "observed": observed, "tolerance": tol,
            "note": note, "ok": same(expected, observed, tol)}


# ---------------------------------------------------------------- (a) 個別チェック
class _Holder:
    pass


def _fake_model(torch, weight):
    """候補の _quantize_once が辿る model.model.layers[i].linear_attn.in_proj_qkv を模した最小構成。"""
    nn = torch.nn
    layer = nn.Module()
    layer.linear_attn = nn.Module()
    lin = nn.Linear(weight.shape[1], weight.shape[0], bias=False, device=weight.device,
                    dtype=weight.dtype)
    with torch.no_grad():
        lin.weight.copy_(weight)
    layer.linear_attn.in_proj_qkv = lin
    layer.linear_attn.A_log = nn.Parameter(torch.tensor([0.5, -0.25], device=weight.device,
                                                        dtype=weight.dtype))
    model = nn.Module()
    model.model = _Holder()
    model.model.layers = [layer]
    return model, lin, layer.linear_attn.A_log


def _diag_quantize_once(torch, model, fmt, fixed):
    """E5M2 用: 候補の _quantize_once と同じ一度きりの適用を診断用経路で行う。"""
    if "_qwen_quant_diag" in model.__dict__:
        return
    lin = model.model.layers[0].linear_attn.in_proj_qkv
    lin.weight.data.copy_(pc.diag_quant_dequant(torch, lin.weight.data, fmt, fixed)[2])
    model.__dict__["_qwen_quant_diag"] = {"scheme": fmt}


def _observe(torch, module, weight, fmt, fixed):
    """候補（INT8/E4M3FN）または診断用経路（E5M2）の量子化を観測する。"""
    Tracer = pc.make_tracer(torch)
    if pc.FORMATS[fmt]["candidate_scheme"]:
        call = pc.candidate_quant_dequant_observed(torch, module, weight, fmt)
        call["path"] = ("protocol_common.make_fixed_quant_dequant (minimal fix, patched in place "
                        "of candidate_quant._quant_dequant)" if fixed
                        else "candidate_quant._quant_dequant")
    else:
        with Tracer() as tracer:
            codes, scale, restored = pc.diag_quant_dequant(torch, weight, fmt, fixed)
        call = tracer.calls[0]
        call["returned"] = restored
        call["ops"] = tracer.ops
        call["path"] = ("protocol_common.diag_quant_dequant fixed=True (diagnostic, minimal fix)"
                        if fixed else "protocol_common.diag_quant_dequant (diagnostic)")
    return call


def _apply_twice(torch, module, weight, fmt, fixed):
    """適用経路を2回呼び、1回目の結果と2回目後の重みを返す。"""
    model, lin, a_log = _fake_model(torch, weight)
    a_before = a_log.detach().clone()
    if pc.FORMATS[fmt]["candidate_scheme"]:
        os.environ["QWEN_QUANT_SCHEME"] = pc.FORMATS[fmt]["candidate_scheme"]
        os.environ["QWEN_QUANT_CLASS"] = "all"
        module._quantize_once(model)
        first = lin.weight.detach().clone()
        module._quantize_once(model)
        info = dict(model.__dict__["_qwen_quant"])
        path = "candidate_quant._quantize_once"
    else:
        _diag_quantize_once(torch, model, fmt, fixed)
        first = lin.weight.detach().clone()
        _diag_quantize_once(torch, model, fmt, fixed)
        info = dict(model.__dict__["_qwen_quant_diag"])
        path = "protocol_t1._diag_quantize_once (diagnostic)"
    second = lin.weight.detach().clone()
    # ガードを外した再量子化（参考値）: 復元済み重みをもう一度量子化した場合の変化。
    if pc.FORMATS[fmt]["candidate_scheme"]:
        requant = module._quant_dequant(second, pc.FORMATS[fmt]["candidate_scheme"])
    else:
        requant = pc.diag_quant_dequant(torch, second, fmt, fixed)[2]
    return {
        "path": path, "info": info, "first": first, "second": second,
        "a_log_unchanged": bool(torch.equal(a_before, a_log.detach())),
        "requant_changed_elements": int((requant != second).sum()),
    }


def _error_bound_ok(rows, codes, scales, restored, fmt):
    """|w-r| が量子化の半刻み（FP32 scale 単位）と BF16 丸めの和以内かを要素ごとに確かめる。"""
    worst = -math.inf
    for i, row in enumerate(rows):
        s = scales[i]
        for j, w in enumerate(row):
            c, r = codes[i][j], restored[i][j]
            if fmt == "int8":
                half_step = 0.5 * s
            else:
                man = 3 if fmt == "fp8-e4m3fn" else 2
                mag = max(abs(c), 2.0 ** (-6 if fmt == "fp8-e4m3fn" else -14))
                half_step = 2.0 ** (math.floor(math.log2(mag)) - man - 1) * s
            bound = half_step * (1 + 1e-6) + 2.0 ** -8 * 1.01 * abs(r) + 1e-38
            worst = max(worst, abs(w - r) - bound)
    return worst <= 0.0, worst


def run_checks(torch, module, env, fixed=False):
    records = []
    fn = pc.make_fixed_quant_dequant(torch) if fixed else None
    for fmt in pc.FORMATS:
        with pc.patched_quant(module, fn):
            records += _run_format_checks(torch, module, env, fmt, fixed)
    return records


def _run_format_checks(torch, module, env, fmt, fixed):
    records = []
    device = "cuda"
    spec = pc.FORMATS[fmt]
    rows = pc.fixed_rows(fmt)
    max_code = spec["max_code"]
    exp_scales, exp_codes, exp_restored = pc.expected_quant(rows, fmt)
    weight = torch.tensor(rows, dtype=torch.bfloat16, device=device)
    if pc.tensor_list(weight) != rows:
        raise RuntimeError("Fixed input is not exactly representable in BF16")
    call = _observe(torch, module, weight, fmt, fixed)
    scale = call["scale"]
    codes = call["codes"]
    restored = call["returned"]
    obs_scales = [float(v) for v in scale.flatten().cpu().tolist()]
    obs_codes = pc.tensor_list(codes)
    obs_restored = pc.tensor_list(restored)
    obs_quot = pc.tensor_list(call["quotient"])
    exp_quot = [[pc.f32(w / exp_scales[i]) for w in row] for i, row in enumerate(rows)]
    diag_codes, diag_scale, diag_restored = pc.diag_quant_dequant(torch, weight, fmt, fixed)
    diag_match = bool(
        torch.equal(diag_codes.view(torch.uint8), codes.view(torch.uint8))
        and torch.equal(diag_scale, scale) and torch.equal(diag_restored, restored))
    twice = _apply_twice(torch, module, weight, fmt, fixed)
    ops = call["ops"]
    op_names = [n for n, _ in ops]
    mul_dtypes = [d for n, d in ops if n == "mul"]
    candidate_error = None
    if not spec["candidate_scheme"]:
        try:
            module._quant_dequant(weight, "FP8_E5M2")
            candidate_error = "no error (unexpected)"
        except ValueError as exc:
            candidate_error = str(exc)
    nonzero_rows = [i for i, r in enumerate(rows) if any(v != 0 for v in r)]
    single = [[pc.bf16(pc.f32(c * obs_scales[i])) for c in row]
              for i, row in enumerate(obs_codes)]
    doubled = [[pc.bf16(pc.f32(pc.f32(c * obs_scales[i]) * obs_scales[i])) for c in row]
               for i, row in enumerate(obs_codes)]
    bound_ok, bound_worst = _error_bound_ok(rows, obs_codes, obs_scales, obs_restored, fmt)
    col_scales = [pc.f32(max(abs(r[j]) for r in rows) / max_code) for j in range(len(rows[0]))]
    finfo_max = (127.0 if fmt == "int8" else float(torch.finfo(
        torch.float8_e4m3fn if fmt == "fp8-e4m3fn" else torch.float8_e5m2).max))
    precision_idx = len(rows) - 1

    # 保存・再読込（候補に保存形式はないため、診断用の codes/scales 直列化）。
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{fmt}.pt"
        torch.save({"format": fmt, "codes": codes.cpu(), "scales": scale.cpu(),
                    "codes_dtype": str(codes.dtype), "scales_dtype": str(scale.dtype)}, path)
        size = path.stat().st_size
        loaded = torch.load(path, weights_only=True)
    l_codes, l_scales = loaded["codes"].to(device), loaded["scales"].to(device)
    l_restored = (l_codes.float() * l_scales).to(torch.bfloat16)

    items = {
        "scale": [
            check_item("scale_dtype", "torch.float32", str(scale.dtype)),
            check_item("scale_shape", [len(rows), 1], list(scale.shape),
                       note="one scale per output channel, broadcast over input columns"),
            check_item("scale_values", exp_scales, obs_scales,
                       note="fp32(max|w_row|/max_code); exact"),
            check_item("zero_row_scale", 1.0, obs_scales[2]),
            check_item("candidate_matches_diagnostic_path", True, diag_match,
                       note="codes, scales and restored weights bitwise equal"),
        ],
        "direction": [
            check_item("codes_values", exp_codes, obs_codes,
                       note="signed code = quantize(w/scale); exact"),
            check_item("sign_mismatches", 0, sum(
                1 for i, row in enumerate(rows) for j, w in enumerate(row)
                if obs_codes[i][j] != 0 and (obs_codes[i][j] > 0) != (w > 0))),
            check_item("negative_only_endpoint_code", -max_code, obs_codes[0][3]),
            check_item("both_signed_endpoints_codes", [max_code, -max_code],
                       obs_codes[1][:2]),
            check_item("positive_endpoint_code", max_code, obs_codes[3][0]),
        ],
        "axis": [
            check_item("scale_count_equals_out_features", len(rows), scale.numel(),
                       note=f"weight shape {list(weight.shape)} is non-square"),
            check_item("scales_differ_from_column_wise", True, obs_scales != col_scales),
            check_item("restored_row_absmax", [max(abs(v) for v in r) for r in rows],
                       [max(abs(v) for v in r) for r in obs_restored],
                       note="row endpoint survives exactly"),
        ],
        "broadcast": [
            check_item("restored_shape", list(weight.shape), list(restored.shape)),
            check_item("restored_values", exp_restored, obs_restored,
                       note="bf16(fp32(code[i,j]*scale[i])) for every element; exact"),
            check_item("restored_equals_code_times_row_scale", single, obs_restored),
        ],
        "max": [
            check_item("format_max_code", max_code, finfo_max),
            check_item("row_max_abs_code", [max_code] * len(nonzero_rows),
                       [max(abs(c) for c in obs_codes[i]) for i in nonzero_rows]),
            check_item("zero_row_max_abs_code", 0.0, max(abs(c) for c in obs_codes[2])),
            check_item("global_max_abs_code_le_max", True,
                       max(abs(c) for r in obs_codes for c in r) <= max_code),
            check_item("clipped_elements", 0, int((call["clamp_in"] != call["clamp_out"]).sum()),
                       note="scale from row absmax leaves nothing to clip"),
        ],
        "double-scale": [
            check_item("scale_multiplications_in_dequant", 1, op_names.count("mul")),
            check_item("divisions_amax_and_w", 2, op_names.count("div")),
            check_item("restored_differs_from_scale_applied_twice", True,
                       obs_restored != doubled),
            check_item("apply_twice_weight_unchanged", True,
                       bool(torch.equal(twice["first"], twice["second"]))),
            check_item("applied_weight_equals_single_dequant", True,
                       bool(torch.equal(twice["first"], restored))),
            check_item("non_target_parameter_unchanged", True, twice["a_log_unchanged"]),
        ],
        "precision": [
            check_item("quotient_w_over_scale_fp32", exp_quot, obs_quot,
                       note="fp32(w/scale) before clamp/cast; exact"),
            check_item("dequant_multiply_dtype", ["torch.float32"], mul_dtypes),
            check_item("restored_dtype", "torch.bfloat16", str(restored.dtype)),
            check_item("codes_dtype", {"int8": "torch.int8", "fp8-e4m3fn": "torch.float8_e4m3fn",
                                       "fp8-e5m2": "torch.float8_e5m2"}[fmt], str(codes.dtype)),
            check_item("error_within_half_step_plus_bf16_rounding", True, bound_ok,
                       note=f"worst(|w-r|-bound)={bound_worst!r}"),
        ],
        "rounding": [
            check_item("precision_row_codes", pc.PRECISION_EXPECTED_CODES[fmt],
                       obs_codes[precision_idx],
                       note="INT8: round-half-even; FP8: non-integers kept, FP8 RNE"),
            check_item("pure_python_expected_matches_hand_table",
                       pc.PRECISION_EXPECTED_CODES[fmt], exp_codes[precision_idx]),
            check_item("integer_round_before_cast", fmt == "int8", "rounded" in call),
            check_item("non_integer_codes_present", fmt != "int8",
                       any(c != int(c) for r in obs_codes for c in r)),
        ],
        "save-load": [
            check_item("codes_bitwise_equal", True, bool(torch.equal(
                l_codes.view(torch.uint8), codes.view(torch.uint8)))),
            check_item("scales_equal", True, bool(torch.equal(l_scales, scale))),
            check_item("dtypes", [str(codes.dtype), str(scale.dtype)],
                       [str(l_codes.dtype), str(l_scales.dtype)]),
            check_item("restored_from_loaded_equal", True,
                       bool(torch.equal(l_restored, restored))),
        ],
    }
    for name in CHECKS:
        assertions = items[name]
        verdict = "pass" if all(a["ok"] for a in assertions) else "fail"
        measurements = {
            "kind": "check",
            "format": fmt,
            "variant": "minimal_fix" if fixed else "original",
            "path": call["path"],
            "candidate_supported": bool(spec["candidate_scheme"]),
            "input_rows": rows,
            "input_shape": list(weight.shape),
            "assertions": assertions,
            "environment": env,
        }
        if not spec["candidate_scheme"]:
            measurements["candidate_unsupported_error"] = candidate_error
            measurements["note"] = ("candidate_quant.py supports only INT8 and FP8 (E4M3FN); "
                                    "E5M2 is tested on the diagnostic path with the same convention")
        if name == "double-scale":
            measurements["apply_path"] = twice["path"]
            measurements["apply_info"] = {k: v for k, v in twice["info"].items() if k != "names"}
            measurements["requantize_restored_changed_elements"] = twice[
                "requant_changed_elements"]
        if name == "save-load":
            measurements["serialization"] = (
                "diagnostic torch.save/torch.load(weights_only=True) of codes and scales in a "
                "temporary file; candidate_quant.py has no saved quantized format")
            measurements["file_bytes"] = size
        if name == "precision":
            measurements["dequant_ops"] = ops
        if verdict == "fail":
            measurements["failure_evidence"] = [a for a in assertions if not a["ok"]]
        records.append(pc.record(
            TASK, f"{'check-fixed' if fixed else 'check'}/{fmt}/{name}",
            scheme=spec["label"],
            targets=["fixed 5x7 test matrix"],
            exclusions=[],
            compute_precision="scale FP32, quotient FP32, dequant code(FP32)*scale(FP32) -> BF16",
            scaling_method=f"per-output-channel symmetric absmax, scale=max|w|/{max_code:g}, "
                           "zero row scale=1",
            memory=None, speed=None, first_anomalous_layer=None,
            hypothesis=f"The {name} property of the {spec['label']} round trip matches the "
                       "documented convention",
            measurements=measurements,
            verdict=verdict,
            null_reasons={
                "teacher_forced_ppl": NULL_QUALITY, "degradation_ratio": NULL_QUALITY,
                "ce_increase": NULL_QUALITY, "memory": NULL_MEMORY, "speed": NULL_SPEED,
                "first_anomalous_layer": "synthetic matrix, no model layers",
            },
        ))
    return records


# ---------------------------------------------------------------- (b) 全テンソル監査
def _layer_index(name):
    m = re.search(r"\.layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def run_full_audit(torch, module, model, snap, env):
    expected = sorted(
        f"{name}.weight" for name, mod in model.model.layers.named_modules(prefix="model.layers")
        if isinstance(mod, torch.nn.Linear))
    stats = []

    def on_codes(call):
        # 大きなテンソルは保持せず、コード統計と行 scale だけを残す。
        codes = call["codes"]
        return {
            "numel": codes.numel(),
            "zero": int((codes == 0).sum()),
            "saturated": int((codes.abs() == 127).sum()),
            "clipped": int((call["clamp_in"] != call["clamp_out"]).sum()),
            "scale": call["scale"].float().flatten().clone(),
        }

    os.environ["QWEN_QUANT_SCHEME"] = "INT8"
    os.environ.pop("QWEN_QUANT_CLASS", None)
    Tracer = pc.make_tracer(torch)
    pc.restore(torch, model, snap)
    with torch.no_grad(), Tracer(on_codes=on_codes) as tracer:
        module._quantize_once(model)
    stats = tracer.calls
    info = model.__dict__["_qwen_quant"]
    applied = list(info["names"])
    if len(stats) != len(applied):
        raise RuntimeError("Observed quantization calls do not match applied names")
    params = dict(model.named_parameters())
    after_first = {n: params[n].detach().clone() for n in applied}
    module._quantize_once(model)
    second_call_unchanged = all(torch.equal(after_first[n], params[n].detach()) for n in applied)
    del after_first
    changed = sorted(n for n, p in params.items() if not torch.equal(snap[n], p.detach().cpu()))

    tensors, anomalies = [], []
    for name, st in zip(applied, stats):
        w = snap[name].to("cuda").double()
        r = params[name].detach().double()
        d = w - r
        wn, rn = float(w.norm()), float(r.norm())
        if wn == 0.0:
            rel = 0.0 if rn == 0.0 else None
            zero_norm = "both_zero" if rn == 0.0 else "original_zero_restored_nonzero"
        else:
            rel = float(d.norm()) / wn
            zero_norm = None
        cos = float((w * r).sum()) / (wn * rn) if wn > 0 and rn > 0 else None
        s = st["scale"].double()[:, None]
        bound = 0.5 * s * (1 + 1e-6) + 2.0 ** -8 * 1.01 * r.abs() + 1e-38
        row_viol = int(((d.abs() > bound).any(dim=1)).sum())
        row_ratio = float((d.abs() / bound).amax())
        wz = w.abs().amax(dim=1) == 0
        zero_rows = int(wz.sum())
        zero_rows_nonzero = int((wz & (r.abs().amax(dim=1) > 0)).sum())
        o32, r32 = snap[name].float(), params[name].detach().float()
        # scale の丸め異常の影響: 候補と同じ演算の診断経路と最小修正版を同じ原重みで比べる。
        wb = snap[name].to("cuda")
        c0, s0, r0 = pc.diag_quant_dequant(torch, wb, "int8", False)
        c1, s1, r1 = pc.diag_quant_dequant(torch, wb, "int8", True)
        amax = wb.float().abs().amax(dim=1)
        correct = torch.where(amax > 0, (amax.double() / 127).float(), torch.ones_like(amax))
        rec = {
            "name": name, "layer": _layer_index(name), "shape": list(w.shape),
            "rel_l2": rel, "cosine": cos,
            "mean_abs_error": float(d.abs().mean()), "max_abs_error": float(d.abs().max()),
            "code_zero_rate": st["zero"] / st["numel"],
            "saturation_rate": st["saturated"] / st["numel"],
            "clipped_count": st["clipped"],
            "original_nan": int(o32.isnan().sum()), "original_inf": int(o32.isinf().sum()),
            "restored_nan": int(r32.isnan().sum()), "restored_inf": int(r32.isinf().sum()),
            "zero_rows": zero_rows, "zero_rows_restored_nonzero": zero_rows_nonzero,
            "rows_exceeding_error_bound": row_viol, "max_error_over_bound": row_ratio,
            "zero_norm_status": zero_norm,
            "scale_rows_not_correctly_rounded": int((st["scale"].to("cuda") != correct).sum()),
            "rows": int(w.shape[0]),
            "diagnostic_path_matches_candidate": bool(
                torch.equal(r0, params[name].detach()) and torch.equal(s0.flatten(), st["scale"].to("cuda"))),
            "minimal_fix_scale_rows_changed": int((s0 != s1).sum()),
            "minimal_fix_codes_changed": int((c0 != c1).sum()),
            "minimal_fix_restored_changed": int((r0 != r1).sum()),
        }
        del wb, c0, s0, r0, c1, s1, r1, amax, correct
        reasons = []
        if rec["original_nan"] or rec["original_inf"] or rec["restored_nan"] or rec["restored_inf"]:
            reasons.append("non-finite values")
        if zero_rows_nonzero:
            reasons.append("zero row became nonzero")
        if row_viol:
            reasons.append("row error exceeds FP32 half-step plus BF16 rounding")
        if rel is None or rel > pc.REL_L2_OUTLIER:
            reasons.append("relative L2 above 5% or undefined")
        if reasons:
            anomalies.append({"name": name, "layer": rec["layer"], "reasons": reasons})
        tensors.append(rec)
        del w, r, d, s, bound, o32, r32
    target_diff = {
        "applied_minus_expected": sorted(set(applied) - set(expected)),
        "expected_minus_applied": sorted(set(expected) - set(applied)),
        "changed_minus_applied": sorted(set(changed) - set(applied)),
        "applied_minus_changed": sorted(set(applied) - set(changed)),
    }
    for key, names in target_diff.items():
        for n in names:
            anomalies.append({"name": n, "layer": _layer_index(n), "reasons": [f"target set: {key}"]})
    layers = [a["layer"] for a in anomalies if a["layer"] is not None]
    first_layer = min(layers) if layers else None
    rels = sorted(t["rel_l2"] for t in tensors if t["rel_l2"] is not None)
    pc.restore(torch, model, snap)
    measurements = {
        "kind": "full_audit",
        "apply_path": "candidate_quant._quantize_once (QWEN_QUANT_SCHEME=INT8, QWEN_QUANT_CLASS "
                      "unset = all, no exclusions; in_proj_a/in_proj_b included)",
        "expected_targets_method": "every torch.nn.Linear under model.model.layers enumerated "
                                   "from the module tree (independent of _QUANT_TARGETS)",
        "expected_count": len(expected),
        "applied_count": len(applied),
        "unique_measured": len({t["name"] for t in tensors}),
        "changed_parameter_count": len(changed),
        "candidate_counts": info["counts"],
        "target_diff": target_diff,
        "second_call_unchanged": second_call_unchanged,
        "definitions": {
            "rel_l2": "||W-R||_2/||W||_2 in FP64; if ||W||=0 then 0 when ||R||=0 else null "
                      "(zero_norm_status records which)",
            "cosine": "<W,R>/(||W|| ||R||) in FP64; null if either norm is 0",
            "saturation_rate": "fraction of codes with abs(code)=127",
            "clipped_count": "elements whose round(w/scale) was changed by clamp(-127,127); "
                             "distinct from saturation",
            "row_error_bound": "|w-r| <= 0.5*scale(FP32)*(1+1e-6) + 1.01*2^-8*|r| per element",
        },
        "summary": {"rel_l2_min": rels[0], "rel_l2_median": rels[len(rels) // 2],
                    "rel_l2_max": rels[-1],
                    "total_clipped": sum(t["clipped_count"] for t in tensors),
                    "total_zero_rows": sum(t["zero_rows"] for t in tensors),
                    "total_rows": sum(t["rows"] for t in tensors),
                    "total_scale_rows_not_correctly_rounded": sum(
                        t["scale_rows_not_correctly_rounded"] for t in tensors),
                    "total_minimal_fix_codes_changed": sum(
                        t["minimal_fix_codes_changed"] for t in tensors),
                    "total_minimal_fix_restored_changed": sum(
                        t["minimal_fix_restored_changed"] for t in tensors),
                    "all_diagnostic_paths_match_candidate": all(
                        t["diagnostic_path_matches_candidate"] for t in tensors)},
        "scale_rounding_note": (
            "CUDA computes tensor / Python-scalar as a multiply by the FP32 reciprocal, so "
            "amax/127 can differ by 1 ulp from the correctly rounded FP32 quotient. Recorded "
            "here, not counted as an anomaly class of this audit; see check-fixed/* and "
            "int8-fixed/* for the minimal fix (FP32 tensor divisor)."),
        "anomalies": anomalies,
        "tensors": tensors,
        "environment": env,
    }
    return pc.record(
        TASK, "int8/full-audit",
        scheme="INT8 symmetric (candidate, no exclusions)",
        targets=["all nn.Linear weights in model.model.layers (linear_attn 5, self_attn 4, mlp 3)"],
        exclusions=[],
        compute_precision="scale FP32, codes INT8, dequant FP32 -> BF16",
        scaling_method="per-output-channel symmetric absmax, scale=max|w|/127, zero row scale=1",
        memory=None, speed=None,
        first_anomalous_layer=first_layer,
        hypothesis="The original no-exclusion INT8 application touches exactly the 186 linear "
                   "weights and each round trip is explained by FP32 half-step plus BF16 rounding",
        measurements=measurements,
        verdict="pass" if not anomalies and len(tensors) == 186 and second_call_unchanged
        else "fail",
        null_reasons={
            "teacher_forced_ppl": NULL_QUALITY, "degradation_ratio": NULL_QUALITY,
            "ce_increase": NULL_QUALITY, "memory": NULL_MEMORY, "speed": NULL_SPEED,
            "first_anomalous_layer": "no anomalies found",
        },
    )


# ---------------------------------------------------------------- (c) 品質
QUALITY_CONDITIONS = [
    # (test_id, 適用方法, クラス, 必須か)
    ("int8/excl/deltanet", "excl", ("deltanet",), True),
    ("int8/excl/attention", "excl", ("attention",), True),
    ("int8/excl/all", "excl", ("attention", "ffn", "deltanet"), True),
    # 追加 ID: 除外効果の同条件比較
    ("int8/excl/ffn", "excl", ("ffn",), False),
    ("int8/noexcl/deltanet", "candidate", "deltanet", False),
    ("int8/noexcl/all", "candidate", "all", False),
    # 追加 ID: scale 丸め異常の最小修正版での同条件比較
    ("int8-fixed/excl/deltanet", "excl-fixed", ("deltanet",), False),
    ("int8-fixed/excl/attention", "excl-fixed", ("attention",), False),
    ("int8-fixed/excl/all", "excl-fixed", ("attention", "ffn", "deltanet"), False),
]


def run_quality(torch, module, model, tokenizer, snap, env):
    records = []
    pc.restore(torch, model, snap)
    items, ref_meta = pc.build_reference(torch, model, tokenizer)
    started = time.perf_counter()
    control = pc.teacher_forced(torch, model, items, shifts=True)
    ctrl_ce = control["ce"]
    base_null = {"memory": NULL_MEMORY, "speed": NULL_SPEED,
                 "first_anomalous_layer": "not localized in T1 (layer localization is T2)"}

    def quality_record(test_id, scheme, targets, exclusions, result, applied, extra, hypothesis,
                       verdict=None):
        q = pc.quality_numbers(result["ce"], ctrl_ce)
        measurements = {
            "kind": "quality",
            "ce": result["ce"], "control_ce": ctrl_ce, "nll_sum": result["nll_sum"],
            "token_count": result["token_count"],
            "teacher_forced_argmax_agreement": result["argmax_agreement"],
            "per_prompt": result["per_prompt"],
            "reference_ids_sha256": ref_meta["reference_ids_sha256"],
            "input_ids_sha256": ref_meta["input_ids_sha256"],
            "holdout_file_sha256": ref_meta["holdout_file_sha256"],
            "scoring": "one forward over input+ref[:-1]; logits at positions P-1..P+62 score "
                       "ref[0..63]; CE = sum NLL / count; PPL = exp(CE); "
                       "ratio = exp(CE - control CE); pass iff unrounded ratio <= 1.03",
            "applied_names": applied,
            "applied_count": len(applied),
            "environment": env,
        }
        measurements.update(extra)
        return pc.record(
            TASK, test_id, scheme=scheme, targets=targets, exclusions=exclusions,
            compute_precision="BF16 model compute (TF32 off); quantized weights dequantized "
                              "FP32 -> BF16" if applied else "BF16 model compute (TF32 off)",
            scaling_method=("per-output-channel symmetric absmax, scale=max|w|/127, zero row "
                            "scale=1" if applied else "none"),
            teacher_forced_ppl=q["teacher_forced_ppl"], degradation_ratio=q["degradation_ratio"],
            ce_increase=q["ce_increase"], memory=None, speed=None, first_anomalous_layer=None,
            hypothesis=hypothesis, measurements=measurements,
            verdict=verdict or q["verdict"], null_reasons=base_null,
        )

    records.append(quality_record(
        "control/bf16", "BF16 (unquantized)", [], [], control, [],
        {"reference": ref_meta, "shift_check": control["shift_check"],
         "exclusion_check": pc.exclusion_check(torch, model, snap, [])},
        "Unmodified BF16 defines the control CE for the fixed reference"))

    for test_id, how, classes, required in QUALITY_CONDITIONS:
        pc.restore(torch, model, snap)
        if how in ("excl", "excl-fixed"):
            names = pc.class_target_names(model, classes)
            fn = pc.make_fixed_quant_dequant(torch) if how == "excl-fixed" else None
            with pc.patched_quant(module, fn):
                applied = pc.apply_quant(torch, module, model, names, "int8")
            expected = names
            path = ("protocol_common.make_fixed_quant_dequant (minimal fix: FP32 tensor divisor "
                    "for scale) on explicit target list" if fn else
                    "candidate_quant._quant_dequant on explicit target list")
            excl = pc.EXCLUSIONS
            targets = [f"{pc.CLASS_TARGETS[c][0]}.{{{','.join(pc.CLASS_TARGETS[c][1])}}}.weight"
                       for c in classes]
        else:
            os.environ["QWEN_QUANT_SCHEME"] = "INT8"
            os.environ["QWEN_QUANT_CLASS"] = classes
            module._quantize_once(model)
            applied = sorted(model.__dict__["_qwen_quant"]["names"])
            owners = {"deltanet": ("linear_attn",), "all": ("linear_attn", "self_attn", "mlp")}
            expected = sorted(
                f"{n}.weight" for n, m in model.model.layers.named_modules(prefix="model.layers")
                if isinstance(m, torch.nn.Linear) and n.split(".")[3] in owners[classes])
            path = f"candidate_quant._quantize_once (QWEN_QUANT_CLASS={classes}, no exclusions)"
            excl = ["norm", "embed_tokens", "lm_head", "A_log", "dt_bias", "conv1d", "bias "
                    "(not linear weights; in_proj_a/in_proj_b are quantized)"]
            targets = [f"candidate class {classes} (includes in_proj_a/in_proj_b)"
                       if classes != "all" else "all 186 linear weights"]
        ex = pc.exclusion_check(torch, model, snap, applied)
        result = pc.teacher_forced(torch, model, items)
        integrity = (sorted(applied) == expected and ex["unchanged_parameters_identical"]
                     and not ex["applied_but_unchanged"])
        records.append(quality_record(
            test_id, "INT8 symmetric", targets, excl, result, sorted(applied),
            {"apply_path": path, "required": required, "expected_names_match": sorted(applied)
             == expected, "expected_count": len(expected), "exclusion_check": ex},
            f"INT8 on {test_id.split('/')[-1]} keeps teacher-forced degradation within 1.03",
            verdict=None if integrity else "fail"))

    pc.restore(torch, model, snap)
    repeat = pc.teacher_forced(torch, model, items)
    rec = quality_record(
        "control/bf16-repeat", "BF16 (unquantized)", [], [], repeat, [],
        {"repeat_of": "control/bf16", "ce_difference": repeat["ce"] - ctrl_ce,
         "nll_sum_difference": repeat["nll_sum"] - control["nll_sum"],
         "run_after_all_conditions_and_restore": True,
         "exclusion_check": pc.exclusion_check(torch, model, snap, [])},
        "An independent unmodified BF16 rerun reproduces the control CE exactly",
        verdict="pass" if repeat["ce"] == ctrl_ce else "fail")
    records.append(rec)
    for r in records:
        r["measurements"]["quality_wall_s_total"] = time.perf_counter() - started
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", required=True, help="temporary sys.prefix (hf-home symlink)")
    parser.add_argument("--hf-home", required=True, help="existing HF cache to read")
    parser.add_argument("--only", default="checks,audit,quality")
    args = parser.parse_args()
    pc.setup_prefix(args.prefix, args.hf_home)
    module, cand_sha = pc.load_candidate()
    torch = module.torch
    torch.backends.cuda.matmul.allow_tf32 = False
    env = pc.environment(torch, module, cand_sha)
    parts = args.only.split(",")
    records = []
    if "checks" in parts:
        records += run_checks(torch, module, env)
        records += run_checks(torch, module, env, fixed=True)
        print(f"checks: {sum(r['verdict'] == 'pass' for r in records)}/{len(records)} pass",
              file=sys.stderr)
    if "audit" in parts or "quality" in parts:
        model, tokenizer = module.load_model_and_tokenizer()
        snap = pc.snapshot(model)
        if "audit" in parts:
            audit = run_full_audit(torch, module, model, snap, env)
            print(f"audit: {audit['verdict']} anomalies={len(audit['measurements']['anomalies'])}",
                  file=sys.stderr)
            records.append(audit)
        if "quality" in parts:
            q = run_quality(torch, module, model, tokenizer, snap, env)
            for r in q:
                print(f"{r['test_id']}: CE={r['measurements']['ce']:.6f} "
                      f"ratio={r['degradation_ratio']:.6f} {r['verdict']}", file=sys.stderr)
            records += q
    total = pc.write_protocol(records, TASK)
    print(f"wrote {len(records)} T1 records ({total} total) to {pc.PROTOCOL_PATH}", file=sys.stderr)


if __name__ == "__main__":
    main()
