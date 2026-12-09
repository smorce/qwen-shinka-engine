"""量子化プロトコル（T1/T2）の共通部品。

- 候補 candidate_quant.py を評価器と同じく無加工で compile/exec して読み込む。
- 候補の _quant_dequant / _quantize_once の実行を TorchFunctionMode で観測し、
  量子化コード・scale・演算の dtype を記録する（候補ソースは変更しない）。
- 同じ規約の診断用量子化（INT8 / FP8 E4M3FN / FP8 E5M2）と、純 Python の期待値計算。
- BF16 参照継続の生成と、固定参照に対する teacher forcing の CE 採点。
- QUANT_PROTOCOL.json の1試験1要素レコードの組み立て。

このモジュールは torch を使う。検証コマンド protocol_validate.py は標準ライブラリのみで動き、
このモジュールを読み込まない。
"""

import hashlib
import importlib.util
import json
import math
import os
import platform
import struct
import sys
from pathlib import Path

TASK_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_DIR.parents[1]
CANDIDATE_PATH = TASK_DIR / "candidate_quant.py"
HOLDOUT_PATH = TASK_DIR / "prompts_holdout.json"
EVALUATE_PATH = TASK_DIR / "evaluate.py"
PROTOCOL_PATH = TASK_DIR / "QUANT_PROTOCOL.json"

# 判定閾値（丸め前の劣化比で比較する）。
MAX_DEGRADATION_RATIO = 1.03
REL_L2_OUTLIER = 0.05

# 量子化形式ごとの最大コードと、候補の scheme 名（None は候補が未対応）。
FORMATS = {
    "int8": {"max_code": 127.0, "candidate_scheme": "INT8", "label": "INT8 symmetric"},
    "fp8-e4m3fn": {"max_code": 448.0, "candidate_scheme": "FP8", "label": "FP8 E4M3FN"},
    "fp8-e5m2": {"max_code": 57344.0, "candidate_scheme": None, "label": "FP8 E5M2"},
}

# 除外条件で量子化するクラス（weight のみ）。in_proj_a / in_proj_b は除外。
CLASS_TARGETS = {
    "attention": ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
    "ffn": ("mlp", ("gate_proj", "up_proj", "down_proj")),
    "deltanet": ("linear_attn", ("in_proj_qkv", "in_proj_z", "out_proj")),
}
EXCLUSIONS = [
    "A_log", "dt_bias", "conv1d", "in_proj_a", "in_proj_b",
    "all norm weights", "embed_tokens", "lm_head", "all bias",
]


# ---------------------------------------------------------------- 実行環境
def setup_prefix(prefix, hf_home_source):
    """候補が HF_HOME を sys.prefix/hf-home に固定するため、一時 prefix を用意する。

    hf-home は既存キャッシュへのシンボリックリンクで、オフライン読み取りのみに使う。
    """
    prefix = Path(prefix).resolve()
    prefix.mkdir(parents=True, exist_ok=True)
    link = prefix / "hf-home"
    if not link.exists():
        link.symlink_to(Path(hf_home_source).resolve())
    sys.prefix = str(prefix)
    os.environ["HF_HUB_OFFLINE"] = "1"
    return prefix


def load_candidate(path=CANDIDATE_PATH, name="qwen_candidate_protocol"):
    """評価器と同じく、候補ソースを無加工で compile/exec してモジュールにする。"""
    path = Path(path).resolve()
    source = path.read_bytes()
    spec = importlib.util.spec_from_loader(name, loader=None)
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module, hashlib.sha256(source).hexdigest()


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_json(obj):
    """区切りを固定した JSON の SHA-256（T2 との照合用の正規形）。"""
    data = json.dumps(obj, separators=(",", ":"), ensure_ascii=True, sort_keys=False)
    return hashlib.sha256(data.encode("ascii")).hexdigest()


def environment(torch, module, candidate_sha):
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
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "model_id": module.MODEL_ID,
        "model_revision": module.MODEL_REVISION,
        "candidate_sha256": candidate_sha,
        "evaluate_sha256": sha256_file(EVALUATE_PATH),
        "holdout_sha256": sha256_file(HOLDOUT_PATH),
        "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"),
    }


# ---------------------------------------------------------------- 純 Python の浮動小数点
def f32(x):
    """FP32 への最近接偶数丸め（C の double→float 変換）。"""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bf16(x):
    """FP32 値を BF16 に最近接偶数丸めする。"""
    bits = struct.unpack("<I", struct.pack("<f", f32(x)))[0]
    rounding = 0x7FFF + ((bits >> 16) & 1)
    bits = ((bits + rounding) >> 16) << 16
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def _fp8_values(exp_bits, man_bits, bias, finite_only_fn):
    values = []
    for e in range(2 ** exp_bits):
        for m in range(2 ** man_bits):
            if not finite_only_fn(e, m):
                continue
            if e == 0:
                v = m / 2 ** man_bits * 2.0 ** (1 - bias)
            else:
                v = (1 + m / 2 ** man_bits) * 2.0 ** (e - bias)
            values.append((v, m))
    return values


# E4M3FN は e=15,m=7 のみ NaN、E5M2 は e=31 が Inf/NaN。
_FP8_TABLES = {
    "fp8-e4m3fn": _fp8_values(4, 3, 7, lambda e, m: not (e == 15 and m == 7)),
    "fp8-e5m2": _fp8_values(5, 2, 15, lambda e, m: e != 31),
}


def fp8_round(x, fmt):
    """有限範囲内の値を FP8 に最近接偶数丸めする（同距離なら仮数の最下位ビットが 0 の側）。"""
    sign = -1.0 if x < 0 else 1.0
    a = abs(x)
    best = None
    for v, m in _FP8_TABLES[fmt]:
        key = (abs(v - a), m & 1)
        if best is None or key < best[0]:
            best = (key, v)
    return sign * best[1]


def expected_quant(rows, fmt):
    """純 Python で、行ごとの scale・符号付きコード・BF16 復元値の期待値を求める。"""
    max_code = FORMATS[fmt]["max_code"]
    scales, codes, restored = [], [], []
    for row in rows:
        amax = max(abs(v) for v in row)
        s = f32(amax / max_code) if amax > 0 else 1.0
        row_codes = []
        for v in row:
            x = f32(v / s)
            x = max(-max_code, min(max_code, x))
            if fmt == "int8":
                c = float(round(x))  # Python の round は最近接偶数丸め
            else:
                c = fp8_round(x, fmt)
            row_codes.append(c)
        scales.append(s)
        codes.append(row_codes)
        restored.append([bf16(f32(c * s)) for c in row_codes])
    return scales, codes, restored


# ---------------------------------------------------------------- 固定入力
# 5x7 の非正方行列。行間で桁が違い、符号付き端点・ゼロ行・形式別の精度行を含む。
# すべて BF16 で正確に表せる値。
BASE_ROWS = [
    [2 ** -9, -3 * 2 ** -10, 2 ** -10, -2 ** -7, 3 * 2 ** -9, 0.0, -2 ** -11],  # 負の端点のみ
    [1.5, -1.5, 0.25, -0.75, 1.0, 0.125, -0.0625],  # 正負両端点
    [0.0] * 7,  # ゼロ行
    [96.0, -40.0, 12.5, -7.25, 3.0, -0.5, 64.0],  # 正の端点、桁が大きい
]
# scale がちょうど 1 になる行。INT8 は偶数丸め、FP8 は非整数の保持と FP8 偶数丸めを見る。
PRECISION_ROWS = {
    "int8": [127.0, 2.5, 3.5, -2.5, 0.375, -1.5, 126.5],
    "fp8-e4m3fn": [448.0, 0.5, 1.75, -3.25, 0.3125, 1.0625, 1.1875],
    "fp8-e5m2": [57344.0, 0.5, 1.5, -3.0, 0.375, 1.125, 1.375],
}
# 精度行の期待コード（手計算。expected_quant の結果と一致することも確認する）。
PRECISION_EXPECTED_CODES = {
    "int8": [127.0, 2.0, 4.0, -2.0, 0.0, -2.0, 126.0],
    "fp8-e4m3fn": [448.0, 0.5, 1.75, -3.25, 0.3125, 1.0, 1.25],
    "fp8-e5m2": [57344.0, 0.5, 1.5, -3.0, 0.375, 1.0, 1.5],
}


def fixed_rows(fmt):
    return [list(r) for r in BASE_ROWS] + [list(PRECISION_ROWS[fmt])]


# ---------------------------------------------------------------- 量子化（観測と診断）
def make_tracer(torch):
    """候補の量子化関数内の torch 演算を記録する TorchFunctionMode を返す。"""
    from torch.overrides import TorchFunctionMode

    quant_dtypes = {torch.int8, torch.float8_e4m3fn, torch.float8_e5m2}

    class Tracer(TorchFunctionMode):
        def __init__(self, on_codes=None):
            super().__init__()
            self.ops = []
            self.calls = []  # 量子化呼び出しごとの観測
            self.on_codes = on_codes
            self._pending = {}

        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            out = func(*args, **kwargs)
            name = getattr(func, "__name__", str(func))
            if isinstance(out, torch.Tensor):
                self.ops.append((name, str(out.dtype)))
            p = self._pending
            if func is torch.where and isinstance(out, torch.Tensor):
                p.clear()
                p["scale"] = out.detach()
            elif name in ("div", "__truediv__") and "scale" in p and isinstance(out, torch.Tensor):
                p["quotient"] = out.detach()
            elif func is torch.round:
                p["rounded"] = True
            elif func is torch.clamp:
                p["clamp_in"] = args[0].detach()
                p["clamp_out"] = out.detach()
            elif name == "to" and isinstance(out, torch.Tensor) and out.dtype in quant_dtypes:
                p["codes"] = out.detach()
            elif (name == "to" and isinstance(out, torch.Tensor) and out.dtype == torch.bfloat16
                  and "codes" in p):
                p["restored"] = out.detach()
                call = dict(p)
                p.clear()
                if self.on_codes is not None:
                    call = self.on_codes(call)
                self.calls.append(call)
            return out

    return Tracer


def diag_quant_dequant(torch, weight, fmt, fixed=False):
    """候補と同じ規約の診断用経路（E5M2 を含む）。codes, scale, restored を返す。

    出力チャネル（行）ごとに scale=max|w|/max_code を FP32 で求め、ゼロ行は 1。
    INT8 は w/scale を整数丸めして ±127 にクリップ、FP8 は整数丸めせずクリップ後に FP8 変換。
    復元は code(FP32)×scale(FP32) を一度だけ計算して BF16 に丸める。
    fixed=False は候補と同じ演算（CUDA では Python スカラーでの除算が FP32 逆数の乗算になる）、
    fixed=True は除数をテンソルにした最小修正版（正しく丸めた FP32 除算）。
    """
    max_code = FORMATS[fmt]["max_code"]
    w = weight.float()
    amax = w.abs().amax(dim=1, keepdim=True)
    divisor = torch.full_like(amax, max_code) if fixed else max_code
    scale = torch.where(amax > 0, amax / divisor, torch.ones_like(amax))
    if fmt == "int8":
        codes = torch.clamp(torch.round(w / scale), -max_code, max_code).to(torch.int8)
    else:
        dtype = torch.float8_e4m3fn if fmt == "fp8-e4m3fn" else torch.float8_e5m2
        codes = torch.clamp(w / scale, -max_code, max_code).to(dtype)
    restored = (codes.float() * scale).to(torch.bfloat16)
    return codes, scale, restored


def make_fixed_quant_dequant(torch):
    """候補の _quant_dequant の最小修正版（scale の除数を Python スカラーから FP32 テンソルへ）。

    候補ソースは変更せず、診断時だけ module._quant_dequant をこの関数に差し替える。
    """
    def _quant_dequant(weight, scheme):
        w = weight.float()
        amax = w.abs().amax(dim=1, keepdim=True)
        if scheme == "INT8":
            scale = amax / torch.full_like(amax, 127)
            scale = torch.where(amax > 0, scale, torch.ones_like(scale))
            q = torch.clamp(torch.round(w / scale), -127, 127).to(torch.int8)
        elif scheme == "FP8":
            fmax = torch.finfo(torch.float8_e4m3fn).max
            scale = amax / torch.full_like(amax, fmax)
            scale = torch.where(amax > 0, scale, torch.ones_like(scale))
            q = torch.clamp(w / scale, -fmax, fmax).to(torch.float8_e4m3fn)
        else:
            raise ValueError(f"Unknown quantization scheme: {scheme}")
        return (q.float() * scale).to(torch.bfloat16)

    return _quant_dequant


class patched_quant:
    """with 文の間だけ module._quant_dequant を差し替える（fn=None なら何もしない）。"""

    def __init__(self, module, fn):
        self.module, self.fn = module, fn

    def __enter__(self):
        self.saved = self.module._quant_dequant
        if self.fn is not None:
            self.module._quant_dequant = self.fn
        return self

    def __exit__(self, *exc):
        self.module._quant_dequant = self.saved
        return False


def candidate_quant_dequant_observed(torch, module, weight, fmt):
    """候補の _quant_dequant を実行し、観測した codes/scale/clamp と演算列を返す。"""
    Tracer = make_tracer(torch)
    with Tracer() as tracer:
        restored = module._quant_dequant(weight, FORMATS[fmt]["candidate_scheme"])
    if len(tracer.calls) != 1:
        raise RuntimeError(f"Expected one observed quantization call, got {len(tracer.calls)}")
    call = tracer.calls[0]
    call["returned"] = restored
    call["ops"] = tracer.ops
    return call


def tensor_list(t):
    return [[float(v) for v in row] for row in t.detach().float().cpu().tolist()]


# ---------------------------------------------------------------- 実モデル上の適用
def snapshot(model):
    return {name: p.detach().to("cpu", copy=True) for name, p in model.named_parameters()}


def restore(torch, model, snap):
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(snap[name].to(p.device))
    model.__dict__.pop("_qwen_quant", None)


def class_target_names(model, classes):
    """クラス定義から量子化対象の weight 名をモデル構造に沿って列挙する。"""
    names = []
    for name, _ in model.named_parameters():
        for cls in classes:
            owner, projs = CLASS_TARGETS[cls]
            if any(name.endswith(f".{owner}.{proj}.weight") for proj in projs):
                names.append(name)
    return sorted(names)


def apply_quant(torch, module, model, names, fmt):
    """候補の _quant_dequant（実際の変換）を指定の weight にだけ適用する。"""
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name in names:
            p = params[name]
            p.data.copy_(module._quant_dequant(p.data, FORMATS[fmt]["candidate_scheme"]))
    return list(names)


def exclusion_check(torch, model, snap, applied):
    """適用外の全パラメータが BF16 原値・原 dtype のままかを確かめる。"""
    applied = set(applied)
    changed_outside, dtype_changed, changed_inside_missing = [], [], []
    groups = {}
    for name, p in model.named_parameters():
        orig = snap[name]
        cur = p.detach().cpu()
        same = cur.dtype == orig.dtype and torch.equal(cur, orig)
        if name in applied:
            if same:
                changed_inside_missing.append(name)
            continue
        if cur.dtype != orig.dtype:
            dtype_changed.append(name)
        if not same:
            changed_outside.append(name)
        key = exclusion_group(name)
        g = groups.setdefault(key, {"count": 0, "identical": 0, "dtypes": set()})
        g["count"] += 1
        g["identical"] += int(same)
        g["dtypes"].add(str(cur.dtype))
    for g in groups.values():
        g["dtypes"] = sorted(g["dtypes"])
    # lm_head は embed_tokens と共有のため named_parameters に現れない。明示的に確かめる。
    head = model.lm_head.weight.detach()
    embed = model.model.embed_tokens.weight
    head_same = torch.equal(head.cpu(), snap["model.embed_tokens.weight"])
    groups["lm_head"] = {
        "count": 1, "identical": int(head_same), "dtypes": [str(head.dtype)],
        "tied_to_embed_tokens": head.data_ptr() == embed.data_ptr(),
    }
    if "bias" not in groups:
        biases = [n for n, _ in model.named_parameters() if n.endswith(".bias")]
        groups["bias"] = {"count": len(biases), "identical": len(biases), "dtypes": [],
                          "note": "the model has no bias parameters"}
    if not head_same:
        changed_outside.append("lm_head.weight")
    return {
        "unchanged_parameters_identical": not changed_outside and not dtype_changed,
        "changed_outside_targets": changed_outside,
        "dtype_changed": dtype_changed,
        "applied_but_unchanged": changed_inside_missing,
        "groups": dict(sorted(groups.items())),
    }


def exclusion_group(name):
    """除外リストのどの項目に当たるかを名前から分類する。"""
    if name.endswith(".bias"):
        return "bias"
    for key in ("A_log", "dt_bias", "conv1d", "in_proj_a", "in_proj_b", "embed_tokens"):
        if key in name:
            return key
    if name.startswith("lm_head"):
        return "lm_head"
    if "norm" in name.split(".")[-2] or name.split(".")[-2].endswith("norm"):
        return "norm"
    for cls, (owner, projs) in CLASS_TARGETS.items():
        if any(f".{owner}.{proj}." in name for proj in projs):
            return f"{cls}_not_applied"
    return "other"


# ---------------------------------------------------------------- 品質（teacher forcing）
def load_holdout():
    return json.loads(HOLDOUT_PATH.read_text(encoding="utf-8"))


def build_reference(torch, model, tokenizer):
    """評価器と同じ設定で、BF16 greedy の固定参照継続をホールドアウト全件から作る。"""
    holdout = load_holdout()
    steps = holdout["max_new_tokens"]
    items = []
    for prompt in holdout["prompts"]:
        ids = tokenizer(prompt["text"], return_tensors="pt").input_ids.to("cuda")
        length = ids.shape[1]
        if not 128 <= length <= 512:
            raise ValueError(f"Holdout prompt {prompt['id']} has {length} tokens; expected 128-512.")
        out = model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=steps,
            do_sample=False, use_cache=True, eos_token_id=None,
            pad_token_id=tokenizer.pad_token_id, return_dict_in_generate=True,
        )
        ref = out.sequences[:, length:].clone()
        if ref.shape != (1, steps):
            raise ValueError("Reference generation did not produce the fixed output length.")
        items.append({"id": prompt["id"], "input_ids": ids, "ref_ids": ref})
    input_lists = [it["input_ids"][0].tolist() for it in items]
    ref_lists = [it["ref_ids"][0].tolist() for it in items]
    meta = {
        "prompt_ids": [it["id"] for it in items],
        "max_new_tokens": steps,
        "input_lengths": [len(x) for x in input_lists],
        "input_ids_sha256": sha256_json(input_lists),
        "reference_ids_sha256": sha256_json(ref_lists),
        "holdout_file_sha256": sha256_file(HOLDOUT_PATH),
        "reference_ids": ref_lists,
        "hash_canonical_form": (
            "sha256 of json.dumps(list of per-prompt token-id lists, separators=(',',':')) "
            "in holdout order"
        ),
        "generation": "HF generate greedy, do_sample=False, use_cache=True, eos_token_id=None, "
                      "attention_mask=ones, pad_token_id=tokenizer.pad_token_id, max_new_tokens=64",
    }
    return items, meta


def teacher_forced(torch, model, items, shifts=False):
    """入力＋参照[:-1] の1回の forward で、位置 P-1..P+62 の logits が参照トークンを採点する。"""
    nll_sum, count, agree = 0.0, 0, 0
    per = []
    shift = {"back_nll": 0.0, "back_count": 0, "forward_nll": 0.0, "forward_count": 0}
    with torch.inference_mode():
        for it in items:
            ids, ref = it["input_ids"], it["ref_ids"]
            p, n = ids.shape[1], ref.shape[1]
            full = torch.cat([ids, ref[:, :-1]], dim=1)
            lp_all = model(input_ids=full).logits[0].float().log_softmax(dim=-1)
            lp = lp_all[p - 1:p - 1 + n]
            tok = -lp.gather(-1, ref[0].unsqueeze(-1)).squeeze(-1).double()
            s = float(tok.sum())
            a = int((lp.argmax(-1) == ref[0]).sum())
            nll_sum += s
            count += int(tok.numel())
            agree += a
            per.append({"id": it["id"], "input_length": p, "first_scored_position": p - 1,
                        "last_scored_position": p - 2 + n, "scored_tokens": int(tok.numel()),
                        "nll_sum": s, "argmax_agreement": a})
            if shifts:
                # 座標合わせの証跡: 1 つずらした採点は NLL が大きく悪化するはず。
                back = lp_all[p - 2:p - 2 + n]
                shift["back_nll"] += float(-back.gather(-1, ref[0].unsqueeze(-1)).double().sum())
                shift["back_count"] += n
                fwd = lp_all[p:p - 1 + n]
                shift["forward_nll"] += float(
                    -fwd.gather(-1, ref[0, :n - 1].unsqueeze(-1)).double().sum())
                shift["forward_count"] += n - 1
            del lp_all, lp
    result = {"nll_sum": nll_sum, "token_count": count, "ce": nll_sum / count,
              "argmax_agreement": agree / count, "per_prompt": per}
    if shifts:
        result["shift_check"] = {
            "aligned_ce": nll_sum / count,
            "logits_one_position_earlier_ce": shift["back_nll"] / shift["back_count"],
            "logits_one_position_later_ce": shift["forward_nll"] / shift["forward_count"],
        }
    return result


def quality_numbers(ce, control_ce):
    """CE から PPL・劣化比・CE 差・判定を求める（判定は丸め前の比で行う）。"""
    ratio = math.exp(ce - control_ce)
    return {
        "teacher_forced_ppl": math.exp(ce),
        "degradation_ratio": ratio,
        "ce_increase": ce - control_ce,
        "verdict": "pass" if ratio <= MAX_DEGRADATION_RATIO else "fail",
    }


# ---------------------------------------------------------------- レコード
FIELDS = (
    "test_id", "scheme", "targets", "exclusions", "compute_precision", "scaling_method",
    "teacher_forced_ppl", "degradation_ratio", "ce_increase", "memory", "speed",
    "first_anomalous_layer", "hypothesis", "measurements", "verdict",
)


def record(task, test_id, **fields):
    rec = {"task": task, "test_id": test_id}
    null_reasons = fields.pop("null_reasons", {})
    for key in FIELDS[1:]:
        rec[key] = fields.pop(key, None)
    if fields:
        raise ValueError(f"Unknown record fields: {sorted(fields)}")
    for key in FIELDS:
        if rec[key] is None and key not in null_reasons:
            raise ValueError(f"Missing null reason for {test_id}: {key}")
    rec["null_reasons"] = {k: v for k, v in null_reasons.items() if rec.get(k) is None}
    return rec


def write_protocol(records, task, path=PROTOCOL_PATH):
    """同じ task・同じ test_id の既存要素だけを置き換え、それ以外の要素は保持する。"""
    existing = []
    replaced = {r["test_id"] for r in records}
    if Path(path).exists():
        existing = [r for r in json.loads(Path(path).read_text(encoding="utf-8"))
                    if not (r.get("task") == task and r.get("test_id") in replaced)]
    data = existing + records
    Path(path).write_text(
        json.dumps(data, indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    return len(data)
