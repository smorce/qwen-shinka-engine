"""Qwen3.5 INT8 量子化の往復監査。

起点コミット（または作業コピー）の candidate_quant.py をそのまま読み込み、
その _quantize_once（内部で _quant_dequant を呼ぶ）を実モデルに適用して、
量子化の入力（BF16 原重み）と実際に置換された BF16 重みを全パラメータで比較する。
独立した量子化の再実装による推計は行わない。

使い方（メイン側 venv の Python を再利用し、sys.prefix を作業コピーの
task/qwen_quant/.venv に設定してから実行する。hf-home は既存キャッシュへの参照）:

  <main>/task/qwen/.venv/bin/python -EBu task/qwen_quant/diagnose_quant.py \
      --prefix task/qwen_quant/.venv --source git:f7a3d29cbb63 \
      --scheme INT8 --out /tmp/audit_int8.json
  # 修正後・クラス別の照合（作業コピーの candidate_quant.py を使う）
  ... --source file:task/qwen_quant/candidate_quant.py --classes attention,ffn,deltanet,all,none

出力 JSON は QUANT_DIAG.json の audit / class_tensor_check の素材になる。
"""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
SPIKE_REL = "task/qwen_quant/candidate_quant.py"

# 期待する対象（owner, 名前, 層あたり件数の根拠となる層種別）。
EXPECTED = {"self_attn": 24, "mlp": 72, "linear_attn": 90}
CLASS_OF_OWNER = {"self_attn": "attention", "mlp": "ffn", "linear_attn": "deltanet"}
NORMAL_RANGE = (0.003, 0.02)
OUTLIER = 0.05


def _load_source(spec):
    """'git:<rev>' または 'file:<path>' から候補ソースのバイト列を得る。"""
    kind, _, value = spec.partition(":")
    if kind == "git":
        data = subprocess.run(
            ["git", "-C", str(ROOT), "show", f"{value}:{SPIKE_REL}"],
            check=True, capture_output=True,
        ).stdout
        # triton.jit は inspect でソースを読むため、一時ファイルへ書き出してから実行する。
        tmp = Path(os.environ.get("TMPDIR", "/tmp")) / f"qwen_audit_{value}_candidate_quant.py"
        tmp.write_bytes(data)
        return data, str(tmp)
    if kind == "file":
        path = Path(value).resolve()
        return path.read_bytes(), str(path)
    raise ValueError(f"Unknown source spec: {spec}")


def _exec_candidate(source, origin):
    """評価器と同じく、ソースを無加工で compile/exec してモジュールにする。"""
    spec = importlib.util.spec_from_loader("qwen_candidate_audit", loader=None)
    module = importlib.util.module_from_spec(spec)
    module.__file__ = origin
    sys.modules[spec.name] = module
    exec(compile(source, origin, "exec"), module.__dict__)
    return module


def _owner_class(name):
    for owner, cls in CLASS_OF_OWNER.items():
        if f".{owner}." in name:
            return owner, cls
    return None, None


def _rel_frobenius(original, restored):
    """FP64 でノルムを集計した相対 Frobenius 誤差と状態を返す。"""
    w = original.double()
    r = restored.double()
    num = float(torch.linalg.vector_norm(w - r))
    den = float(torch.linalg.vector_norm(w))
    if den == 0.0:
        if float(torch.linalg.vector_norm(r)) == 0.0:
            return 0.0, "both_zero"
        return None, "anomaly_original_zero_restored_nonzero"
    return num / den, "ok"


def _row_checks(original, restored):
    """出力チャネル（行）軸でのスケール適用を、置換後の重みだけから確かめる。

    行ごとの対称量子化なら、各行の max|W復元| は max|W| に BF16 丸め程度で一致し、
    行ごとの誤差は行のスケール max|W|/127 の半分程度に収まる。
    列軸で量子化されていれば行の最大値が別の値に潰れ、行誤差の上限が崩れる。
    """
    w = original.float()
    r = restored.float()
    amax_w = w.abs().amax(dim=1)
    amax_r = r.abs().amax(dim=1)
    nz = amax_w > 0
    rel_amax = ((amax_r - amax_w).abs() / amax_w.clamp_min(1e-30))[nz]
    # 行ごとの最大絶対誤差を行スケールの単位で表す（理論上は 0.5 + BF16 丸め）。
    step = (amax_w / 127).clamp_min(1e-30)
    max_err_in_steps = ((w - r).abs().amax(dim=1) / step)[nz]
    zero_rows = int((~nz).sum())
    zero_rows_restored_nonzero = int(((~nz) & (amax_r > 0)).sum())
    return {
        "max_rel_row_amax_mismatch": float(rel_amax.max()) if rel_amax.numel() else 0.0,
        "max_row_error_in_int8_steps": float(max_err_in_steps.max()) if max_err_in_steps.numel() else 0.0,
        "zero_rows": zero_rows,
        "zero_rows_restored_nonzero": zero_rows_restored_nonzero,
    }


def _snapshot(model):
    return {name: p.detach().to("cpu", copy=True) for name, p in model.named_parameters()}


def _restore(model, snap):
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(snap[name].to(p.device))
    model.__dict__.pop("_qwen_quant", None)


def _linear_inventory(model):
    """nn.Linear の全モジュールを列挙し、形状が [out_features, in_features] か確かめる。"""
    items = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            w = module.weight
            items.append({
                "module": name,
                "shape": list(w.shape),
                "out_in_layout": list(w.shape) == [module.out_features, module.in_features],
                "bias": module.bias is not None,
            })
    return items


def _apply_and_compare(module, model, snap, scheme, quant_class=None):
    """候補の _quantize_once を通し、全パラメータについて置換前後を比較する。"""
    os.environ["QWEN_QUANT_SCHEME"] = scheme
    if quant_class is None:
        os.environ.pop("QWEN_QUANT_CLASS", None)
    else:
        os.environ["QWEN_QUANT_CLASS"] = quant_class
    ptrs = {name: p.data_ptr() for name, p in model.named_parameters()}
    module._quantize_once(model)
    info = model.__dict__.get("_qwen_quant", {})
    changed, records, ptr_moved = [], [], []
    for name, p in model.named_parameters():
        if p.data_ptr() != ptrs[name]:
            ptr_moved.append(name)
        original = snap[name]
        restored = p.detach().to("cpu")
        if torch.equal(original, restored):
            continue
        changed.append(name)
    for name in changed:
        p = dict(model.named_parameters())[name]
        original = snap[name].to(p.device)
        restored = p.detach()
        err, status = _rel_frobenius(original, restored)
        owner, cls = _owner_class(name)
        rec = {
            "name": name,
            "shape": list(p.shape),
            "class": cls,
            "rel_frobenius_error": err,
            "status": status,
        }
        if p.ndim == 2:
            rec.update(_row_checks(original, restored))
        records.append(rec)
    return info, changed, records, ptr_moved


def _expected_names(model, quant_class):
    """クラス定義どおりの期待対象名を、モデル構造から独立に列挙する。"""
    owners = {
        "attention": {"self_attn": ("q_proj", "k_proj", "v_proj", "o_proj")},
        "ffn": {"mlp": ("gate_proj", "up_proj", "down_proj")},
        "deltanet": {"linear_attn": ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")},
        "none": {},
    }
    if quant_class == "all":
        sel = {}
        for key in ("attention", "ffn", "deltanet"):
            sel.update(owners[key])
    else:
        sel = owners[quant_class]
    names = []
    for name, _ in model.named_parameters():
        for owner, projs in sel.items():
            for proj in projs:
                if name.endswith(f".{owner}.{proj}.weight"):
                    names.append(name)
    return sorted(names)


def _summarize(records):
    errs = [r["rel_frobenius_error"] for r in records if r["rel_frobenius_error"] is not None]
    ordered = sorted(
        records,
        key=lambda r: (-(r["rel_frobenius_error"] if r["rel_frobenius_error"] is not None else math.inf), r["name"]),
    )
    by_class = {}
    for r in records:
        by_class.setdefault(r["class"], []).append(r["rel_frobenius_error"])
    by_suffix = {}
    for r in records:
        key = ".".join(r["name"].split(".")[-3:-1])
        by_suffix.setdefault(key, []).append(r["rel_frobenius_error"])
    return {
        "count": len(records),
        "median": median(errs) if errs else None,
        "min": min(errs) if errs else None,
        "max": max(errs) if errs else None,
        "top15": [{k: r[k] for k in ("name", "shape", "class", "rel_frobenius_error")} for r in ordered[:15]],
        "over_5pct": [r for r in ordered if r["rel_frobenius_error"] is None or r["rel_frobenius_error"] > OUTLIER],
        "in_normal_range_0p3_to_2pct": sum(NORMAL_RANGE[0] <= e <= NORMAL_RANGE[1] for e in errs),
        "median_by_class": {k: median(v) for k, v in by_class.items()},
        "median_max_by_module": {k: [median(v), max(v)] for k, v in sorted(by_suffix.items())},
        "anomalies": [r for r in records if r["status"] != "ok"],
    }


def _branching(module, model, tokenizer, snap, scheme, classes):
    """参考診断（公式判定には使わない）: 自由生成の分岐と teacher forcing を分けて測る。

    参照は評価器と同じ HF generate（greedy、64 トークン、EOS 無効）。各クラスについて
      - 自由生成: 候補の decode_greedy(return_logits=True) の系列と参照の最初の不一致位置、
        一致数、参照トークン NLL を分岐前（不一致位置まで）と分岐後に分けて集計する。
      - teacher forcing: 参照系列を入力した 1 回の forward で、量子化後の argmax 一致率、
        BF16 同経路に対する平均 KL、参照トークン NLL を求める（分岐の影響を受けない往復誤差の指標）。
    """
    task_dir = Path(sys.prefix).resolve().parent
    holdout = json.loads((task_dir / "prompts_holdout.json").read_text(encoding="utf-8"))
    steps = holdout["max_new_tokens"]
    prompts = []
    _restore(model, snap)
    for prompt in holdout["prompts"]:
        ids = tokenizer(prompt["text"], return_tensors="pt").input_ids.to("cuda")
        out = model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=steps,
            do_sample=False, use_cache=True, eos_token_id=None,
            pad_token_id=tokenizer.pad_token_id, return_dict_in_generate=True, output_logits=True,
        )
        ref = out.sequences[:, ids.shape[1]:].clone()
        full = torch.cat([ids, ref[:, :-1]], dim=1)
        tf = model(input_ids=full).logits[:, ids.shape[1] - 1:, :].float()
        # 参照 generate の各位置における BF16 の top1−top2 logit 差（分岐しやすさの指標）。
        top2 = torch.stack(out.logits, dim=1)[0].float().topk(2, dim=-1).values
        margin = (top2[:, 0] - top2[:, 1]).cpu()
        prompts.append((prompt["id"], ids, ref, tf.log_softmax(-1), margin))
    results = {}
    for quant_class in classes:
        _restore(model, snap)
        os.environ["QWEN_QUANT_SCHEME"] = scheme
        os.environ["QWEN_QUANT_CLASS"] = quant_class
        module._quantize_once(model)
        per = {}
        tot = {"tokens": 0, "matched": 0, "free_nll": 0.0, "tf_nll": 0.0, "tf_bf16_nll": 0.0, "tf_agree": 0}
        for pid, ids, ref, base_lp, margin in prompts:
            cand, logits = module.decode_greedy(model, ids.clone(), steps, eos_token_id=None, return_logits=True)
            lp = logits.float().log_softmax(-1)
            nll = -lp.gather(-1, ref.unsqueeze(-1)).squeeze(-1)[0]
            diff = (cand[0] != ref[0]).nonzero()
            first = int(diff[0]) if diff.numel() else None
            full = torch.cat([ids, ref[:, :-1]], dim=1)
            q_lp = model(input_ids=full).logits[:, ids.shape[1] - 1:, :].float().log_softmax(-1)
            tf_nll = -q_lp.gather(-1, ref.unsqueeze(-1)).squeeze(-1)[0]
            base_nll = -base_lp.gather(-1, ref.unsqueeze(-1)).squeeze(-1)[0]
            kl = (base_lp.exp() * (base_lp - q_lp)).sum(-1)[0]
            agree = int((q_lp.argmax(-1) == ref).sum())
            cut = steps if first is None else first + 1
            per[pid] = {
                "first_divergence_index": first,
                "bf16_ref_top1_top2_logit_margin_at_divergence": None if first is None else float(margin[first]),
                "bf16_ref_min_margin_rank_of_divergence": None if first is None
                else int((margin < margin[first]).sum()),
                "bf16_ref_min_logit_margin": float(margin.min()),
                "matched_tokens": int((cand == ref).sum()),
                "free_run_ref_nll_through_first_divergence": float(nll[:cut].sum()),
                "free_run_ref_nll_after_first_divergence": float(nll[cut:].sum()),
                "teacher_forced_argmax_agreement": agree / steps,
                "teacher_forced_mean_kl_vs_bf16": float(kl.mean()),
                "teacher_forced_ref_nll": float(tf_nll.sum()),
                "teacher_forced_bf16_ref_nll": float(base_nll.sum()),
            }
            tot["tokens"] += steps
            tot["matched"] += per[pid]["matched_tokens"]
            tot["free_nll"] += float(nll.sum())
            tot["tf_nll"] += float(tf_nll.sum())
            tot["tf_bf16_nll"] += float(base_nll.sum())
            tot["tf_agree"] += agree
        n = tot["tokens"]
        results[quant_class] = {
            "per_prompt": per,
            "free_run_token_match_rate": tot["matched"] / n,
            "free_run_cand_ppl": math.exp(tot["free_nll"] / n),
            "teacher_forced_argmax_agreement": tot["tf_agree"] / n,
            "teacher_forced_ppl": math.exp(tot["tf_nll"] / n),
            "teacher_forced_bf16_ppl": math.exp(tot["tf_bf16_nll"] / n),
            "teacher_forced_ppl_ratio_vs_bf16": math.exp((tot["tf_nll"] - tot["tf_bf16_nll"]) / n),
        }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", required=True, help="sys.prefix to use (task/qwen_quant/.venv)")
    parser.add_argument("--source", default="git:f7a3d29cbb63")
    parser.add_argument("--scheme", default="INT8")
    parser.add_argument("--classes", default="", help="comma separated QWEN_QUANT_CLASS values to check")
    parser.add_argument("--branching", action="store_true", help="run the supplementary branching diagnostic")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    # 評価器と同じく、候補の HF_HOME 解決前に sys.prefix を差し替える。
    sys.prefix = str(Path(args.prefix).resolve())
    global torch
    source, origin = _load_source(args.source)
    module = _exec_candidate(source, origin)
    torch = module.torch
    torch.backends.cuda.matmul.allow_tf32 = False

    model, tokenizer = module.load_model_and_tokenizer()
    snap = _snapshot(model)
    report = {
        "source": origin,
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "model_id": module.MODEL_ID,
        "model_revision": module.MODEL_REVISION,
        "dtype": str(next(model.parameters()).dtype),
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "tie_word_embeddings": bool(model.config.get_text_config().tie_word_embeddings)
        if hasattr(model.config, "get_text_config") else bool(model.config.tie_word_embeddings),
        "lm_head_shares_embedding_storage": model.lm_head.weight.data_ptr()
        == model.model.embed_tokens.weight.data_ptr(),
        "linear_inventory": _linear_inventory(model),
        "parameter_count": sum(1 for _ in model.named_parameters()),
    }

    if args.branching:
        with torch.inference_mode():
            report["branching"] = _branching(
                module, model, tokenizer, snap, args.scheme.upper(),
                (args.classes or "none,attention,ffn,deltanet,all").split(","),
            )
    elif not args.classes:
        info, changed, records, ptr_moved = _apply_and_compare(module, model, snap, args.scheme.upper())
        names = sorted(r["name"] for r in records)
        expected_all = _expected_names(model, "all")
        counts = {}
        for r in records:
            counts[r["class"]] = counts.get(r["class"], 0) + 1
        report["audit"] = {
            "scheme": args.scheme.upper(),
            "candidate_reported": info,
            "changed_parameter_count": len(changed),
            "changed_unique_names": len(set(changed)),
            "changed_by_class": counts,
            "expected_by_owner": EXPECTED,
            "expected_target_names": len(expected_all),
            "changed_minus_expected": sorted(set(names) - set(expected_all)),
            "expected_minus_changed": sorted(set(expected_all) - set(names)),
            "non_target_changed": [
                n for n in names if _owner_class(n)[0] is None or not n.endswith(".weight")
            ],
            "data_ptr_moved": ptr_moved,
            "records": sorted(records, key=lambda r: r["name"]),
            "summary": _summarize(records),
        }
    else:
        checks = {}
        for quant_class in args.classes.split(","):
            _restore(model, snap)
            info, changed, records, ptr_moved = _apply_and_compare(
                module, model, snap, args.scheme.upper(), quant_class
            )
            expected = _expected_names(model, quant_class)
            names = sorted(changed)
            checks[quant_class] = {
                "candidate_reported": info,
                "changed_count": len(names),
                "expected_count": len(expected),
                "changed_equals_expected": names == expected,
                "changed_minus_expected": sorted(set(names) - set(expected)),
                "expected_minus_changed": sorted(set(expected) - set(names)),
                "candidate_names_equal_changed": sorted(info.get("names", [])) == names,
                "data_ptr_moved": ptr_moved,
                "summary": _summarize(records) if records else None,
            }
        # 未知のクラスは英語でエラーになることを確かめる。
        _restore(model, snap)
        os.environ["QWEN_QUANT_CLASS"] = "bogus"
        try:
            module._quantize_once(model)
            checks["unknown_class_error"] = None
        except ValueError as exc:
            checks["unknown_class_error"] = str(exc)
        report["class_tensor_check"] = checks

    Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
