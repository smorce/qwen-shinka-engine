"""INT8 静的 decode の DeltaNet（linear_attn）区間の計測・融合候補の測定・合否検証。

使い方（メイン作業コピーの venv と既存 HF キャッシュを使う）:

  M=/home/smorce/agent-manager-projects/qwen-shinka-engine
  HF_HUB_OFFLINE=1 QWEN_BACKBONE_INT8=1 $M/task/qwen/.venv/bin/python -Bu task/qwen_deltanet/deltanet_bench.py profile
  HF_HUB_OFFLINE=1 QWEN_BACKBONE_INT8=1 $M/task/qwen/.venv/bin/python -Bu task/qwen_deltanet/deltanet_bench.py measure
  HF_HUB_OFFLINE=1 QWEN_BACKBONE_INT8=1 $M/task/qwen/.venv/bin/python -Bu task/qwen_deltanet/deltanet_bench.py verify

profile: 種（task/qwen_prefill/initial.py を直接ロード）の _StaticDecoder.step グラフを、
         holdout 4件の prefill 済み状態から再生し、未計装ステップ全体と 18 個の linear_attn の
         対象区間（入力投影後〜再帰状態の書き戻し）を CUDA イベントで測る。
measure: 種と候補（task/qwen_deltanet/initial.py）を同一プロセス・GPU・モデルで測り直し、
         ステップ時間・replica・教師強制・境界チェックを DELTANET_IMPL.json に書く。
verify:  記録を書き換えずにハッシュ・必須フィールド・再計算で判定を照合し、実環境で再実行する。
"""

import argparse
import contextlib
import ctypes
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
PREFILL_DIR = REPO_ROOT / "task" / "qwen_prefill"
BACKBONE_DIR = REPO_ROOT / "task" / "qwen_backbone"
SEED_PATH = PREFILL_DIR / "initial.py"
CANDIDATE_PATH = TASK_DIR / "initial.py"
PREFILL_BENCH_PATH = PREFILL_DIR / "prefill_bench.py"
IMPL_PATH = TASK_DIR / "DELTANET_IMPL.json"
MODEL_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
BASE_COMMIT = "069a8f14f78a"
STEPS = 64
PROFILE_ITERS = 12  # 要件は各プロンプト10反復以上
STEP_PAIRS = 12  # ステップ時間の対の数（プロンプトごと）
STOP_BOUND = 1.05
THRESHOLDS = {
    "min_replica_speedup": 1.05,
    "max_ppl_ratio": 1.005,
    "min_argmax_agreement_vs_seed": 0.99,
    "profile_stop_bound": STOP_BOUND,
}
COPIES = {
    "evaluate.py": BACKBONE_DIR / "evaluate.py",
    "prompts_evolve.json": BACKBONE_DIR / "prompts_evolve.json",
    "prompts_holdout.json": BACKBONE_DIR / "prompts_holdout.json",
}
FROZEN = {
    "seed": SEED_PATH,
    "prefill_bench": PREFILL_BENCH_PATH,
    "protocol_common": QUANT_DIR / "protocol_common.py",
    "protocol_t2": QUANT_DIR / "protocol_t2.py",
    "quant_protocol": QUANT_DIR / "QUANT_PROTOCOL.json",
    "quant_impl": QUANT_DIR / "QUANT_IMPL.json",
    "quant_holdout": QUANT_DIR / "prompts_holdout.json",
    **{f"copy_{k}": v for k, v in COPIES.items()},
}


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_json(obj):
    data = json.dumps(obj, separators=(",", ":"), ensure_ascii=True, sort_keys=False)
    return hashlib.sha256(data.encode("ascii")).hexdigest()


def now_utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def median(xs):
    return statistics.median(xs)


def _load_shared():
    """prefill_bench.py（凍結）の読み込み・環境記録・切り替え・replica を再利用する。"""
    import importlib.util

    name = "qwen_prefill_bench_shared"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, PREFILL_BENCH_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


PB = _load_shared()


def load_seed():
    return PB.load_module(SEED_PATH, "qwen_deltanet_seed")


def load_candidate():
    return PB.load_module(CANDIDATE_PATH, "qwen_deltanet_candidate")


def load_items(torch, tokenizer):
    sys.path.insert(0, str(QUANT_DIR))
    import protocol_common as pc  # noqa: E402
    import protocol_t2 as pt2  # noqa: E402

    t1 = pt2.load_t1()
    items, ref_meta = pt2.items_from_t1(torch, tokenizer, t1)
    return pc, items, ref_meta


# ---------------------------------------------------------------- グラフ内イベント
class _GraphEvents:
    """CUDA グラフ内に外部イベントノードとして記録できるタイミングイベント。"""

    def __init__(self, torch):
        self.torch = torch
        path = next(line.split()[-1] for line in open("/proc/self/maps") if "libcudart" in line)
        self.lib = ctypes.CDLL(path)
        self.lib.cudaEventRecordWithFlags.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]
        self.lib.cudaEventRecordWithFlags.restype = ctypes.c_int

    def new(self):
        event = self.torch.cuda.Event(enable_timing=True)
        event.record()  # 遅延初期化を済ませる
        return event

    def record(self, event):
        torch = self.torch
        stream = torch.cuda.current_stream()
        if torch.cuda.is_current_stream_capturing():
            status = self.lib.cudaEventRecordWithFlags(event.cuda_event, stream.cuda_stream, 1)
            if status != 0:
                raise RuntimeError(f"cudaEventRecordWithFlags failed: {status}")
        else:
            event.record(stream)


def _linear_mixers(model):
    return [layer.linear_attn for layer in model.model.layers if layer.layer_type == "linear_attention"]


def _instrumented_decoder(torch, module, model, head, int8, events, empty):
    """種の step をそのまま使い、各 linear_attn の対象区間の前後にイベントを挟んだ別グラフ。

    開始: causal_conv1d_update の呼び出し直前（入力投影と分割の後）。
    終了: mixer.norm（出力側 gated RMSNorm）の forward 直前（再帰状態の書き戻しの後）。
    empty=True では開始位置で開始・終了を連続記録し、空区間のイベント費用を測る。
    """
    mixers = _linear_mixers(model)
    pairs = [(events.new(), events.new()) for _ in mixers]
    decoder = module._StaticDecoder(model.model, head, int8)
    saved, handles = [], []
    for mixer, (start, end) in zip(mixers, pairs):
        original = mixer.causal_conv1d_update
        saved.append((mixer, original))

        def conv(*args, _orig=original, _s=start, _e=end, **kwargs):
            events.record(_s)
            if empty:
                events.record(_e)
            return _orig(*args, **kwargs)

        mixer.causal_conv1d_update = conv
        if not empty:
            handles.append(mixer.norm.register_forward_pre_hook(
                lambda mod, args, _e=end: events.record(_e)))
    try:
        decoder.ensure_capacity(STEPS)
    finally:
        for mixer, original in saved:
            mixer.causal_conv1d_update = original
        for handle in handles:
            handle.remove()
    return decoder, pairs


def _time_replay(torch, decoder, out, length):
    """状態の再ステージは区間外。区間は graph.replay のみ（CUDA イベントで囲み終了を同期）。"""
    decoder.stage_prefill(out, length)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    decoder.graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)


def _prefill_states(torch, module, model, items):
    pack = module._int8_for(model)
    outs = []
    with torch.inference_mode(), pack.restore():
        for it in items:
            outs.append(module._prefill(model.model, it["input_ids"].clone()))
    return outs


def profile_session(torch, module, model, items, iters):
    events = _GraphEvents(torch)
    with torch.cuda.device(0), torch.inference_mode():
        head = module._head_for(model.lm_head.weight)
        int8 = module._int8_for(model)
        plain = module._static_for(model, head, int8)
        plain.ensure_capacity(STEPS)
        instr, pairs = _instrumented_decoder(torch, module, model, head, int8, events, False)
        empty, empty_pairs = _instrumented_decoder(torch, module, model, head, int8, events, True)
        outs = _prefill_states(torch, module, model, items)
        kinds = (("uninstrumented", plain, None), ("instrumented", instr, pairs),
                 ("empty_events", empty, empty_pairs))
        for out, it in zip(outs, items):  # ウォームアップ（計時外）
            for _, dec, _ in kinds:
                _time_replay(torch, dec, out, it["input_ids"].shape[1])
        prompts = []
        for out, it in zip(outs, items):
            length = it["input_ids"].shape[1]
            rec = {"id": it["id"], "input_length": length, "uninstrumented_ms": [],
                   "instrumented_total_ms": [], "empty_total_ms": [],
                   "layer_ms": [], "empty_layer_ms": []}
            for i in range(iters):
                order = kinds if i % 2 == 0 else kinds[::-1]
                for name, dec, prs in order:
                    ms = _time_replay(torch, dec, out, length)
                    if name == "uninstrumented":
                        rec["uninstrumented_ms"].append(ms)
                    elif name == "instrumented":
                        rec["instrumented_total_ms"].append(ms)
                        rec["layer_ms"].append([s.elapsed_time(e) for s, e in prs])
                    else:
                        rec["empty_total_ms"].append(ms)
                        rec["empty_layer_ms"].append([s.elapsed_time(e) for s, e in prs])
            prompts.append(rec)
        del outs
    return prompts


def summarize_profile(prompts):
    per_prompt = []
    all_t, all_d, all_e = [], [], []
    for rec in prompts:
        d_samples = [sum(x) for x in rec["layer_ms"]]
        e_samples = [sum(x) for x in rec["empty_layer_ms"]]
        t = median(rec["uninstrumented_ms"])
        d = median(d_samples)
        all_t += rec["uninstrumented_ms"]
        all_d += d_samples
        all_e += e_samples
        per_prompt.append({
            "id": rec["id"],
            "T_median_ms": t,
            "T_min_ms": min(rec["uninstrumented_ms"]), "T_max_ms": max(rec["uninstrumented_ms"]),
            "D_median_ms": d, "D_min_ms": min(d_samples), "D_max_ms": max(d_samples),
            "per_layer_median_ms": [median([s[j] for s in rec["layer_ms"]])
                                    for j in range(len(rec["layer_ms"][0]))],
            "instrumented_total_median_ms": median(rec["instrumented_total_ms"]),
            "empty_events_total_median_ms": median(rec["empty_total_ms"]),
            "empty_interval_sum_median_ms": median(e_samples),
            "bound_median": t / (t - d),
        })
    t = median(all_t)
    d = median(all_d)
    layers = len(prompts[0]["layer_ms"][0])
    per_layer = [median([s[j] for rec in prompts for s in rec["layer_ms"]]) for j in range(layers)]
    instr_total = median([x for rec in prompts for x in rec["instrumented_total_ms"]])
    empty_total = median([x for rec in prompts for x in rec["empty_total_ms"]])
    # 対象に有利な見積もり: 最大の D（空区間のイベント費用を差し引かない）と最小の T。
    t_fav, d_fav = min(all_t), max(all_d)
    bound_fav = t_fav / (t_fav - d_fav) if t_fav > d_fav else float("inf")
    return {
        "per_layer_median_ms": per_layer,
        "deltanet_18_sum_median_ms": d,
        "uninstrumented_step_median_ms": t,
        "non_target_median_ms": t - d,
        "instrumented_step_median_ms": instr_total,
        "empty_events_step_median_ms": empty_total,
        "instrumentation_effect_ms": instr_total - t,
        "empty_events_effect_ms": empty_total - t,
        "empty_interval_sum_median_ms": median(all_e),
        "T_spread_ms": [min(all_t), max(all_t)],
        "D_spread_ms": [min(all_d), max(all_d)],
        "formula": "upper_bound = T / (T - D); T = uninstrumented step median, "
                   "D = median over samples of the 18-layer target-region sum",
        "upper_bound": t / (t - d),
        "favorable_formula": "T_min / (T_min - D_max) over all prompts and iterations "
                             "(event cost not subtracted from D)",
        "upper_bound_favorable": bound_fav,
        "upper_bound_per_prompt": [p["bound_median"] for p in per_prompt],
        "per_prompt": per_prompt,
    }


def environment(torch, model):
    env = PB.environment(torch, model)
    env["qwen_backbone_int8"] = os.environ.get("QWEN_BACKBONE_INT8")
    return env


def hashes():
    out = {name: sha256_file(path) for name, path in FROZEN.items()}
    out["candidate"] = sha256_file(CANDIDATE_PATH)
    out["bench"] = sha256_file(Path(__file__).resolve())
    return out


def run_profile(args):
    started = now_utc()
    seed = load_seed()
    torch, model, tokenizer = PB.setup(seed)
    env = environment(torch, model)
    pc, items, ref_meta = load_items(torch, tokenizer)
    prompts = profile_session(torch, seed, model, items, PROFILE_ITERS)
    summary = summarize_profile(prompts)
    stop = summary["upper_bound_favorable"] < STOP_BOUND
    profile = {
        "session_id": str(uuid.uuid4()),
        "started_utc": started,
        "finished_utc": now_utc(),
        "command": " ".join([sys.executable, "-Bu", *sys.argv]),
        "environment": env,
        "seed_path": "task/qwen_prefill/initial.py",
        "seed_sha256": sha256_file(SEED_PATH),
        "reference": ref_meta,
        "method": (
            "QWEN_BACKBONE_INT8=1 batch-1 static decode of the seed (loaded directly from "
            "task/qwen_prefill/initial.py). For each of the 4 holdout prompts the seed _prefill "
            "output (under the INT8 restore) is kept and re-staged with stage_prefill before "
            "every replay (outside the interval). Three graphs of the same _StaticDecoder.step "
            "are captured after warm-up: uninstrumented (the seed's own cached decoder), "
            "instrumented (external CUDA event nodes before each linear_attn's "
            "causal_conv1d_update call and before its gated RMSNorm, i.e. after the input "
            "projections and after the recurrent state write-back), and empty (start/end "
            "recorded back-to-back at the start location). Each replay is bracketed by CUDA "
            f"events and the end event is synchronized. {PROFILE_ITERS} iterations per prompt, "
            "graph order alternated per iteration. torch.profiler is not used."),
        "iterations_per_prompt": PROFILE_ITERS,
        "raw": prompts,
        "summary": summary,
        "stop_check": {
            "threshold": STOP_BOUND,
            "upper_bound": summary["upper_bound"],
            "upper_bound_favorable": summary["upper_bound_favorable"],
            "stop": stop,
        },
    }
    record = {}
    if IMPL_PATH.exists():
        record = json.loads(IMPL_PATH.read_text(encoding="utf-8"))
    record.update({
        "kind": "deltanet_fused_decode",
        "status": "stopped_profile_bound" if stop else "profiled",
        "profile": profile,
    })
    if stop:
        record["stop_reason"] = (
            f"favorable upper bound {summary['upper_bound_favorable']:.4f} < {STOP_BOUND}: even "
            "removing all 18 DeltaNet target regions cannot reach the required speedup")
        record["candidate"] = {"implemented": None, "reason": "stopped at the profile bound"}
        for key in ("step_time", "replica", "teacher_forced", "boundary_checks"):
            record[key] = None
    IMPL_PATH.write_text(json.dumps(record, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    print(f"T={summary['uninstrumented_step_median_ms']:.3f} ms D={summary['deltanet_18_sum_median_ms']:.3f} ms "
          f"bound={summary['upper_bound']:.3f} favorable={summary['upper_bound_favorable']:.3f} "
          f"instr_effect={summary['instrumentation_effect_ms']:.3f} ms", file=sys.stderr)




# ---------------------------------------------------------------- 経路の記録
class PathTracker:
    """_decode_static / _decode と候補の _dn_fusable を包み、各呼び出しが通った経路を数える。"""

    def __init__(self, impls):
        self.fusable = {}  # id(conv_state) -> 最後の判定
        self.segment = None
        for impl in impls:
            self._wrap(impl)

    def _wrap(self, impl):
        module, tracker = impl.module, self
        orig_static, orig_decode = module._decode_static, module._decode

        def decode_static(state, *args, **kwargs):
            result = orig_static(state, *args, **kwargs)
            convs = [st[0] for st, layer in zip(state.layer_states, state.backbone.layers)
                     if layer.layer_type == "linear_attention"]
            fused = bool(convs) and all(tracker.fusable.get(id(c)) for c in convs)
            tracker._count(impl.name, "decode_static_calls")
            tracker._count(impl.name, "static_results" if result is not None else "static_fallback_none")
            if fused and result is not None:
                tracker._count(impl.name, "fused_static_results")
            if state.int8 is not None:
                tracker._count(impl.name, "int8_static_calls")
            return result

        def decode(model, head, *args, **kwargs):
            tracker._count(impl.name, "eager_calls" if head is None else "screened_eager_calls")
            return orig_decode(model, head, *args, **kwargs)

        module._decode_static = decode_static
        module._decode = decode
        if hasattr(module, "_dn_fusable"):
            orig_fusable = module._dn_fusable

            def fusable(mixer, hidden, conv_state, recurrent_state, pack):
                ok = orig_fusable(mixer, hidden, conv_state, recurrent_state, pack)
                tracker.fusable[id(conv_state)] = ok
                tracker._count(impl.name, "fusable_true" if ok else "fusable_false")
                return ok

            module._dn_fusable = fusable

    def _count(self, name, key):
        if self.segment is not None:
            seg = self.segment.setdefault(name, {})
            seg[key] = seg.get(key, 0) + 1

    @contextlib.contextmanager
    def track(self):
        self.segment = {}
        try:
            yield self.segment
        finally:
            self.segment = None

    def decoder_fused(self, decoder):
        convs = [st[0] for st, layer in zip(decoder.layer_states, decoder.backbone.layers)
                 if layer.layer_type == "linear_attention"]
        return bool(convs) and all(self.fusable.get(id(c)) for c in convs)


def _counts(seg, name, key):
    return seg.get(name, {}).get(key, 0)


# ---------------------------------------------------------------- ステップ時間
def step_times(torch, model, impls, items, tracker):
    prepared = {}
    for impl in impls:
        with impl as module, torch.cuda.device(0), torch.inference_mode():
            head = module._head_for(model.lm_head.weight)
            int8 = module._int8_for(model)
            dec = module._static_for(model, head, int8)
            dec.ensure_capacity(STEPS)
            prepared[impl.name] = (dec, _prefill_states(torch, module, model, items))
    prompts = []
    for k, it in enumerate(items):
        length = it["input_ids"].shape[1]
        for impl in impls:  # ウォームアップ
            with impl, torch.inference_mode():
                dec, outs = prepared[impl.name]
                _time_replay(torch, dec, outs[k], length)
        pairs = []
        for i in range(STEP_PAIRS):
            order = impls if i % 2 == 0 else impls[::-1]
            rec = {"order": [x.name for x in order]}
            for impl in order:
                with impl, torch.inference_mode():
                    dec, outs = prepared[impl.name]
                    rec[impl.name + "_ms"] = _time_replay(torch, dec, outs[k], length)
            pairs.append(rec)
        prompts.append({"id": it["id"], "input_length": length, "pairs": pairs})
    fused = {name: tracker.decoder_fused(dec) for name, (dec, _) in prepared.items()}
    del prepared
    return {"per_prompt": prompts, "graph_fused": fused, **summarize_steps(prompts)}


def summarize_steps(prompts):
    seed = [p["seed_ms"] for rec in prompts for p in rec["pairs"]]
    cand = [p["candidate_ms"] for rec in prompts for p in rec["pairs"]]
    ratios = [p["seed_ms"] / p["candidate_ms"] for rec in prompts for p in rec["pairs"]]
    return {"seed_median_ms": median(seed), "candidate_median_ms": median(cand),
            "speedup_median_of_pair_ratios": median(ratios),
            "speedup_ratio_of_medians": median(seed) / median(cand)}


# ---------------------------------------------------------------- 教師強制
def tf_graph(torch, model, impl, items):
    """通常の prefill → stage_prefill。最初の参照は直後の logits、残り 63 は直前の参照を入力にして再生。"""
    from torch.nn import functional as F

    weight = model.lm_head.weight
    with impl as module, torch.cuda.device(0), torch.inference_mode():
        head = module._head_for(weight)
        int8 = module._int8_for(model)
        dec = module._static_for(model, head, int8)
        dec.ensure_capacity(STEPS)
        per, argmaxes, nll, count = [], [], 0.0, 0
        with int8.restore():
            for it in items:
                ids, ref = it["input_ids"], it["ref_ids"]
                p, n = ids.shape[1], ref.shape[1]
                out = module._prefill(model.model, ids.clone())
                dec.stage_prefill(out, p)
                del out
                rows = [F.linear(dec.hidden_buf, weight)]
                ref_list = ref[0].tolist()
                for j in range(1, n):
                    head.output.fill_(ref_list[j - 1])
                    dec.graph.replay()
                    rows.append(F.linear(dec.hidden_buf, weight))
                lp = torch.cat(rows).float().log_softmax(dim=-1)
                tok = -lp.gather(-1, ref[0].unsqueeze(-1)).squeeze(-1).double()
                am = lp.argmax(-1)
                s = float(tok.sum())
                nll += s
                count += n
                argmaxes.append(am.tolist())
                per.append({"id": it["id"], "input_length": p, "first_scored_position": p - 1,
                            "last_scored_position": p - 2 + n, "scored_tokens": n, "nll_sum": s,
                            "ref_argmax_agreement": int((am == ref[0]).sum())})
                del lp, rows
    return {"nll_sum": nll, "token_count": count, "ce": nll / count, "per_prompt": per,
            "argmax": argmaxes}


def compare_tf(seed, cand):
    agree = sum(x == y for a, b in zip(seed["argmax"], cand["argmax"]) for x, y in zip(a, b))
    total = sum(len(a) for a in seed["argmax"])
    return {"seed_ce": seed["ce"], "candidate_ce": cand["ce"],
            "ppl_ratio": math.exp(cand["ce"] - seed["ce"]),
            "argmax_agreement_count": agree, "positions": total,
            "argmax_agreement": agree / total}


def teacher_forced(torch, model, impls, items, pc):
    seed_i, cand_i = impls
    prefill = {impl.name: PB.quality(torch, model, impl, items) for impl in impls}
    graph = {impl.name: tf_graph(torch, model, impl, items) for impl in impls}
    tf = PB.seed_teacher_forced_check(torch, model, seed_i, items, pc)
    return {
        "method_prefill": {**prefill, "comparison": compare_tf(prefill["seed"], prefill["candidate"])},
        "method_decode_graph": {**graph, "comparison": compare_tf(graph["seed"], graph["candidate"])},
        "seed_protocol_common_teacher_forced": {
            "ce": tf["ce"], "per_prompt": tf["per_prompt"],
            "abs_ce_diff_vs_seed_prefill": abs(tf["ce"] - prefill["seed"]["ce"])},
    }


# ---------------------------------------------------------------- 境界チェック
def boundary_checks(torch, model, impls, items, tracker):
    hold = [it["input_ids"] for it in items]
    res = {}

    def per_impl(name, fn, criteria):
        out = {"paths": {}}
        for impl in impls:
            with tracker.track() as seg, impl as module, torch.inference_mode():
                out[impl.name] = fn(module)
            out["paths"][impl.name] = seg.get(impl.name, {})
        out["ok"] = bool(criteria(out))
        res[name] = out
        return out

    def both(module, ids, steps, eos=None):
        return PB.decode_both(module, model, ids, steps, eos)

    def modes(a, lg, b, upto=None):
        sl = slice(None) if upto is None else slice(0, upto)
        return {"modes_equal": bool(torch.equal(a, b)),
                "argmax_equals_tokens": bool(torch.equal(lg[:, sl].argmax(-1), a[:, sl]))}

    def fused_ok(o, expect_fused):
        s, c = o["paths"]["seed"], o["paths"]["candidate"]
        same_static = s.get("static_results", 0) == c.get("static_results", 0)
        fused = c.get("fused_static_results", 0)
        return same_static and ((fused == c.get("int8_static_calls", 0) and fused > 0)
                                if expect_fused else fused == 0)

    def holdout(module):
        rows = []
        for ids in hold:
            a, lg, b = both(module, ids, STEPS)
            rows.append({**modes(a, lg, b), "ids": a[0].tolist()})
        return rows
    per_impl("holdout_both_modes_consecutive", holdout, lambda o: fused_ok(o, True) and all(
        r["modes_equal"] and r["argmax_equals_tokens"] for k in ("seed", "candidate") for r in o[k]))

    def consecutive(module):
        a1 = module.decode_greedy(model, hold[0].clone(), STEPS)
        b1 = module.decode_greedy(model, hold[1].clone(), STEPS)
        a2 = module.decode_greedy(model, hold[0].clone(), STEPS)
        b2 = module.decode_greedy(model, hold[1].clone(), STEPS)
        return {"a_repeat_equal": bool(torch.equal(a1, a2)), "b_repeat_equal": bool(torch.equal(b1, b2)),
                "a_differs_from_b": not torch.equal(a1, b1)}
    per_impl("different_prompts_consecutive", consecutive, lambda o: fused_ok(o, True) and all(
        o[k]["a_repeat_equal"] and o[k]["b_repeat_equal"] for k in ("seed", "candidate")))

    def zero(module):
        a, lg, b = both(module, hold[0], 0)
        return {"ids_shape": list(a.shape), "logits_shape": list(lg.shape), "false_shape": list(b.shape)}
    per_impl("zero_generation", zero, lambda o: o["seed"] == o["candidate"]
             and o["candidate"]["ids_shape"] == [1, 0])

    def eos_check(module):
        base = module.decode_greedy(model, hold[0].clone(), STEPS, eos_token_id=None)
        eos = int(base[0, 10])
        first = int((base[0] == eos).nonzero()[0])
        a, lg, b = both(module, hold[0], STEPS, eos)
        exp = base[0].tolist()[:first + 1] + [eos] * (STEPS - first - 1)
        return {"eos_token_id": eos, "first_eos_index": first, **modes(a, lg, b, first + 1),
                "matches_expected_fill": a[0].tolist() == exp}
    per_impl("eos_fixed_width", eos_check, lambda o: fused_ok(o, True) and all(
        o[k]["modes_equal"] and o[k]["argmax_equals_tokens"] and o[k]["matches_expected_fill"]
        for k in ("seed", "candidate")))

    def ctx(length):
        def f(module):
            ids = hold[0].repeat(1, length // hold[0].shape[1] + 1)[:, :length]
            a, lg, b = both(module, ids, STEPS)
            r = {"input_length": length, "total": length + STEPS, **modes(a, lg, b), "ids": a[0].tolist()}
            del lg
            return r
        return f
    for length, fused in ((8128, True), (8129, False)):
        name = f"context_{length}_plus_{STEPS}"
        o = per_impl(name, ctx(length), lambda o, fused=fused: fused_ok(o, fused) and all(
            o[k]["modes_equal"] and o[k]["argmax_equals_tokens"] for k in ("seed", "candidate")))
        o["seed_equals_candidate"] = o["seed"]["ids"] == o["candidate"]["ids"]

    def batch2(module):
        ids = torch.cat([hold[0][:, :180], hold[1][:, :180]], dim=0)
        a, lg, b = both(module, ids, STEPS)
        return {"ids_shape": list(a.shape), **modes(a, lg, b), "ids": a.tolist()}
    o = per_impl("batch2", batch2, lambda o: fused_ok(o, False) and all(
        o[k]["modes_equal"] for k in ("seed", "candidate")))
    o["seed_equals_candidate"] = o["seed"]["ids"] == o["candidate"]["ids"]
    o["ok"] = o["ok"] and o["seed_equals_candidate"]

    def disabled(module):
        os.environ["QWEN_BACKBONE_INT8"] = "0"
        try:
            a, lg, b = both(module, hold[0], STEPS)
        finally:
            os.environ["QWEN_BACKBONE_INT8"] = "1"
        return {**modes(a, lg, b), "ids": a[0].tolist()}
    o = per_impl("int8_disabled", disabled, lambda o: fused_ok(o, False) and all(
        o[k]["modes_equal"] for k in ("seed", "candidate")))
    o["seed_equals_candidate"] = o["seed"]["ids"] == o["candidate"]["ids"]
    o["ok"] = o["ok"] and o["seed_equals_candidate"]

    def overflow(module):
        head = module._head_for(model.lm_head.weight)
        before = module.decode_greedy(model, hold[0].clone(), STEPS)
        head.b += 1e4
        try:
            a, lg, b = both(module, hold[0], STEPS)
            ov = int(head.overflow.item())
        finally:
            head.b -= 1e4
        after = module.decode_greedy(model, hold[0].clone(), STEPS)
        return {"forced_by": "screen bound b += 1e4 so every row survives (> cap)",
                "overflow_value_after": ov, **modes(a, lg, b),
                "static_path_restored_after": bool(torch.equal(after, before))}
    per_impl("screen_overflow_fallback_and_recovery", overflow, lambda o: all(
        o[k]["modes_equal"] and o[k]["argmax_equals_tokens"] and o[k]["static_path_restored_after"]
        and o["paths"][k].get("static_fallback_none", 0) == 2 and o["paths"][k].get("eager_calls", 0) == 2
        for k in ("seed", "candidate")) and o["paths"]["candidate"].get("fused_static_results", 0) == 2)

    def capacity(module):
        head = module._head_for(model.lm_head.weight)
        dec = module._static_for(model, head, module._int8_for(model))
        cap0 = dec.history.numel()
        long = module.decode_greedy(model, hold[0].clone(), 200)
        cap1 = dec.history.numel()
        short = module.decode_greedy(model, hold[0].clone(), STEPS)
        a, lg, b = both(module, hold[0], 200)
        return {"capacity_before": cap0, "capacity_after": cap1,
                "prefix_equal": bool(torch.equal(long[:, :STEPS], short)), **modes(a, lg, b),
                "decoder_fused_after_recapture": tracker.decoder_fused(dec) if hasattr(
                    module, "_dn_fusable") else False}
    per_impl("graph_capacity_growth", capacity, lambda o: fused_ok(o, True) and all(
        o[k]["capacity_after"] > o[k]["capacity_before"] and o[k]["prefix_equal"]
        and o[k]["modes_equal"] for k in ("seed", "candidate"))
        and o["candidate"]["decoder_fused_after_recapture"])

    def restored(module):
        params = {n: (p.data_ptr(), p.dtype, float(p.float().sum())) for n, p in model.named_parameters()}
        module.decode_greedy(model, hold[0].clone(), STEPS)
        module.decode_greedy(model, hold[0].clone(), STEPS, return_logits=True)
        after = {n: (p.data_ptr(), p.dtype, float(p.float().sum())) for n, p in model.named_parameters()}
        return {"parameters_identical_after_decode": params == after, "count": len(params)}
    per_impl("int8_weight_restore", restored, lambda o: fused_ok(o, True) and all(
        o[k]["parameters_identical_after_decode"] for k in ("seed", "candidate")))

    def dtypes(module):
        head = module._head_for(model.lm_head.weight)
        dec = module._static_for(model, head, module._int8_for(model))
        mixers = _linear_mixers(model)
        before = [(m.A_log.detach().clone(), m.dt_bias.detach().clone()) for m in mixers]
        module.decode_greedy(model, hold[1].clone(), STEPS)
        conv, rec, decay = set(), set(), set()
        for st, layer in zip(dec.layer_states, model.model.layers):
            if layer.layer_type == "linear_attention":
                conv.add(str(st[0].dtype))
                rec.add(str(st[1].dtype))
                decay.add(str(st[2].dtype))
        return {"conv_state": sorted(conv), "recurrent_state": sorted(rec), "decay_buffer": sorted(decay),
                "A_log": sorted({str(m.A_log.dtype) for m in mixers}),
                "dt_bias": sorted({str(m.dt_bias.dtype) for m in mixers}),
                "A_log_dt_bias_unchanged": all(torch.equal(a, m.A_log) and torch.equal(d, m.dt_bias)
                                               for (a, d), m in zip(before, mixers))}
    per_impl("state_and_parameter_dtypes", dtypes, lambda o: fused_ok(o, True) and o["seed"] == o["candidate"]
             and o["candidate"]["conv_state"] == ["torch.bfloat16"]
             and o["candidate"]["recurrent_state"] == ["torch.bfloat16"]
             and o["candidate"]["A_log"] == ["torch.bfloat16"]
             and o["candidate"]["dt_bias"] == ["torch.bfloat16"]
             and o["candidate"]["decay_buffer"] == ["torch.float32"]
             and o["candidate"]["A_log_dt_bias_unchanged"])

    fixed = PB.fixed_state_decode(torch, model, impls, hold[0])
    res["fixed_prefill_state_decode"] = {**fixed, "ok": True,
                                         "note": "informational: same seed prefill output, both decoders"}
    res["all_ok"] = all(v["ok"] for v in res.values() if isinstance(v, dict))
    return res


# ---------------------------------------------------------------- measure / verify
def run_session(torch, model, tokenizer, seed, cand, with_steps=True):
    pc, items, ref_meta = load_items(torch, tokenizer)
    impls = [PB.Impl("seed", seed, model), PB.Impl("candidate", cand, model)]
    tracker = PathTracker(impls)
    for impl in impls:  # パック準備は計時の外
        with impl as module, torch.cuda.device(0):
            module._int8_for(model)
    out = {"reference": ref_meta}
    if with_steps:
        out["step_time"] = step_times(torch, model, impls, items, tracker)
        st = out["step_time"]
        print(f"step: seed {st['seed_median_ms']:.3f} ms cand {st['candidate_median_ms']:.3f} ms "
              f"speedup {st['speedup_ratio_of_medians']:.3f}", file=sys.stderr)
    hold = [it["input_ids"] for it in items]
    rep = {}
    for impl in impls:
        with tracker.track() as seg:
            rep[impl.name] = PB.replica(torch, model, impl, hold)
        rep[impl.name]["paths"] = seg.get(impl.name, {})
    rep["speedup"] = rep["candidate"]["median_decode_tok_s"] / rep["seed"]["median_decode_tok_s"]
    rep["procedure_source"] = "task/qwen_quant/QUANT_IMPL.json replica.procedure via prefill_bench.replica"
    out["replica"] = rep
    print(f"replica: seed {rep['seed']['median_decode_tok_s']:.1f} cand "
          f"{rep['candidate']['median_decode_tok_s']:.1f} tok/s speedup {rep['speedup']:.3f}", file=sys.stderr)
    out["teacher_forced"] = teacher_forced(torch, model, impls, items, pc)
    for key in ("method_prefill", "method_decode_graph"):
        c = out["teacher_forced"][key]["comparison"]
        print(f"{key}: ppl_ratio {c['ppl_ratio']:.6f} agreement {c['argmax_agreement']:.4f}", file=sys.stderr)
    out["boundary_checks"] = boundary_checks(torch, model, impls, items, tracker)
    print("boundary: " + ", ".join(f"{k}={v['ok']}" for k, v in out["boundary_checks"].items()
                                   if isinstance(v, dict)), file=sys.stderr)
    return out


def judge(res):
    rep, tf, checks = res["replica"], res["teacher_forced"], res["boundary_checks"]
    reasons = []
    if rep["speedup"] < THRESHOLDS["min_replica_speedup"]:
        reasons.append(f"replica speedup {rep['speedup']:.4f} < {THRESHOLDS['min_replica_speedup']}")
    for name in ("seed", "candidate"):
        r = rep[name]
        if not all(r["modes_match"]):
            reasons.append(f"{name} return_logits modes differ")
        if not all(x["tokens_match_expected"] for x in r["runs"]):
            reasons.append(f"{name} timed passes differ from the accuracy loop")
        if sum(x["token_count"] for x in r["runs"] if x["kind"] == "timed") != 3 * 4 * STEPS:
            reasons.append(f"{name} timed token count mismatch")
    if rep["candidate"]["paths"].get("fused_static_results", 0) == 0:
        reasons.append("candidate replica did not use the fused path")
    for key in ("method_prefill", "method_decode_graph"):
        c = tf[key]["comparison"]
        if c["ppl_ratio"] > THRESHOLDS["max_ppl_ratio"]:
            reasons.append(f"{key} ppl ratio {c['ppl_ratio']:.6f} > {THRESHOLDS['max_ppl_ratio']}")
        if c["argmax_agreement"] < THRESHOLDS["min_argmax_agreement_vs_seed"]:
            reasons.append(f"{key} argmax agreement {c['argmax_agreement']:.4f} < "
                           f"{THRESHOLDS['min_argmax_agreement_vs_seed']}")
    for name, v in checks.items():
        if isinstance(v, dict) and not v["ok"]:
            reasons.append(f"boundary check {name} failed")
    return reasons


def run_measure(args):
    started = now_utc()
    seed, cand = load_seed(), load_candidate()
    torch, model, tokenizer = PB.setup(seed)
    env = environment(torch, model)
    res = run_session(torch, model, tokenizer, seed, cand)
    reasons = judge(res)
    record = json.loads(IMPL_PATH.read_text(encoding="utf-8"))
    if "profile" not in record:
        raise RuntimeError("Run the profile subcommand first")
    record.update({
        "kind": "deltanet_fused_decode",
        "status": "pass" if not reasons else "fail",
        "session_id": str(uuid.uuid4()),
        "measured_started_utc": started,
        "measured_utc": now_utc(),
        "environment": env,
        "commands": {
            "profile": "HF_HUB_OFFLINE=1 QWEN_BACKBONE_INT8=1 task/qwen/.venv/bin/python -Bu "
                       "task/qwen_deltanet/deltanet_bench.py profile",
            "measure": " ".join([sys.executable, "-Bu", *sys.argv]),
            "verify": "HF_HUB_OFFLINE=1 QWEN_BACKBONE_INT8=1 task/qwen/.venv/bin/python -Bu "
                      "task/qwen_deltanet/deltanet_bench.py verify",
        },
        "base_commit": BASE_COMMIT,
        "seed_path": "task/qwen_prefill/initial.py",
        "candidate_path": "task/qwen_deltanet/initial.py",
        "hashes": hashes(),
        "thresholds": THRESHOLDS,
        "candidate": {
            "implemented": True,
            "description": "two Triton kernels per linear_attn in the INT8 static decode step: "
                           "(1) conv state shift + depthwise conv + SiLU per channel, (2) per "
                           "(value head, 16-wide value tile): q/k BF16 l2norm emulation, head "
                           "mapping, beta/g gates, FP32 recurrent update of the owned state "
                           "columns and core output; gated RMSNorm, INT8 GEMVs, prefill and LM head "
                           "unchanged; any other configuration falls back to the seed code",
        },
        **res,
        "verdict": {"pass": not reasons, "reasons": reasons,
                    "criteria": "replica speedup >= 1.05; both teacher-forced methods: ppl ratio "
                                "<= 1.005 and argmax agreement vs seed >= 0.99; replica modes and "
                                "timed tokens exact; all boundary checks ok"},
    })
    record.pop("stop_reason", None)
    IMPL_PATH.write_text(json.dumps(record, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    print(f"status={record['status']} reasons={reasons}", file=sys.stderr)


REQUIRED = ("status", "session_id", "environment", "commands", "hashes", "profile", "step_time",
            "replica", "teacher_forced", "boundary_checks", "verdict", "thresholds")


def recompute(record):
    """保存された生の値から派生値と判定を再計算し、記録と照合する。"""
    errors = []

    def close(a, b, what, tol=1e-9):
        if not (abs(a - b) <= tol * max(1.0, abs(b))):
            errors.append(f"{what}: recorded {b} != recomputed {a}")

    rep = record["replica"]
    meds = {}
    for name in ("seed", "candidate"):
        runs = [r for r in rep[name]["runs"] if r["kind"] == "timed"]
        if len(runs) != 3:
            errors.append(f"{name}: expected 3 timed replica runs")
        tps = [r["token_count"] / r["seconds"] for r in runs]
        meds[name] = median(tps)
        close(meds[name], rep[name]["median_decode_tok_s"], f"{name} replica median")
    close(meds["candidate"] / meds["seed"], rep["speedup"], "replica speedup")
    tf = record["teacher_forced"]
    for key in ("method_prefill", "method_decode_graph"):
        m = tf[key]
        for name in ("seed", "candidate"):
            nll = sum(p["nll_sum"] for p in m[name]["per_prompt"])
            cnt = sum(p["scored_tokens"] for p in m[name]["per_prompt"])
            if cnt != 256 or sum(len(a) for a in m[name]["argmax"]) != 256:
                errors.append(f"{key} {name}: expected 256 scored positions")
            close(nll / cnt, m[name]["ce"], f"{key} {name} ce")
        c = compare_tf(m["seed"], m["candidate"])
        close(c["ppl_ratio"], m["comparison"]["ppl_ratio"], f"{key} ppl ratio")
        close(c["argmax_agreement"], m["comparison"]["argmax_agreement"], f"{key} agreement")
    st = summarize_steps(record["step_time"]["per_prompt"])
    for k, v in st.items():
        close(v, record["step_time"][k], f"step_time {k}")
    prof = record["profile"]
    s2 = summarize_profile(prof["raw"])
    close(s2["upper_bound"], prof["summary"]["upper_bound"], "profile bound")
    close(s2["upper_bound_favorable"], prof["summary"]["upper_bound_favorable"], "profile favorable bound")
    reasons = judge(record)
    if (not reasons) != (record["status"] == "pass") or reasons != record["verdict"]["reasons"]:
        errors.append(f"recorded verdict inconsistent with recomputation: {reasons}")
    return errors


def check_copies(errors):
    import subprocess

    for name in COPIES:
        try:
            base = subprocess.run(["git", "-C", str(REPO_ROOT), "show", f"{BASE_COMMIT}:task/qwen_backbone/{name}"],
                                  capture_output=True, check=True).stdout
        except Exception as exc:  # git が使えない場合は記録済みハッシュで代替
            errors.append(f"git show failed for {name}: {exc}")
            continue
        if base != (TASK_DIR / name).read_bytes():
            errors.append(f"{name} is not a byte copy of the base task/qwen_backbone/{name}")


def run_verify(args):
    t0 = time.perf_counter()
    errors = []
    record = json.loads(IMPL_PATH.read_text(encoding="utf-8"))
    status = record.get("status")
    check_copies(errors)
    if status == "stopped_profile_bound":
        return verify_stopped(record, errors, t0)
    if status != "pass":
        print(f"DeltaNet record status is {status!r}, not pass", file=sys.stderr)
        sys.exit(1)
    missing = [k for k in REQUIRED if record.get(k) is None]
    if missing:
        errors.append(f"missing required fields: {missing}")
        report(errors, t0)
    current = hashes()
    for k, v in record["hashes"].items():
        if current.get(k) != v:
            errors.append(f"hash mismatch for {k}")
    errors += recompute(record)
    if errors:
        report(errors, t0)
    # 実環境での再実行（ステップ時間の対は省略し、replica・教師強制・境界チェックを再測定）。
    seed, cand = load_seed(), load_candidate()
    torch, model, tokenizer = PB.setup(seed)
    res = run_session(torch, model, tokenizer, seed, cand, with_steps=False)
    fresh = dict(record)
    fresh.update(res)
    reasons = judge(fresh)
    errors += [f"fresh run: {r}" for r in reasons]
    for name in ("seed", "candidate"):
        if res["replica"][name]["generated_ids"] != record["replica"][name]["generated_ids"]:
            errors.append(f"fresh {name} replica tokens differ from the record")
    for key in ("method_prefill", "method_decode_graph"):
        for name in ("seed", "candidate"):
            a, b = res["teacher_forced"][key][name], record["teacher_forced"][key][name]
            if a["argmax"] != b["argmax"]:
                errors.append(f"fresh {key} {name} argmax differs from the record")
            for pa, pb in zip(a["per_prompt"], b["per_prompt"]):
                if abs(pa["nll_sum"] - pb["nll_sum"]) > 1e-3:
                    errors.append(f"fresh {key} {name} NLL differs for {pa['id']}")
    if res["reference"] != record["reference"]:
        errors.append("reference metadata differs from the record")
    print(f"fresh replica speedup {res['replica']['speedup']:.4f}", file=sys.stderr)
    report(errors, t0)


def verify_stopped(record, errors, t0):
    if sha256_file(CANDIDATE_PATH) != sha256_file(SEED_PATH):
        errors.append("initial.py is not byte-identical to the seed")
    prof = record.get("profile")
    if not prof:
        errors.append("missing profile")
        report(errors, t0)
    s2 = summarize_profile(prof["raw"])
    if abs(s2["upper_bound_favorable"] - prof["summary"]["upper_bound_favorable"]) > 1e-9:
        errors.append("recorded favorable bound inconsistent with raw samples")
    if s2["upper_bound_favorable"] >= STOP_BOUND:
        errors.append("recorded profile does not justify the stop")
    seed = load_seed()
    torch, model, tokenizer = PB.setup(seed)
    _, items, _ = load_items(torch, tokenizer)
    fresh = summarize_profile(profile_session(torch, seed, model, items, 10))
    print(f"fresh favorable bound {fresh['upper_bound_favorable']:.4f}", file=sys.stderr)
    if fresh["upper_bound_favorable"] >= STOP_BOUND:
        errors.append(f"fresh profile bound {fresh['upper_bound_favorable']:.4f} >= {STOP_BOUND}")
    report(errors, t0)


def report(errors, t0):
    elapsed = time.perf_counter() - t0
    if errors:
        for e in errors:
            print(f"VERIFY FAIL: {e}", file=sys.stderr)
        print(f"verify failed in {elapsed:.1f}s", file=sys.stderr)
        sys.exit(1)
    print(f"verify ok in {elapsed:.1f}s", file=sys.stderr)
    sys.exit(0)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("profile")
    sub.add_parser("measure")
    sub.add_parser("verify")
    args = parser.parse_args()
    {"profile": run_profile, "measure": run_measure, "verify": run_verify}[args.cmd](args)


if __name__ == "__main__":
    main()
