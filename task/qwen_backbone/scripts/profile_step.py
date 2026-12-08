"""decode 1ステップの時間内訳を測り、task/qwen_backbone/PROFILE.json に書く。

土台側最適化フェーズの Phase 0。initial.py / evaluate.py は変更しない（evaluate.py は使わない）。
実行: task/qwen/.venv/bin/python（メイン側 venv の絶対パス）で
    $P task/qwen_backbone/scripts/profile_step.py
"""
import bisect
import importlib.util
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path

TASK_DIR = Path(__file__).resolve().parents[1]
EXPECTED_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
MAX_NEW_TOKENS = 256
CTX_SHORT = 512
CTX_LONG = 4096
REFERENCE_TOK_S = 41.89

sys.dont_write_bytecode = True  # task/qwen_backbone/__pycache__ を作らない
spec = importlib.util.spec_from_file_location("qwen_backbone_initial", TASK_DIR / "initial.py")
initial = importlib.util.module_from_spec(spec)
sys.modules["qwen_backbone_initial"] = initial
spec.loader.exec_module(initial)

import torch  # noqa: E402  (initial.py が先に環境変数を整える)
from torch.profiler import ProfilerActivity, profile, record_function  # noqa: E402

assert initial.MODEL_REVISION == EXPECTED_REVISION, initial.MODEL_REVISION
assert not torch.backends.cuda.matmul.allow_tf32  # 選別 head は TF32 で例外になる

LAUNCH_NAMES = {
    "cudaLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernel", "cuLaunchKernelEx",
    "cudaGraphLaunch", "cuGraphLaunch",
}
COPY_NAMES = {"cudaMemcpyAsync", "cudaMemsetAsync", "cudaMemcpy", "cudaMemset"}
REGIONS = ("bb", "gdn", "attn", "ffn", "norm", "embed", "head")


def log(*args):
    print(f"[{time.strftime('%H:%M:%S')}]", *args, flush=True)


def median(xs):
    return float(statistics.median(xs))


def p95(xs):
    s = sorted(xs)
    if not s:
        return float("nan")
    k = (len(s) - 1) * 0.95
    lo, hi = math.floor(k), math.ceil(k)
    return float(s[lo] + (s[hi] - s[lo]) * (k - lo))


def build_input(tokenizer, length):
    data = json.loads((TASK_DIR / "prompts_evolve.json").read_text(encoding="utf-8"))
    text = "".join(p["text"] for p in data["prompts"])
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    assert ids, "empty prompt token list"
    reps = -(-length // len(ids))
    ids = (ids * reps)[:length]
    t = torch.tensor([ids], dtype=torch.long, device="cuda")
    assert t.shape == (1, length)
    return t


def seq_len_of(args, kwargs):
    x = kwargs.get("input_ids")
    if x is None and args:
        x = args[0]
    if x is None:
        x = kwargs.get("inputs_embeds")
    return int(x.shape[1])


def run(model, input_ids):
    return initial.decode_greedy(
        model, input_ids, MAX_NEW_TOKENS, eos_token_id=None, return_logits=False
    )


def region_modules(model):
    """(名前, モジュール) の一覧。bb / head 以外の区間の付け先。"""
    mm = model.model
    out = [("embed", mm.embed_tokens), ("norm", mm.norm)]
    n_gdn = n_attn = 0
    for layer in mm.layers:
        if layer.layer_type == "linear_attention":
            out.append(("gdn", layer.linear_attn))
            n_gdn += 1
        elif layer.layer_type == "full_attention":
            out.append(("attn", layer.self_attn))
            n_attn += 1
        else:
            raise ValueError(layer.layer_type)
        out.append(("ffn", layer.mlp))
        out.append(("norm", layer.input_layernorm))
        out.append(("norm", layer.post_attention_layernorm))
    return out, n_gdn, n_attn


# ---------------------------------------------------------------- 壁時間

def timed_runs(model, input_ids, n):
    times = []
    for _ in range(n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        run(model, input_ids)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return times


def hooked_step_walls(model, input_ids, n):
    diffs = []
    for _ in range(n):
        stamps = []

        def pre(module, args, kwargs):
            if seq_len_of(args, kwargs) == 1:
                torch.cuda.synchronize()
                stamps.append(time.perf_counter())

        h = model.model.register_forward_pre_hook(pre, with_kwargs=True)
        try:
            run(model, input_ids)
        finally:
            h.remove()
        diffs += [(b - a) * 1e3 for a, b in zip(stamps, stamps[1:])]
    return diffs


# ---------------------------------------------------------------- head の差し替え

class HeadPatch:
    """decode_greedy が使う head の record_replay を差し替え、replay を包む。"""

    def __init__(self, head, wrap):
        self.head, self.wrap = head, wrap

    def __enter__(self):
        original = type(self.head).record_replay.__get__(self.head)
        wrap = self.wrap

        def patched(steps):
            return wrap(original(steps))

        self.head.record_replay = patched
        return self

    def __exit__(self, *exc):
        del self.head.record_replay
        return False


# ---------------------------------------------------------------- プロファイラ

def profile_breakdown(model, head, input_ids):
    state = {"decode": False}
    seq_lens = []
    stack = []
    handles = []

    def bb_pre(module, args, kwargs):
        n = seq_len_of(args, kwargs)
        seq_lens.append(n)
        state["decode"] = n == 1
        rf = record_function("bb")
        rf.__enter__()
        stack.append(rf)

    def close(*_):
        stack.pop().__exit__(None, None, None)

    def opener(name):
        def pre(*_):
            rf = record_function(name)
            rf.__enter__()
            stack.append(rf)
        return pre

    handles.append(model.model.register_forward_pre_hook(bb_pre, with_kwargs=True))
    handles.append(model.model.register_forward_hook(close))
    mods, _, _ = region_modules(model)
    for name, m in mods:
        handles.append(m.register_forward_pre_hook(opener(name)))
        handles.append(m.register_forward_hook(close))

    head_calls = {"decode": 0, "prefill": 0}

    def wrap(replay):
        def wrapped():
            if state["decode"]:
                head_calls["decode"] += 1
                with record_function("head"):
                    replay()
            else:
                head_calls["prefill"] += 1
                with record_function("head_prefill"):
                    replay()
        return wrapped

    torch.cuda.synchronize()
    try:
        with HeadPatch(head, wrap):
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                t0 = time.perf_counter()
                run(model, input_ids)
                torch.cuda.synchronize()
                prof_wall = time.perf_counter() - t0
    finally:
        for h in handles:
            h.remove()
    assert not stack, "unbalanced record_function stack"
    return prof, seq_lens, head_calls, prof_wall


def analyze(prof, seq_lens, head_calls):
    events = list(prof.profiler.kineto_results.events())
    cpu, dev = [], []
    for e in events:
        if e.device_type() == torch.autograd.DeviceType.CUDA:
            dev.append(e)
        else:
            cpu.append(e)

    ranges = {}
    for e in cpu:
        if e.name() in REGIONS or e.name() == "head_prefill":
            ranges.setdefault(e.name(), []).append((e.start_ns(), e.end_ns()))
    for v in ranges.values():
        v.sort()

    bb = ranges.get("bb", [])
    assert len(bb) == len(seq_lens), (len(bb), len(seq_lens))
    decode_bb = [r for r, n in zip(bb, seq_lens) if n == 1]
    steps = len(decode_bb)
    assert steps == head_calls["decode"], (steps, head_calls)
    heads = ranges.get("head", [])
    window = (decode_bb[0][0], max(decode_bb[-1][1], heads[-1][1] if heads else 0))

    launches = {}  # correlation id -> (cpu 時刻, 名前)
    n_launch = n_copy = 0
    for e in cpu:
        name = e.name()
        if name in LAUNCH_NAMES or name in COPY_NAMES:
            t = e.start_ns()
            launches[e.correlation_id()] = (t, name)
            if window[0] <= t <= window[1]:
                if name in LAUNCH_NAMES:
                    n_launch += 1
                else:
                    n_copy += 1

    def inside(name, t):
        rs = ranges.get(name, [])
        i = bisect.bisect_right(rs, (t, float("inf"))) - 1
        return i >= 0 and rs[i][0] <= t <= rs[i][1]

    gpu = {k: 0.0 for k in REGIONS}
    total = 0.0
    n_dev = 0
    n_dev_unlinked = 0
    head_dev_events = 0
    for e in dev:
        if e.is_user_annotation():
            continue  # gpu_user_annotation は範囲の影、カーネルではない
        corr = e.correlation_id()
        info = launches.get(corr)
        if info is None:
            info = launches.get(e.linked_correlation_id())
        if info is None:
            n_dev_unlinked += 1
            continue
        t = info[0]
        if not (window[0] <= t <= window[1]):
            continue
        d = e.duration_ns() / 1e6
        total += d
        n_dev += 1
        for name in REGIONS:
            if inside(name, t):
                gpu[name] += d
                if name == "head":
                    head_dev_events += 1
    per = {k: v / steps for k, v in gpu.items()}
    return {
        "steps": steps,
        "gpu": per,
        "total": total / steps,
        "launch_api_per_step": n_launch / steps,
        "copy_api_per_step": n_copy / steps,
        "device_events_per_step": n_dev / steps,
        "head_device_events": head_dev_events,
        "device_events_unlinked": n_dev_unlinked,
        "window_ms": (window[1] - window[0]) / 1e6,
        "n_kineto_events": len(events),
        "n_device_events_all": len(dev),
    }


# ---------------------------------------------------------------- CUDA Event 区間

def event_spans(model, head, input_ids):
    """hook の場所に CUDA Event を置いて区間を測る（プロファイラ無し、起動待ちの隙間込み）。"""
    state = {"decode": False}
    spans = {k: [] for k in REGIONS}
    step_marks = []
    stack = []
    handles = []

    def new_event():
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def bb_pre(module, args, kwargs):
        state["decode"] = seq_len_of(args, kwargs) == 1
        if state["decode"]:
            ev = new_event()
            step_marks.append(ev)
            stack.append(("bb", ev))

    def closer(*_):
        if state["decode"]:
            name, ev = stack.pop()
            spans[name].append((ev, new_event()))

    def opener(name):
        def pre(*_):
            if state["decode"]:
                stack.append((name, new_event()))
        return pre

    handles.append(model.model.register_forward_pre_hook(bb_pre, with_kwargs=True))
    handles.append(model.model.register_forward_hook(closer))
    mods, _, _ = region_modules(model)
    for name, m in mods:
        handles.append(m.register_forward_pre_hook(opener(name)))
        handles.append(m.register_forward_hook(closer))

    def wrap(replay):
        def wrapped():
            if state["decode"]:
                ev = new_event()
                replay()
                spans["head"].append((ev, new_event()))
            else:
                replay()
        return wrapped

    try:
        with HeadPatch(head, wrap):
            run(model, input_ids)
            torch.cuda.synchronize()
    finally:
        for h in handles:
            h.remove()
    assert not stack, "unbalanced event stack"
    steps = len(step_marks)
    out = {k: sum(a.elapsed_time(b) for a, b in v) / steps for k, v in spans.items()}
    step_gaps = [a.elapsed_time(b) for a, b in zip(step_marks, step_marks[1:])]
    return {"spans": out, "step_ms": median(step_gaps), "steps": steps}


class _Cudart:
    """torch と同じ libcudart の外部 Event（グラフ内に置ける timing Event）。"""

    def __init__(self):
        import ctypes
        import glob
        import os
        import nvidia.cuda_runtime as cr
        libs = sorted(glob.glob(os.path.join(cr.__path__[0], "lib", "libcudart.so*")))
        self.ct = ctypes
        self.rt = ctypes.CDLL(libs[0])
        self.events = []

    def check(self, status, op):
        if status != 0:
            raise RuntimeError(f"{op} failed: cudaError {status}")

    def record(self):
        """新しい Event を作り、現在のストリームに cudaEventRecordExternal で記録する。"""
        e = self.ct.c_void_p()
        self.check(self.rt.cudaEventCreate(self.ct.byref(e)), "cudaEventCreate")
        self.events.append(e)
        stream = self.ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        self.check(self.rt.cudaEventRecordWithFlags(e, stream, 1), "cudaEventRecordWithFlags")
        return e

    def elapsed(self, a, b):
        f = self.ct.c_float()
        self.check(self.rt.cudaEventElapsedTime(self.ct.byref(f), a, b), "cudaEventElapsedTime")
        return f.value

    def destroy(self):
        for e in self.events:
            self.rt.cudaEventDestroy(e)
        self.events = []


GRAPH_ADVANCE = 128  # 捕捉する位置 = 512 + 128（256 トークン生成の平均位置）
GRAPH_REPLAYS = 100
GRAPH_WARMUP = 30  # GPU クロックが上がるまでの再生は捨てる


def graph_breakdown(model, input_ids):
    """使い捨てのキャッシュで decode 1ステップ（backbone + hidden コピー）を CUDA グラフに捕捉する。

    A: 計測用の仕掛け無しで捕捉 → ノード数（= backbone 側のカーネル起動数）と再生時間。
    B: hook の場所に外部 timing Event（cudaEventRecordExternal）を置いて捕捉 → 再生すると
       起動待ちの隙間の無い、区間ごとの GPU 実行時間が出る。
    CUPTI が使えない環境での GPU 内訳の出どころ。
    """
    import collections
    import re
    import tempfile
    rt = _Cudart()
    handles = []
    try:
        with torch.inference_mode():
            out = model.model(input_ids=input_ids, past_key_values=None, use_cache=True)
            cache = out.past_key_values
            cur = input_ids[:, -1:].clone()
            for _ in range(GRAPH_ADVANCE):
                out = model.model(input_ids=cur, past_key_values=cache, use_cache=True)
            hidden = torch.empty((1, out.last_hidden_state.shape[-1]),
                                 dtype=out.last_hidden_state.dtype, device=input_ids.device)
            torch.cuda.synchronize()

            def step():
                o = model.model(input_ids=cur, past_key_values=cache, use_cache=True)
                hidden.copy_(o.last_hidden_state[:, -1, :])

            # A: 仕掛け無し
            ga = torch.cuda.CUDAGraph()
            ga.enable_debug_mode()
            with torch.cuda.graph(ga):
                step()
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "step.dot"
                ga.debug_dump(str(path))
                txt = path.read_text(errors="replace")
            nodes = dict(collections.Counter(re.findall(r'label="\{(\w+)', txt)))
            plain = []
            for _ in range(GRAPH_WARMUP + GRAPH_REPLAYS):
                a = torch.cuda.Event(enable_timing=True)
                b = torch.cuda.Event(enable_timing=True)
                a.record()
                ga.replay()
                b.record()
                torch.cuda.synchronize()
                plain.append(a.elapsed_time(b))
            plain = plain[GRAPH_WARMUP:]

            # B: 区間ごとの外部 Event
            spans = []
            stack = []

            def opener(name):
                def pre(*_args, **_kw):
                    stack.append((name, rt.record()))
                return pre

            def closer(*_):
                name, ev = stack.pop()
                spans.append((name, ev, rt.record()))

            handles.append(model.model.register_forward_pre_hook(opener("bb")))
            handles.append(model.model.register_forward_hook(closer))
            mods, _, _ = region_modules(model)
            for name, m in mods:
                handles.append(m.register_forward_pre_hook(opener(name)))
                handles.append(m.register_forward_hook(closer))
            gb = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gb):
                begin = rt.record()
                step()
                end = rt.record()
            for h in handles:
                h.remove()
            handles = []
            assert not stack
            per = {k: [] for k in REGIONS if k != "head"}
            total = []
            for i in range(GRAPH_WARMUP + GRAPH_REPLAYS):
                gb.replay()
                torch.cuda.synchronize()
                if i < GRAPH_WARMUP:
                    continue
                acc = {k: 0.0 for k in per}
                for name, a, b in spans:
                    acc[name] += rt.elapsed(a, b)
                for k in per:
                    per[k].append(acc[k])
                total.append(rt.elapsed(begin, end))
            torch.cuda.synchronize()
            del ga, gb, cache, out
    finally:
        for h in handles:
            h.remove()
        torch.cuda.synchronize()
        rt.destroy()
    return {
        "nodes": nodes,
        "plain_replay_ms": median(plain),
        "regions": {k: median(v) for k, v in per.items()},
        "total_ms": median(total),
        "n_events": len(spans),
        "position": int(input_ids.shape[1]) + GRAPH_ADVANCE,
    }


def head_event_ms(model, head, input_ids, n):
    times = []
    state = {"decode": False}

    def pre(module, args, kwargs):
        state["decode"] = seq_len_of(args, kwargs) == 1

    def wrap(replay):
        def wrapped():
            if not state["decode"]:
                replay()
                return
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            replay()
            b.record()
            pairs.append((a, b))
        return wrapped

    for _ in range(n):
        pairs = []
        h = model.model.register_forward_pre_hook(pre, with_kwargs=True)
        try:
            with HeadPatch(head, wrap):
                run(model, input_ids)
                torch.cuda.synchronize()
        finally:
            h.remove()
        times += [a.elapsed_time(b) for a, b in pairs]
    return median(times), len(times)


def main():
    t_start = time.perf_counter()
    torch.manual_seed(0)
    log("loading model")
    model, tokenizer = initial.load_model_and_tokenizer()
    ids512 = build_input(tokenizer, CTX_SHORT)
    ids4096 = build_input(tokenizer, CTX_LONG)
    _, n_gdn, n_attn = region_modules(model)

    # 1. ウォームアップ
    log("warmup x3 (ctx512)")
    for _ in range(3):
        run(model, ids512)
    torch.cuda.synchronize()
    head = initial._head_for(model.lm_head.weight)
    assert head.record_graph is not None, "head not cached by decode_greedy"

    # 2. 壁時間
    log("wall x5 (no hooks)")
    walls = timed_runs(model, ids512, 5)
    log("wall x3 (bb pre-hook)")
    step_walls = hooked_step_walls(model, ids512, 3)
    step_wall_ms = median(step_walls)

    # 3. GPU 内訳（torch.profiler）
    log("profiler x1")
    prof, seq_lens, head_calls, prof_wall = profile_breakdown(model, head, ids512)
    log("analyzing trace")
    a = analyze(prof, seq_lens, head_calls)
    del prof
    cupti_ok = a["n_device_events_all"] > 0

    if cupti_ok and a["head_device_events"] > 0 and a["gpu"]["head"] > 0:
        lm_head_ms, lm_head_source = a["gpu"]["head"], "profiler"
        head_event = None
    else:
        log("head kernels invisible to profiler -> CUDA Event x3")
        head_event, _ = head_event_ms(model, head, ids512, 3)
        lm_head_ms, lm_head_source = head_event, "cuda_event"

    # 4. CUDA Event の区間（参考値、起動待ちの隙間込み）
    log("CUDA Event spans x1")
    ev = event_spans(model, head, ids512)
    spans = ev["spans"]

    # 5. 文脈4096
    log("ctx4096 warmup x1 + hooked x3")
    run(model, ids4096)
    torch.cuda.synchronize()
    walls4096 = hooked_step_walls(model, ids4096, 3)

    # 追加: 1ステップの CUDA グラフ捕捉（起動数・隙間無しの GPU 内訳）。
    # CUPTI が無い環境（WSL2 + driver 528 では CUPTI_ERROR_NOT_INITIALIZED）では内訳の出どころになる。
    log("capturing one decode step as CUDA graphs (node count + in-graph timing events)")
    try:
        gb = graph_breakdown(model, ids512)
        graph_error = None
    except Exception as exc:
        if not cupti_ok:
            raise
        gb, graph_error = None, f"{type(exc).__name__}: {exc}"

    if cupti_ok:
        g = dict(a["gpu"])
        step_gpu_total = a["total"]
        if lm_head_source == "cuda_event":
            step_gpu_total += lm_head_ms  # プロファイラに見えない head 分を足す
        kernel_launches = a["launch_api_per_step"]
        method = (
            "torch.profiler (CPU+CUDA) kineto events via prof.profiler.kineto_results.events(): "
            "each CUDA device event (kernel/memcpy/memset) is linked by correlation id to its CPU "
            "launch API event (cudaLaunchKernel/cuLaunchKernel/cudaGraphLaunch/...), and its duration "
            "is attributed to every record_function range (bb/gdn/attn/ffn/norm/embed/head) whose CPU "
            "interval contains that launch timestamp. Only launches inside the decode window (first "
            "seq_len==1 'bb' start .. last decode 'head' end) are counted; values are divided by the "
            "number of decode steps. kernel_launches = launch API calls per step (cudaGraphLaunch = 1)."
        )
    else:
        g = dict(gb["regions"])
        # bb 開始→hidden コピー終了（グラフ内 Event）＋ head 再生（CUDA Event）
        step_gpu_total = gb["total_ms"] + lm_head_ms
        # backbone + hidden コピーのカーネルノード数 + head の cudaGraphLaunch 1回
        kernel_launches = float(gb["nodes"].get("KERNEL", 0) + 1)
        method = (
            "cuda_graph_event (torch.profiler ran, but CUPTI failed to initialize on this host "
            "[WSL2, CUPTI_ERROR_NOT_INITIALIZED], so its trace has no CUDA device events; "
            "discrepancy.profiler_device_events == 0). Fallback: one decode step (model.model on a "
            "seq_len 1 input + the hidden-state copy, exactly the eager per-step work of _record_tokens "
            "minus the head replay) is captured into a CUDA graph on a throwaway cache advanced to "
            "position 512+128 (the mean position of a 256-token run). Capture B places external timing "
            "events (cudaEventRecordWithFlags(..., cudaEventRecordExternal) via ctypes on torch's "
            "libcudart) at the same hook points as the profiler ranges (model.model='bb', linear_attn="
            "'gdn', self_attn='attn', mlp='ffn', input/post_attention_layernorm + final norm='norm', "
            "embed_tokens='embed'); replaying it gives back-to-back GPU execution time per region "
            "without CPU launch gaps (median of 100 replays after 30 warm-up replays). Capture A (no events) gives the node count "
            "via CUDAGraph.debug_dump: kernel_launches = KERNEL nodes + 1 cudaGraphLaunch for the head. "
            "step_gpu_total_ms = B's bb-start -> copy-end + lm_head_ms. lm_head_ms = median per-replay "
            "torch.cuda.Event around the head's record graph over 3 decode_greedy runs (cuda_event). "
            "Same kernels as eager, but graph replay may shave inter-kernel latency, so these are "
            "lower-bound GPU times; values are per decode step."
        )

    backbone_ms = g["bb"]
    parts = g["gdn"] + g["attn"] + g["ffn"] + g["norm"] + g["embed"]
    other_raw = backbone_ms - parts
    e2e = MAX_NEW_TOKENS / median(walls)

    discrepancy = {
        "other_backbone_raw_ms": other_raw,
        "other_backbone_negative": other_raw < 0,
        "e2e_vs_reference_tok_s": {"measured": e2e, "reference": REFERENCE_TOK_S,
                                   "rel_diff": e2e / REFERENCE_TOK_S - 1},
        "profiled_run_wall_per_step_ms": prof_wall * 1e3 / MAX_NEW_TOKENS,
        "profiled_vs_unhooked_wall_ratio": prof_wall / median(walls),
        "cupti_available": cupti_ok,
        "profiler_device_events": a["n_device_events_all"],
        "event_span_step_ms_vs_step_wall_ms": {"event_span_step_ms": ev["step_ms"],
                                               "step_wall_ms": step_wall_ms},
        "span_minus_gpu_ms": {k: spans[k] - (lm_head_ms if k == "head" else g[k])
                              for k in REGIONS},
        "gpu_total_minus_bb_minus_head_ms": step_gpu_total - backbone_ms - lm_head_ms,
        "device_events_unlinked": a["device_events_unlinked"],
        "notes": [
            "step_wall_ms は bb pre-hook で synchronize するため、本番（非同期）の1ステップより"
            "同期の分だけ長く、CPU と GPU の重なりも消える。e2e_tok_s_median は hook 無しの5回。",
            "python_overhead_ms = step_wall_ms - step_gpu_total_ms は、GPU が遊んでいる時間"
            "（Python＋カーネル起動の CPU 時間）の近似。",
            "CUPTI が無いときの GPU 内訳はグラフ再生（GPU が連続で回り、クロックが上がった状態）の値。"
            "本番の eager decode では GPU が大半の時間遊んでいるため、カーネル単体はこれより遅い"
            "ことがある（backbone_span_ms 等は起動待ち込みの上限）。",
        ],
    }
    if gb is not None:
        discrepancy.update({
            "graph_nodes": gb["nodes"],
            "graph_position": gb["position"],
            "graph_n_timing_events": gb["n_events"],
            # A（Event 無し）の再生を外側の torch.cuda.Event で挟んだ値。B との差 ≈ グラフ内 Event
            # （約100個）のコスト。区間の値はこの分だけ大きめに出る。最初の再生ではクロック等で逆転もありうる。
            "graph_plain_replay_incl_launch_ms": gb["plain_replay_ms"],
            # B のグラフ内 Event（bb 開始→コピー終了）。起動の遅れを含まない。
            "graph_event_bb_plus_copy_ms": gb["total_ms"],
            "graph_event_minus_plain_replay_ms": gb["total_ms"] - gb["plain_replay_ms"],
            "graph_regions_ms": gb["regions"],
        })
    discrepancy["graph_capture_error"] = graph_error
    if head_event is not None and cupti_ok:
        discrepancy["lm_head_profiler_ms"] = a["gpu"]["head"]

    result = {
        "step_wall_ms": step_wall_ms,
        "step_wall_p95_ms": p95(step_walls),
        "e2e_tok_s_median": e2e,
        "backbone_ms": backbone_ms,
        "gdn_ms": g["gdn"],
        "attn_ms": g["attn"],
        "ffn_ms": g["ffn"],
        "norm_ms": g["norm"],
        "embed_ms": g["embed"],
        "other_backbone_ms": max(other_raw, 0.0),
        "lm_head_ms": lm_head_ms,
        "lm_head_source": lm_head_source,
        "step_gpu_total_ms": step_gpu_total,
        "python_overhead_ms": step_wall_ms - step_gpu_total,
        "kernel_launches": kernel_launches,
        "backbone_span_ms": spans["bb"],
        "gdn_span_ms": spans["gdn"],
        "attn_span_ms": spans["attn"],
        "ffn_span_ms": spans["ffn"],
        "norm_span_ms": spans["norm"],
        "embed_span_ms": spans["embed"],
        "lm_head_span_ms": spans["head"],
        "step_span_ms": ev["step_ms"],
        "ctx4096_step_wall_ms": median(walls4096),
        "ctx4096_step_wall_p95_ms": p95(walls4096),
        "method": method,
        "meta": {
            "model_revision": initial.MODEL_REVISION,
            "model_id": initial.MODEL_ID,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "python": platform.python_version(),
            "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "max_new_tokens": MAX_NEW_TOKENS,
            "ctx": CTX_SHORT,
            "ctx_long": CTX_LONG,
            "prompt_join": "concatenate prompts_evolve.json texts with '' then repeat token ids",
            "decode_steps_per_run": a["steps"],
            "n_step_wall_samples": len(step_walls),
            "n_ctx4096_step_wall_samples": len(walls4096),
            "n_layers_gdn": n_gdn,
            "n_layers_attn": n_attn,
            "unhooked_walls_s": walls,
            "kineto_events": a["n_kineto_events"],
            "elapsed_s": None,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        },
        "discrepancy": discrepancy,
    }
    if cupti_ok:
        result["memcpy_memset_calls"] = a["copy_api_per_step"]
        result["device_events_per_step"] = a["device_events_per_step"]
    result["meta"]["elapsed_s"] = time.perf_counter() - t_start
    out = TASK_DIR / "PROFILE.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"wrote {out} in {result['meta']['elapsed_s']:.1f}s")
    for k in ("step_wall_ms", "e2e_tok_s_median", "backbone_ms", "gdn_ms", "attn_ms", "ffn_ms",
              "norm_ms", "embed_ms", "other_backbone_ms", "lm_head_ms", "step_gpu_total_ms",
              "python_overhead_ms", "kernel_launches", "ctx4096_step_wall_ms"):
        print(f"  {k:24s} {result[k]:.4f}")
    print("  graph", gb and {k: gb[k] for k in ("nodes", "plain_replay_ms", "total_ms")})


if __name__ == "__main__":
    main()
