import os
import sys
from pathlib import Path

# Hub の初期化前に認証情報を外し、専用 venv 内へキャッシュを固定する。
for variable in (
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HUGGINGFACE_HUB_TOKEN",
    "HF_TOKEN_PATH",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "TRANSFORMERS_CACHE",
    "HF_XET_CACHE",
):
    os.environ.pop(variable, None)
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_HOME"] = str(Path(sys.prefix) / "hf-home")

import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM


MODEL_ID = "Qwen/Qwen3.5-0.8B"
MODEL_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"


def load_model_and_tokenizer(device="cuda", dtype=torch.bfloat16):
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, token=False
    )
    model = Qwen3_5ForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, token=False, dtype=dtype
    ).to(device).eval()
    return model, tokenizer


# EVOLVE-BLOCK-START
import ctypes
import json
import triton
import triton.language as tl
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
_VOCAB = 248320
_HIDDEN = 1024
_CAP = 64
_U32 = 2.0 ** -24
_HEADS = {}
_MAX_CONTEXT = 8192
def _gamma(n):
    return n * _U32 / (1 - n * _U32)
def _round_up_f32(x):
    rounded = x.float()
    return torch.where(
        rounded.double() < x,
        torch.nextafter(rounded, torch.full_like(rounded, float("inf"))),
        rounded,
    )
@triton.jit
def _reset(overflow, cursor):
    tl.store(overflow, 0)
    tl.store(cursor, 0)
@triton.jit
def _prepare_hidden(h, norm, HN_UP: tl.constexpr):
    cols = tl.arange(0, 256)
    h0 = tl.load(h + cols).to(tl.float32)
    h1 = tl.load(h + cols + 256).to(tl.float32)
    h2 = tl.load(h + cols + 512).to(tl.float32)
    h3 = tl.load(h + cols + 768).to(tl.float32)
    squares = h0 * h0
    squares += h1 * h1
    squares += h2 * h2
    squares += h3 * h3
    tl.store(norm, tl.sqrt_rn(tl.sum(squares, axis=0)) * HN_UP)
@triton.jit
def _intervals(q, scale, b, h, norm, upper, lower_max,
               V: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
               TK: tl.constexpr, MMA: tl.constexpr):
    tile = tl.program_id(0)
    rows = tile * R + tl.arange(0, R)
    valid = rows < V
    cols = tl.arange(0, TK)
    if MMA:
        lanes = tl.arange(0, 16)
        acc = tl.zeros((R, 16), tl.float32)
        # INT8 は BF16 で正確に表現でき、積は FP32 で正確に表現できる。
        for block in range(K // TK):
            k = block * TK + cols
            weights = tl.load(
                q + rows[:, None] * K + k[None, :],
                mask=valid[:, None], other=0,
            ).to(tl.bfloat16)
            hidden = tl.load(h + k)
            rhs = tl.where(lanes[None, :] == 0, hidden[:, None], 0).to(tl.bfloat16)
            acc = tl.dot(weights, rhs, acc)
        dot = tl.sum(tl.where(lanes[None, :] == 0, acc, 0.0), axis=1)
    else:
        acc = tl.zeros((R, TK), tl.float32)
        for block in tl.static_range(K // TK):
            k = block * TK + cols
            weights = tl.load(
                q + rows[:, None] * K + k[None, :],
                mask=valid[:, None], other=0,
            ).to(tl.float32)
            hidden = tl.load(h + k).to(tl.float32)
            acc += weights * hidden[None, :]
        dot = tl.sum(acc, axis=1)
    c = dot * tl.load(scale + rows, mask=valid, other=1.0)
    radius = (
        tl.load(b + rows, mask=valid, other=0.0) * tl.load(norm)
        + 1e-5 * tl.abs(c) + 1e-6
    )
    tl.store(upper + rows, c + radius, mask=valid)
    tl.store(lower_max + tile, tl.max(tl.where(valid, c - radius, float("-inf")), axis=0))
@triton.jit
def _threshold(lower_max, threshold, count, N: tl.constexpr, B: tl.constexpr):
    offsets = tl.arange(0, B)
    tau = tl.max(
        tl.load(lower_max + offsets, mask=offsets < N, other=float("-inf")), axis=0,
    )
    tl.store(threshold, tau - (tl.abs(tau) * 0.015625 + 1e-6))
    tl.store(count, 0)
@triton.jit
def _pack_survivors(upper, threshold, indices, count,
                    V: tl.constexpr, CAP: tl.constexpr, B: tl.constexpr):
    rows = tl.program_id(0) * B + tl.arange(0, B)
    valid = rows < V
    u = tl.load(upper + rows, mask=valid, other=float("-inf"))
    keep = valid & (u >= tl.load(threshold))
    n = tl.sum(keep.to(tl.int32), axis=0)
    if n > 0:
        first = tl.atomic_add(count, n, sem="relaxed")
        pos = first + tl.cumsum(keep.to(tl.int32), axis=0) - 1
        tl.store(indices + pos, rows.to(tl.int64), mask=keep & (pos < CAP))
@triton.jit
def _gather(weight, indices, count, gathered, K: tl.constexpr, CAP: tl.constexpr):
    slot = tl.program_id(0)
    n = tl.load(count)
    source = tl.load(
        indices + tl.where(slot < tl.minimum(n, CAP), slot, 0),
        mask=n > 0, other=0,
    )
    cols = tl.arange(0, K)
    tl.store(gathered + slot * K + cols, tl.load(weight + source * K + cols))
@triton.jit
def _pick(scores, indices, count, overflow, output, history, cursor,
          V: tl.constexpr, CAP: tl.constexpr, RECORD: tl.constexpr,
          HISTORY_CAP: tl.constexpr):
    slots = tl.arange(0, CAP)
    n = tl.load(count)
    valid = slots < n
    values = tl.load(scores + slots, mask=valid, other=float("-inf")).to(tl.float32)
    rows = tl.load(indices + slots, mask=valid, other=V)
    best = tl.max(values, axis=0)
    winner = tl.min(tl.where(valid & (values == best), rows, V), axis=0)
    token = tl.where(winner < V, winner, 0)
    tl.store(output, token)
    if RECORD:
        # 次の入力と生成履歴を同じカーネルから更新する。
        step = tl.load(cursor)
        tl.store(history + step, token, mask=step < HISTORY_CAP)
        tl.store(cursor, step + 1)
    tl.store(overflow, tl.maximum(tl.load(overflow), tl.where(n == 0, CAP + 1, n)))
class _LtGemv:
    """全語彙の参照 GEMV と同じアルゴリズムで候補行を採点する。"""
    def __init__(self, weight):
        import nvidia.cublas
        ct = ctypes
        library_dir = Path(nvidia.cublas.__path__[0]) / "lib"
        self.lt = lt = ct.CDLL(str(library_dir / "libcublasLt.so.11"))
        class Algo(ct.Structure):
            _fields_ = [("data", ct.c_uint64 * 8)]
        class Heuristic(ct.Structure):
            _fields_ = [
                ("algo", Algo), ("ws", ct.c_size_t), ("state", ct.c_int),
                ("waves", ct.c_float), ("reserved", ct.c_int * 4),
            ]
        self.handle = ct.c_void_p()
        self.check(lt.cublasLtCreate(ct.byref(self.handle)), "create")
        self.desc = ct.c_void_p()
        self.check(lt.cublasLtMatmulDescCreate(ct.byref(self.desc), 68, 0), "descriptor")
        for attr, value in ((3, 1), (4, 0)):
            op = ct.c_int32(value)
            self.check(lt.cublasLtMatmulDescSetAttribute(
                self.desc, attr, ct.byref(op), 4), "transpose")
        def layout(rows, cols):
            result = ct.c_void_p()
            self.check(lt.cublasLtMatrixLayoutCreate(
                ct.byref(result), 14, ct.c_uint64(rows), ct.c_uint64(cols),
                ct.c_int64(rows)), "layout")
            return result
        self.B = layout(_HIDDEN, 1)
        self.A = layout(_HIDDEN, _CAP)
        self.C = layout(_CAP, 1)
        full_a, full_c = layout(_HIDDEN, _VOCAB), layout(_VOCAB, 1)
        pref = ct.c_void_p()
        self.check(lt.cublasLtMatmulPreferenceCreate(ct.byref(pref)), "preference")
        try:
            ws = ct.c_uint64(8519680)
            self.check(lt.cublasLtMatmulPreferenceSetAttribute(
                pref, 1, ct.byref(ws), 8), "workspace preference")
            alignment = ct.c_uint32(16)
            for attr in (5, 6, 7, 8):
                self.check(lt.cublasLtMatmulPreferenceSetAttribute(
                    pref, attr, ct.byref(alignment), 4), "alignment preference")
            heuristic, returned = Heuristic(), ct.c_int()
            self.check(lt.cublasLtMatmulAlgoGetHeuristic(
                self.handle, self.desc, full_a, self.B, full_c, full_c, pref, 1,
                ct.byref(heuristic), ct.byref(returned)), "heuristic")
            if returned.value != 1 or heuristic.state != 0 or heuristic.ws != 0:
                raise RuntimeError("No matching workspace-free cuBLASLt algorithm")
            self.algo = heuristic.algo
            checked = Heuristic()
            self.check(lt.cublasLtMatmulAlgoCheck(
                self.handle, self.desc, self.A, self.B, self.C, self.C,
                ct.byref(self.algo), ct.byref(checked)), "algorithm check")
            if checked.ws != 0:
                raise RuntimeError("Candidate scoring requires a workspace")
            self.alpha, self.beta = ct.c_float(1.0), ct.c_float(0.0)
            generator = torch.Generator(device=weight.device).manual_seed(0)
            h = (
                torch.randn(1, _HIDDEN, device=weight.device, generator=generator) * 4
            ).bfloat16()
            out = torch.empty(_VOCAB, device=weight.device, dtype=torch.bfloat16)
            self.run(weight, h, out, full_a, full_c)
            if not torch.equal(out.view(torch.int16), F.linear(h, weight)[0].view(torch.int16)):
                raise RuntimeError("cuBLASLt scoring differs from reference F.linear")
        finally:
            lt.cublasLtMatmulPreferenceDestroy(pref)
            lt.cublasLtMatrixLayoutDestroy(full_a)
            lt.cublasLtMatrixLayoutDestroy(full_c)
    @staticmethod
    def check(status, operation):
        if status != 0:
            raise RuntimeError(f"cuBLASLt {operation} failed: status {status}")
    def run(self, weight, h, out, a, c):
        ct = ctypes
        ptr = ct.c_void_p
        self.check(self.lt.cublasLtMatmul(
            self.handle, self.desc, ct.byref(self.alpha), ptr(weight.data_ptr()), a,
            ptr(h.data_ptr()), self.B, ct.byref(self.beta), ptr(out.data_ptr()), c,
            ptr(out.data_ptr()), c, ct.byref(self.algo), None, ct.c_size_t(0),
            ptr(torch.cuda.current_stream(h.device).cuda_stream)), "matmul")
    def __call__(self, weight, h, out):
        self.run(weight, h, out, self.A, self.C)
class _Screen:
    def __init__(self, weight):
        self.weight = weight
        device = weight.device
        def empty(shape, dtype=torch.float32):
            return torch.empty(shape, dtype=dtype, device=device)
        if weight.dtype != torch.bfloat16 or weight.shape != (_VOCAB, _HIDDEN):
            raise ValueError("Expected the Qwen3.5-0.8B BF16 LM head")
        self.mma = torch.cuda.get_device_capability(device)[0] >= 8
        self.rows = 64 if self.mma else 32
        self.tile_k = 64 if self.mma else 256
        self.tiles = triton.cdiv(_VOCAB, self.rows)
        self.q = empty(weight.shape, torch.int8)
        self.scale = empty((_VOCAB,))
        self.b = empty((_VOCAB,))
        gamma = _gamma(1025)
        for start in range(0, _VOCAB, 16384):
            span = slice(start, start + 16384)
            w = weight[span].double()
            scale = (w.abs().amax(dim=1) / 127).float()
            scale = torch.where(scale > 0, scale, torch.ones_like(scale))
            q = (w / scale.double()[:, None]).round().clamp(-127, 127)
            reconstructed = q * scale.double()[:, None]
            bound = (
                (w - reconstructed).norm(dim=1) * (1 + 1e-12)
                + gamma * (reconstructed.norm(dim=1) + w.norm(dim=1)) * (1 + 1e-12)
            ) * (1 + 1e-4)
            self.q[span] = q.to(torch.int8)
            self.scale[span] = scale
            self.b[span] = _round_up_f32(bound)
        self.hidden = empty((1, _HIDDEN), torch.bfloat16)
        self.norm = empty((1,))
        self.upper = empty((_VOCAB,))
        self.lower_max = empty((self.tiles,))
        self.threshold = empty((1,))
        self.indices = empty((_CAP,), torch.int64)
        self.count = empty((1,), torch.int32)
        self.overflow = empty((1,), torch.int32)
        self.gathered = empty((_CAP, _HIDDEN), torch.bfloat16)
        self.scores = empty((_CAP,), torch.bfloat16)
        self.output = empty((1,), torch.int64)
        self.token_input = self.output[:, None]
        self.cursor = empty((1,), torch.int64)
        self.lt = _LtGemv(weight)
        self.history = None
        self.record_graph = None
        self.token_graph = None
    def launch(self, h, history=None):
        _prepare_hidden[(1,)](h, self.norm, 1 + 2 * _gamma(1026))
        _intervals[(self.tiles,)](
            self.q, self.scale, self.b, h, self.norm, self.upper, self.lower_max,
            _VOCAB, _HIDDEN, self.rows, self.tile_k, self.mma, num_warps=4,
        )
        _threshold[(1,)](
            self.lower_max, self.threshold, self.count, self.tiles,
            triton.next_power_of_2(self.tiles),
            num_warps=8, enable_fp_fusion=False,
        )
        _pack_survivors[(triton.cdiv(_VOCAB, 1024),)](
            self.upper, self.threshold, self.indices, self.count, _VOCAB, _CAP, 1024,
        )
        _gather[(_CAP,)](self.weight, self.indices, self.count, self.gathered, _HIDDEN, _CAP)
        self.lt(self.gathered, h, self.scores)
        _pick[(1,)](
            self.scores, self.indices, self.count, self.overflow, self.output,
            self.output if history is None else history, self.cursor,
            _VOCAB, _CAP, history is not None, 0 if history is None else history.numel(),
        )
    def capture(self, history=None):
        device = self.hidden.device
        current = torch.cuda.current_stream(device)
        side = torch.cuda.Stream(device=device)
        side.wait_stream(current)
        with torch.cuda.stream(side):
            # ウォームアップ中も履歴の添字と隠れ状態を初期化しておく。
            _reset[(1,)](self.overflow, self.cursor)
            self.launch(self.hidden, history)
        current.wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.launch(self.hidden, history)
        return graph
    def record_replay(self, steps):
        if self.history is None or steps > self.history.numel():
            capacity = max(128, triton.next_power_of_2(steps))
            history = self.output.new_empty((capacity,))
            graph = self.capture(history)
            self.record_graph = graph
            self.history = history
        return self.record_graph.replay
    def one(self, h):
        self.hidden.copy_(h)
        if self.token_graph is None:
            self.token_graph = self.capture()
        self.token_graph.replay()
        return self.output
def _head_for(weight):
    if torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError("Screening requires TF32 matmul to be disabled")
    override = os.environ.get("LM_HEAD_ARTIFACTS_DIR")
    stream = torch.cuda.current_stream(weight.device)
    key = (id(weight), weight.data_ptr(), weight.device, stream.cuda_stream, override)
    head = _HEADS.get(key)
    if head is None:
        directory = (
            Path(override).resolve() if override else
            Path(sys.prefix).resolve().parent / "artifacts" / "lm_head_basis" / MODEL_REVISION
        )
        manifest = directory / "manifest.json"
        if manifest.exists():
            revision = json.loads(manifest.read_text(encoding="utf-8")).get("model_revision")
            if revision != MODEL_REVISION:
                raise ValueError(f"LM head artifacts revision {revision} != {MODEL_REVISION}")
        head = _Screen(weight)
        _HEADS[key] = head
    return head
def _record_tokens(backbone, head, input_ids, steps):
    out = backbone(input_ids=input_ids, past_key_values=None, use_cache=True)
    hidden = head.hidden
    hidden.copy_(out.last_hidden_state[:, -1, :])
    replay = head.record_replay(steps)
    _reset[(1,)](head.overflow, head.cursor)
    replay()
    current = head.token_input
    for _ in range(1, steps):
        out = backbone(input_ids=current, past_key_values=out.past_key_values, use_cache=True)
        hidden.copy_(out.last_hidden_state[:, -1, :])
        replay()
def _decode(model, head, input_ids, steps, eos_token_id, return_logits):
    batch = input_ids.shape[0]
    generated = input_ids.new_empty((batch, steps))
    logits = None
    if return_logits:
        logits = torch.empty(
            (batch, steps, model.config.vocab_size), dtype=model.dtype, device=input_ids.device,
        )
    finished = (
        torch.zeros(batch, dtype=torch.bool, device=input_ids.device)
        if eos_token_id is not None else None
    )
    current, cache = input_ids, None
    weight = model.lm_head.weight
    for step in range(steps):
        out = model.model(input_ids=current, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        h = out.last_hidden_state[:, -1, :]
        if head is None:
            # フォールバックでも、各バッチ行を参照 GEMV で採点する。
            next_ids = torch.cat([F.linear(row[None], weight).argmax(dim=-1) for row in h])
        elif batch == 1:
            next_ids = head.one(h)
        else:
            next_ids = torch.empty(batch, dtype=torch.long, device=h.device)
            for idx in range(batch):
                head.launch(h[idx])
                next_ids[idx:idx + 1].copy_(head.output)
        if finished is not None:
            next_ids = next_ids.masked_fill(finished, eos_token_id)
            finished = next_ids == eos_token_id
        generated[:, step] = next_ids
        if logits is not None:
            logits[:, step, :] = F.linear(h, weight).to(model.dtype)
        current = next_ids[:, None]
    return (generated, logits) if return_logits else generated


@triton.jit
def _rms_mean(x):
    # PyTorch CUDA の単一行の mean と同じ順で FP32 の和を取る。
    even, odd = tl.split(tl.reshape(x * x, (512, 2)))
    x0, x2 = tl.split(tl.reshape(even, (256, 2)))
    x1, x3 = tl.split(tl.reshape(odd, (256, 2)))
    sums = ((x0 + x1) + x2) + x3
    lo, hi = tl.split(tl.trans(tl.reshape(sums, (2, 128))))
    lo, hi = tl.split(tl.trans(tl.reshape(lo + hi, (2, 64))))
    lo, hi = tl.split(tl.trans(tl.reshape(lo + hi, (2, 32))))
    sums = lo + hi
    lanes = tl.arange(0, 32)
    for shift in tl.static_range(5):
        sums = sums + tl.gather(sums, lanes ^ (1 << shift), axis=0)
    return tl.sum(tl.where(lanes == 0, sums, 0.0), axis=0) * (1.0 / 1024)


@triton.jit
def _add_rms_norm(residual, update, weight, rounded, normalized,
                  WIDTH: tl.constexpr, EPS: tl.constexpr):
    cols = tl.arange(0, WIDTH)
    summed = tl.load(residual + cols).to(tl.float32) + tl.load(update + cols).to(tl.float32)
    # 残差を元の dtype に丸め、その値を次の残差加算と正規化で共有する。
    summed = summed.to(residual.dtype.element_ty)
    tl.store(rounded + cols, summed)
    x = summed.to(tl.float32)
    inv_rms = tl.rsqrt(_rms_mean(x) + EPS)
    scale = 1.0 + tl.load(weight + cols).to(tl.float32)
    tl.store(normalized + cols, (x * inv_rms * scale).to(normalized.dtype.element_ty))


def _int8_enabled():
    return os.environ.get("QWEN_BACKBONE_INT8", "0") == "1"


@triton.jit
def _int8_gemv(q, scale, x, y, N, K: tl.constexpr,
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
        # 復元重みと同じく FP32 で code*scale を求めて BF16 に丸め、FP32 で積和する。
        w = (w.to(tl.float32) * s[:, None]).to(tl.bfloat16).to(tl.float32)
        h = tl.load(x + cols, mask=cmask, other=0.0).to(tl.float32)
        acc += w * h[None, :]
    tl.store(y + rows, tl.sum(acc, axis=1).to(tl.bfloat16), mask=valid)


class _Int8Matrix:
    """行ごと対称 INT8 のコードと FP32 scale（複数の線形層を行方向に連結できる）。"""

    def __init__(self, codes, scales):
        self.q = torch.cat(codes).contiguous()
        self.scale = torch.cat(scales).contiguous()
        self.n, self.k = self.q.shape
        if self.k <= 1024 and self.n <= 64:
            self.config = (4, 1024, 4)
        elif self.k <= 1024:
            self.config = (16, 256, 4)
        else:
            self.config = (4, 1024, 4)
        self.grid = (triton.cdiv(self.n, self.config[0]),)

    def __call__(self, x):
        x = x.contiguous()
        y = torch.empty((*x.shape[:-1], self.n), dtype=torch.bfloat16, device=x.device)
        block_n, block_k, warps = self.config
        _int8_gemv[self.grid](
            self.q, self.scale, x, y, self.n, self.k, block_n, block_k, num_warps=warps,
        )
        return y


_INT8_TARGETS = {
    "linear_attn": ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"),
    "self_attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "mlp": ("gate_proj", "up_proj", "down_proj"),
}
_INT8_GROUPS = {
    "linear_attn": (("in", ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")),
                    ("out", ("out_proj",))),
    "self_attn": (("in", ("q_proj", "k_proj", "v_proj")), ("out", ("o_proj",))),
    "mlp": (("in", ("gate_proj", "up_proj")), ("out", ("down_proj",))),
}


class _Int8Backbone:
    """固定チェックポイントの対象線形重みを一度だけ INT8 にパックする。"""

    def __init__(self, backbone):
        self.restored = []  # (module, BF16 復元重み)
        self.layers = []
        for layer in backbone.layers:
            packed = {}
            for owner, names in _INT8_TARGETS.items():
                module = getattr(layer, owner, None)
                if module is None:
                    continue
                codes = {}
                for name in names:
                    linear = getattr(module, name)
                    if linear.bias is not None:
                        raise ValueError(f"Unexpected bias on {owner}.{name}")
                    w = linear.weight.detach().float()
                    amax = w.abs().amax(dim=1)
                    scale = amax / 127
                    scale = torch.where(amax > 0, scale, torch.ones_like(scale))
                    q = torch.round(w / scale[:, None]).clamp_(-127, 127).to(torch.int8)
                    restored = (q.float() * scale[:, None]).to(linear.weight.dtype)
                    codes[name] = (q, scale)
                    self.restored.append((linear, restored))
                    del w
                groups = {}
                for group, members in _INT8_GROUPS[owner]:
                    groups[group] = _Int8Matrix(
                        [codes[m][0] for m in members], [codes[m][1] for m in members]
                    )
                    groups[group + "_split"] = tuple(codes[m][0].shape[0] for m in members)
                packed[owner] = groups
            self.layers.append(packed)
        if len(self.layers) != 24:
            raise ValueError("Expected 24 Qwen3.5-0.8B decoder layers")

    def restore(self):
        """元の Parameter を書き換えずに、復元 BF16 重みへ一時的に差し替える。"""
        import contextlib

        @contextlib.contextmanager
        def swapped():
            saved = []
            try:
                for module, restored in self.restored:
                    saved.append((module, module._parameters["weight"]))
                    module._parameters["weight"] = restored
                yield
            finally:
                for module, original in saved:
                    module._parameters["weight"] = original

        return swapped()


def _int8_for(model):
    device = model.lm_head.weight.device
    packs = model.__dict__.setdefault("_qwen_int8_backbone", {})
    pack = packs.get(device)
    if pack is None:
        with torch.inference_mode():
            pack = _Int8Backbone(model.model)
        packs[device] = pack
    return pack


@triton.jit
def _dn_conv(x, state, weight, out, C: tl.constexpr, BLOCK: tl.constexpr):
    # conv 状態のシフトと depthwise conv＋SiLU（チャネルごとに1スレッドが所有）。
    ch = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = ch < C
    s1 = tl.load(state + ch * 4 + 1, mask=valid, other=0.0)
    s2 = tl.load(state + ch * 4 + 2, mask=valid, other=0.0)
    s3 = tl.load(state + ch * 4 + 3, mask=valid, other=0.0)
    xn = tl.load(x + ch, mask=valid, other=0.0)
    w0 = tl.load(weight + ch * 4, mask=valid, other=0.0).to(tl.float32)
    w1 = tl.load(weight + ch * 4 + 1, mask=valid, other=0.0).to(tl.float32)
    w2 = tl.load(weight + ch * 4 + 2, mask=valid, other=0.0).to(tl.float32)
    w3 = tl.load(weight + ch * 4 + 3, mask=valid, other=0.0).to(tl.float32)
    acc = w0 * s1.to(tl.float32)
    acc += w1 * s2.to(tl.float32)
    acc += w2 * s3.to(tl.float32)
    acc += w3 * xn.to(tl.float32)
    # conv の出力を BF16 に丸めてから SiLU を FP32 で求め、再び BF16 に丸める。
    acc = acc.to(tl.bfloat16).to(tl.float32)
    y = acc / (1.0 + tl.extra.cuda.libdevice.exp(-acc))
    # 同一チャネルの旧状態を読み終えてから書き戻す。
    tl.debug_barrier()
    tl.store(state + ch * 4, s1, mask=valid)
    tl.store(state + ch * 4 + 1, s2, mask=valid)
    tl.store(state + ch * 4 + 2, s3, mask=valid)
    tl.store(state + ch * 4 + 3, xn, mask=valid)
    tl.store(out + ch, y.to(tl.bfloat16), mask=valid)


@triton.jit
def _dn_l2norm(x):
    # HF l2norm を BF16 のまま計算した場合と同じ丸め境界（x*x、和、+eps、rsqrt、積）。
    sq = (x * x).to(tl.bfloat16).to(tl.float32)
    total = tl.sum(sq, axis=0).to(tl.bfloat16).to(tl.float32)
    total = (total + 1e-6).to(tl.bfloat16).to(tl.float32)
    inv = tl.extra.cuda.libdevice.rsqrt(total).to(tl.bfloat16).to(tl.float32)
    return (x * inv).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _dn_recurrent(qkv, b, a, dt_bias, decay, state, core, scale,
                  KD: tl.constexpr, VD: tl.constexpr, KEY_DIM: tl.constexpr,
                  GROUPS: tl.constexpr, BV: tl.constexpr):
    # value ヘッド h と value 次元タイルごとに、所有する再帰状態の列だけを更新する。
    h = tl.program_id(0)
    kh = h // GROUPS
    kk = tl.arange(0, KD)
    vv = tl.program_id(1) * BV + tl.arange(0, BV)
    q = _dn_l2norm(tl.load(qkv + kh * KD + kk).to(tl.float32)) * scale
    k = _dn_l2norm(tl.load(qkv + KEY_DIM + kh * KD + kk).to(tl.float32))
    v = tl.load(qkv + 2 * KEY_DIM + h * VD + vv).to(tl.float32)
    bb = tl.load(b + h).to(tl.float32)
    beta = (1.0 / (1.0 + tl.extra.cuda.libdevice.exp(-bb))).to(tl.bfloat16).to(tl.float32)
    # dt_bias は BF16 のまま保持し、種と同じく加算時に FP32 へ変換する。
    x = tl.load(a + h).to(tl.float32) + tl.load(dt_bias + h).to(tl.float32)
    softplus = tl.where(x > 20.0, x, tl.extra.cuda.libdevice.log1p(tl.extra.cuda.libdevice.exp(x)))
    g = tl.extra.cuda.libdevice.exp(tl.load(decay + h) * softplus)
    offsets = h * KD * VD + kk[:, None] * VD + vv[None, :]
    s = tl.load(state + offsets).to(tl.float32)
    s = s * g
    kv_mem = tl.sum(s * k[:, None], axis=0)
    delta = (v - kv_mem) * beta
    s = s + k[:, None] * delta[None, :]
    out = tl.sum(s * q[:, None], axis=0)
    tl.store(state + offsets, s.to(tl.bfloat16))
    tl.store(core + h * VD + vv, out.to(tl.bfloat16))


def _dn_fusable(mixer, hidden, conv_state, recurrent_state, pack):
    """種と同じ PyTorch フォールバック関数を使う CUDA BF16・batch 1・単一トークンの INT8 経路のみ。"""
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        torch_causal_conv1d_update, torch_recurrent_gated_delta_rule,
    )

    return (
        pack is not None and hidden.is_cuda and hidden.dtype == torch.bfloat16
        and hidden.shape[:2] == (1, 1)
        and mixer.causal_conv1d_update is torch_causal_conv1d_update
        and mixer.recurrent_gated_delta_rule is torch_recurrent_gated_delta_rule
        and mixer.activation in ("silu", "swish") and mixer.conv1d.bias is None
        and mixer.conv_kernel_size == 4 and mixer.head_k_dim == 128
        and mixer.head_v_dim % 16 == 0 and mixer.num_v_heads % mixer.num_k_heads == 0
        and conv_state.dtype == torch.bfloat16 and recurrent_state.dtype == torch.bfloat16
        and mixer.conv1d.weight.dtype == torch.bfloat16 and conv_state.is_contiguous()
        and recurrent_state.is_contiguous() and mixer.conv1d.weight.is_contiguous()
    )


class _StaticDecoder:
    """eager prefill の状態を固定バッファに移し、1トークンずつ再生する。"""

    def __init__(self, backbone, head, int8=None):
        from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

        self.backbone = backbone
        self.head = head
        self.int8 = int8
        self.device = head.weight.device
        self._apply_rope = apply_rotary_pos_emb
        self.pos_buf = torch.zeros(1, device=self.device, dtype=torch.long)
        self.arange_buf = torch.arange(_MAX_CONTEXT, device=self.device, dtype=torch.long)
        self.hidden_buf = torch.empty_like(head.hidden)
        self.cos, self.sin = backbone.rotary_emb(self.hidden_buf, self.arange_buf[None, :])
        self.history = None
        self.graph = None

        self.layer_states = []
        for layer in self.backbone.layers:
            if layer.layer_type == "linear_attention":
                mixer = layer.linear_attn
                # HF の LinearAttentionLayer は再帰状態も conv と同じ dtype で保持する。
                dtype = mixer.in_proj_qkv.weight.dtype
                conv = torch.zeros(
                    (1, mixer.conv_dim, mixer.conv_kernel_size), device=self.device, dtype=dtype
                )
                recurrent = torch.zeros(
                    (1, mixer.num_v_heads, mixer.head_k_dim, mixer.head_v_dim),
                    device=self.device,
                    dtype=dtype,
                )
                # 推論中は一定の減衰係数を先に求め、再生ごとの変換と指数計算を省く。
                decay = -mixer.A_log.float().exp()
                self.layer_states.append((conv, recurrent, decay))
            else:
                attn = layer.self_attn
                shape = (1, attn.config.num_key_value_heads, _MAX_CONTEXT, attn.head_dim)
                # MATH SDPA が使う FP32 に書き込み時点で変換し、全長の再変換を省く。
                keys = torch.zeros(shape, device=self.device, dtype=torch.float32)
                values = torch.zeros_like(keys)
                self.layer_states.append((keys, values))

    def stage_prefill(self, out, length):
        for layer, state, cache in zip(
            self.backbone.layers, self.layer_states, out.past_key_values.layers, strict=True
        ):
            if layer.layer_type == "linear_attention":
                conv, recurrent, _ = state
                conv.copy_(cache.conv_states)
                recurrent.copy_(cache.recurrent_states)
            else:
                keys, values = state
                keys[:, :, :length].copy_(cache.keys)
                values[:, :, :length].copy_(cache.values)
        self.pos_buf.fill_(length)
        _reset[(1,)](self.head.overflow, self.head.cursor)
        self.hidden_buf.copy_(out.last_hidden_state[:, -1, :])
        self.head.launch(self.hidden_buf, self.history)

    @staticmethod
    def _gated_delta(mixer, hidden, conv_state, recurrent_state, decay, pack=None):
        batch, seq_len, _ = hidden.shape
        if pack is None:
            mixed_qkv = mixer.in_proj_qkv(hidden).transpose(1, 2)
            z = mixer.in_proj_z(hidden).reshape(batch, seq_len, -1, mixer.head_v_dim)
            b = mixer.in_proj_b(hidden)
            a = mixer.in_proj_a(hidden)
        else:
            # 4つの入力投影を1回の融合 dequant＋GEMV で求め、出力を分割する。
            mixed_qkv, z, b, a = pack["in"](hidden).split(pack["in_split"], dim=-1)
            if _dn_fusable(mixer, hidden, conv_state, recurrent_state, pack):
                # conv＋SiLU と q/k 正規化・ゲート・再帰更新を2つの Triton カーネルで処理する。
                qkv = mixed_qkv.reshape(-1)
                conv_out = torch.empty_like(qkv)
                channels = qkv.numel()
                _dn_conv[(triton.cdiv(channels, 256),)](
                    qkv, conv_state, mixer.conv1d.weight, conv_out, channels, 256,
                    num_warps=2, enable_fp_fusion=False,
                )
                core = torch.empty(
                    (mixer.num_v_heads * mixer.head_v_dim,), device=hidden.device, dtype=hidden.dtype
                )
                block_v = 16
                _dn_recurrent[(mixer.num_v_heads, mixer.head_v_dim // block_v)](
                    conv_out, b, a, mixer.dt_bias, decay, recurrent_state, core,
                    1 / (mixer.head_k_dim ** 0.5), mixer.head_k_dim, mixer.head_v_dim,
                    mixer.key_dim, mixer.num_v_heads // mixer.num_k_heads, block_v,
                    num_warps=4, enable_fp_fusion=False,
                )
                core = mixer.norm(
                    core.reshape(-1, mixer.head_v_dim), z.reshape(-1, mixer.head_v_dim)
                )
                return pack["out"](core.reshape(batch, seq_len, -1))
            mixed_qkv = mixed_qkv.transpose(1, 2)
            z = z.reshape(batch, seq_len, -1, mixer.head_v_dim)

        # 本環境では両関数とも Transformers の PyTorch フォールバックを指す。
        mixed_qkv = mixer.causal_conv1d_update(
            mixed_qkv, conv_state, mixer.conv1d.weight.squeeze(1), mixer.conv1d.bias, mixer.activation
        ).transpose(1, 2)
        from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm, torch_recurrent_gated_delta_rule

        fused_qk = mixer.recurrent_gated_delta_rule is torch_recurrent_gated_delta_rule
        groups = mixer.num_v_heads // mixer.num_k_heads
        if fused_qk:
            # 同じ丸めを保ち、Q と K の正規化および複製をまとめる。
            query_key, value = mixed_qkv.split((2 * mixer.key_dim, mixer.value_dim), dim=-1)
            query_key = l2norm(query_key.reshape(batch, seq_len, 2, -1, mixer.head_k_dim))
            if groups > 1:
                query_key = query_key.repeat_interleave(groups, dim=3)
            query, key = query_key.unbind(dim=2)
        else:
            query, key, value = mixed_qkv.split((mixer.key_dim, mixer.key_dim, mixer.value_dim), dim=-1)
            query = query.reshape(batch, seq_len, -1, mixer.head_k_dim)
            key = key.reshape(batch, seq_len, -1, mixer.head_k_dim)
            if groups > 1:
                query = query.repeat_interleave(groups, dim=2)
                key = key.repeat_interleave(groups, dim=2)
        value = value.reshape(batch, seq_len, -1, mixer.head_v_dim)
        beta = b.sigmoid()
        g = decay * F.softplus(a.float() + mixer.dt_bias)

        core, updated = mixer.recurrent_gated_delta_rule(
            query, key, value, g=g, beta=beta, initial_state=recurrent_state,
            output_final_state=True, use_qk_l2norm_in_kernel=not fused_qk,
        )
        recurrent_state.copy_(updated)
        core = mixer.norm(core.reshape(-1, mixer.head_v_dim), z.reshape(-1, mixer.head_v_dim))
        if pack is not None:
            return pack["out"](core.reshape(batch, seq_len, -1))
        return mixer.out_proj(core.reshape(batch, seq_len, -1))

    def _attention(self, attn, hidden, keys, values, cos, sin, mask, pack=None):
        input_shape = hidden.shape[:-1]
        head_shape = (*input_shape, -1, attn.head_dim)
        if pack is None:
            projected_q = attn.q_proj(hidden)
            projected_k = attn.k_proj(hidden)
            projected_v = attn.v_proj(hidden)
        else:
            projected_q, projected_k, projected_v = pack["in"](hidden).split(pack["in_split"], dim=-1)
        query, gate = projected_q.view(*input_shape, -1, attn.head_dim * 2).chunk(2, dim=-1)
        gate = gate.reshape(*input_shape, -1)
        query = attn.q_norm(query.view(head_shape)).transpose(1, 2)
        key = attn.k_norm(projected_k.view(head_shape)).transpose(1, 2)
        value = projected_v.view(head_shape).transpose(1, 2)
        query, key = self._apply_rope(query, key, cos, sin)
        keys.index_copy_(2, self.pos_buf, key.float())
        values.index_copy_(2, self.pos_buf, value.float())

        # 同じ KV ヘッドを参照するクエリを束ね、位置マスクを共有する。
        query = query.reshape(1, keys.shape[1], attn.num_key_value_groups, attn.head_dim)
        output = F.scaled_dot_product_attention(
            query.float(), keys, values, attn_mask=mask,
            dropout_p=attn.attention_dropout if attn.training else 0.0,
            scale=attn.scaling,
        )
        output = output.to(hidden.dtype).reshape(*input_shape, -1).contiguous() * torch.sigmoid(gate)
        if pack is not None:
            return pack["out"](output)
        return attn.o_proj(output)

    def step(self):
        hidden = self.backbone.embed_tokens(self.head.token_input)
        cos = self.cos.index_select(1, self.pos_buf)
        sin = self.sin.index_select(1, self.pos_buf)
        # 未来位置を -inf にし、同じマスクを全注意層で共有する。
        mask = (self.arange_buf > self.pos_buf).view(1, 1, 1, _MAX_CONTEXT)
        mask = torch.zeros_like(mask, dtype=torch.float32).masked_fill_(mask, float("-inf"))
        layers = self.backbone.layers
        residual = hidden
        hidden = layers[0].input_layernorm(hidden)
        for index, (layer, state) in enumerate(zip(layers, self.layer_states)):
            packs = None if self.int8 is None else self.int8.layers[index]
            if layer.layer_type == "linear_attention":
                update = self._gated_delta(
                    layer.linear_attn, hidden, *state,
                    pack=None if packs is None else packs["linear_attn"],
                )
            else:
                update = self._attention(
                    layer.self_attn, hidden, *state, cos, sin, mask,
                    pack=None if packs is None else packs["self_attn"],
                )
            rounded = torch.empty_like(residual)
            post_norm = layer.post_attention_layernorm
            _add_rms_norm[(1,)](
                residual, update, post_norm.weight, rounded, hidden,
                _HIDDEN, post_norm.eps, enable_fp_fusion=False,
            )

            if packs is None:
                update = layer.mlp(hidden)
            else:
                mlp, pack = layer.mlp, packs["mlp"]
                gate, up = pack["in"](hidden).split(pack["in_split"], dim=-1)
                update = pack["out"](mlp.act_fn(gate) * up)
            next_index = index + 1
            if next_index < len(layers):
                norm = layers[next_index].input_layernorm
                normalized = hidden
            else:
                norm = self.backbone.norm
                normalized = self.hidden_buf
            _add_rms_norm[(1,)](
                rounded, update, norm.weight, residual, normalized,
                _HIDDEN, norm.eps, enable_fp_fusion=False,
            )

        self.head.launch(self.hidden_buf, self.history)
        self.pos_buf.add_(1)

    def ensure_capacity(self, steps):
        if self.graph is not None and steps <= self.history.numel():
            return

        self.graph = None
        self.history = self.head.output.new_empty((min(_MAX_CONTEXT, triton.next_power_of_2(steps)),))
        current = torch.cuda.current_stream(self.device)
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(current)
        with torch.cuda.stream(side), sdpa_kernel(SDPBackend.MATH):
            _reset[(1,)](self.head.overflow, self.head.cursor)
            self.head.output.zero_()
            # ウォームアップの位置を範囲内に保ち、後続の prefill で全状態を上書きする。
            for _ in range(3):
                self.pos_buf.zero_()
                self.step()
            self.pos_buf.zero_()
        current.wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with sdpa_kernel(SDPBackend.MATH), torch.cuda.graph(graph, stream=side):
            self.step()
        self.graph = graph


def _static_for(model, head, int8=None):
    stream = torch.cuda.current_stream(head.weight.device)
    key = (stream.device, stream.cuda_stream, "int8" if int8 is not None else "bf16")
    states = model.__dict__.setdefault("_qwen_backbone_static", {})
    state = states.get(key)
    if state is None or state.head is not head or state.int8 is not int8:
        state = _StaticDecoder(model.model, head, int8)
        states[key] = state
    return state


def _chunk_gated_delta_solve(query, key, value, g, beta, chunk_size=64, initial_state=None,
                             output_final_state=False, use_qk_l2norm_in_kernel=False, **kwargs):
    """HF の torch_chunk_gated_delta_rule と同じ計算で、チャンク内の行ループ（63 回）だけを
    FP32 のバッチ単位三角求解 (I - A)^-1 に置き換えたもの。"""
    from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm

    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]
    batch, heads, length, k_dim = key.shape
    v_dim = value.shape[-1]
    pad = (chunk_size - length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad))
    key = F.pad(key, (0, 0, 0, pad))
    value = F.pad(value, (0, 0, 0, pad))
    beta = F.pad(beta, (0, pad))
    g = F.pad(g, (0, pad))
    total = length + pad
    query = query * (1 / (query.shape[-1] ** 0.5))
    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
        for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), 0)
    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    eye = torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    attn = torch.linalg.solve_triangular(
        eye - attn, eye.expand_as(attn), upper=False, unitriangular=True
    )
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    state = (
        torch.zeros(batch, heads, k_dim, v_dim, dtype=value.dtype, device=value.device)
        if initial_state is None else initial_state.to(value)
    )
    out = torch.zeros_like(value)
    for i in range(0, total // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        inner = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
        v_new = v_i - k_cumdecay[:, :, i] @ state
        out[:, :, i] = (q_i * g[:, :, i, :, None].exp()) @ state + inner @ v_new
        state = (
            state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )
    if not output_final_state:
        state = None
    out = out.reshape(out.shape[0], out.shape[1], -1, out.shape[-1])[:, :, :length]
    return out.transpose(1, 2).contiguous().to(initial_dtype), state
def _prefill(backbone, input_ids):
    """空キャッシュからの因果 prefill（use_cache=True）。batch 1・パディングなしで HF の torch
    フォールバックを使っている場合だけ、呼び出し中に限り DeltaNet の chunk 関数を差し替える。"""
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule

    mixers = [layer.linear_attn for layer in backbone.layers
              if layer.layer_type == "linear_attention"]
    eligible = (
        input_ids.ndim == 2 and input_ids.shape[0] == 1 and input_ids.shape[1] > 0
        and input_ids.is_cuda
        and all(m.__dict__.get("chunk_gated_delta_rule") is torch_chunk_gated_delta_rule
                for m in mixers)
    )
    if not eligible:
        return backbone(input_ids=input_ids, past_key_values=None, use_cache=True)
    try:
        for m in mixers:
            m.chunk_gated_delta_rule = _chunk_gated_delta_solve
        return backbone(input_ids=input_ids, past_key_values=None, use_cache=True)
    finally:
        for m in mixers:
            m.chunk_gated_delta_rule = torch_chunk_gated_delta_rule
def _decode_static(state, input_ids, steps, eos_token_id, logits=None, weight=None):
    state.ensure_capacity(steps)
    if state.int8 is not None:
        out = _prefill(state.backbone, input_ids)
    else:
        out = state.backbone(input_ids=input_ids, past_key_values=None, use_cache=True)
    state.stage_prefill(out, input_ids.shape[1])
    del out
    replay = state.graph.replay
    head = state.head
    if logits is not None:
        # 各ステップの hidden から既存 BF16 LM head の全語彙 logits を求める。
        logits[:, 0, :] = F.linear(state.hidden_buf, weight).to(logits.dtype)
    overflow = None
    if eos_token_id is None:
        for step in range(1, steps):
            replay()
            if logits is not None:
                logits[:, step, :] = F.linear(state.hidden_buf, weight).to(logits.dtype)
        generated = steps
    else:
        generated = steps
        for step in range(1, steps + 1):
            if generated == steps and (head.output.item() == eos_token_id or step == steps):
                generated = step
                if logits is None or step == steps:
                    break
                # EOS 確定後の判定は確定時点の overflow だけで行う（両モード共通）。
                overflow = head.overflow.clone()
            if step == steps:
                break
            if generated < steps:
                # eager と同じく、確定後は EOS を次の入力にして logits だけを埋める。
                head.output.fill_(eos_token_id)
            replay()
            if logits is not None:
                logits[:, step, :] = F.linear(state.hidden_buf, weight).to(logits.dtype)

    if (head.overflow if overflow is None else overflow).item() > _CAP:
        return None

    # 返却結果を静的履歴から切り離し、EOS 以降も eager と同じ固定幅で返す。
    result = input_ids.new_empty((1, steps))
    result[0, :generated].copy_(state.history[:generated])
    if generated < steps:
        result[0, generated:].fill_(eos_token_id)
    return result


def _decode_greedy(model, input_ids, max_new_tokens, eos_token_id, return_logits, int8):
    batch = input_ids.shape[0]
    if max_new_tokens <= 0 or batch == 0:
        return _decode(model, None, input_ids, max_new_tokens, eos_token_id, return_logits)
    if input_ids.ndim == 2 and input_ids.shape[1] + max_new_tokens > _MAX_CONTEXT:
        return _decode(model, None, input_ids, max_new_tokens, eos_token_id, return_logits)
    with torch.cuda.device(model.lm_head.weight.device):
        head = _head_for(model.lm_head.weight)
        static = batch == 1 and input_ids.ndim == 2 and input_ids.shape[1] > 0
        if static and (not return_logits or int8 is not None):
            state = _static_for(model, head, int8)
            logits = None
            if return_logits:
                logits = torch.empty(
                    (1, max_new_tokens, model.config.vocab_size),
                    dtype=model.dtype, device=input_ids.device,
                )
            result = _decode_static(
                state, input_ids, max_new_tokens, eos_token_id, logits, model.lm_head.weight
            )
            if result is not None:
                return (result, logits) if return_logits else result
            return _decode(model, None, input_ids, max_new_tokens, eos_token_id, return_logits)
        record = batch == 1 and eos_token_id is None and not return_logits
        if record:
            _record_tokens(model.model, head, input_ids, max_new_tokens)
        else:
            head.overflow.zero_()
            result = _decode(model, head, input_ids, max_new_tokens, eos_token_id, return_logits)
        if int(head.overflow.item()) > _CAP:
            return _decode(model, None, input_ids, max_new_tokens, eos_token_id, return_logits)
        if record:
            # 呼び出し元が保持できるよう、再利用する履歴から独立したテンソルを返す。
            return head.history[:max_new_tokens].to(dtype=input_ids.dtype, copy=True)[None, :]
        return result


@torch.inference_mode()
def decode_greedy(model, input_ids, max_new_tokens, eos_token_id=None, return_logits=False):
    if not _int8_enabled():
        return _decode_greedy(model, input_ids, max_new_tokens, eos_token_id, return_logits, None)
    # INT8: 融合グラフ以外（prefill・eager フォールバック）は同じコードと scale から
    # 復元した BF16 重みで計算し、終了時に元の重みへ戻す。
    with torch.cuda.device(model.lm_head.weight.device):
        int8 = _int8_for(model)
    with int8.restore():
        return _decode_greedy(model, input_ids, max_new_tokens, eos_token_id, return_logits, int8)
# EVOLVE-BLOCK-END
