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
# 幅2検証の僅差ガードの閾値（Phase 6 校正で固定: field-notes 生成位置31の反転 margin
# 幅2=0.125・幅1=0.0 の大きい方 0.125 に、max(0.25×0.125, 当該4 logit の最大 BF16 ULP 0.125) を足した値）。
_GUARD_TAU = 0.25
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
# ---- 幅2検証用の2行 head（共有重みタイルで2行を screening し、和集合を1回 gather して採点する） ----
@triton.jit
def _prepare_hidden2(h, norm, HN_UP: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, 256) + row * 1024
    h0 = tl.load(h + cols).to(tl.float32)
    h1 = tl.load(h + cols + 256).to(tl.float32)
    h2 = tl.load(h + cols + 512).to(tl.float32)
    h3 = tl.load(h + cols + 768).to(tl.float32)
    squares = h0 * h0
    squares += h1 * h1
    squares += h2 * h2
    squares += h3 * h3
    tl.store(norm + row, tl.sqrt_rn(tl.sum(squares, axis=0)) * HN_UP)
@triton.jit
def _intervals2(q, scale, b, h, norm, upper, lower_max,
                V: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
                TK: tl.constexpr, MMA: tl.constexpr, TILES: tl.constexpr):
    # 重みタイルを1回だけ読み、行0・行1の区間上界を同時に求める。
    tile = tl.program_id(0)
    rows = tile * R + tl.arange(0, R)
    valid = rows < V
    cols = tl.arange(0, TK)
    if MMA:
        lanes = tl.arange(0, 16)
        acc = tl.zeros((R, 16), tl.float32)
        for block in range(K // TK):
            k = block * TK + cols
            weights = tl.load(
                q + rows[:, None] * K + k[None, :],
                mask=valid[:, None], other=0,
            ).to(tl.bfloat16)
            hidden0 = tl.load(h + k)
            hidden1 = tl.load(h + K + k)
            rhs = tl.where(
                lanes[None, :] == 0, hidden0[:, None],
                tl.where(lanes[None, :] == 1, hidden1[:, None], 0),
            ).to(tl.bfloat16)
            acc = tl.dot(weights, rhs, acc)
        dot0 = tl.sum(tl.where(lanes[None, :] == 0, acc, 0.0), axis=1)
        dot1 = tl.sum(tl.where(lanes[None, :] == 1, acc, 0.0), axis=1)
    else:
        acc0 = tl.zeros((R, TK), tl.float32)
        acc1 = tl.zeros((R, TK), tl.float32)
        for block in tl.static_range(K // TK):
            k = block * TK + cols
            weights = tl.load(
                q + rows[:, None] * K + k[None, :],
                mask=valid[:, None], other=0,
            ).to(tl.float32)
            acc0 += weights * tl.load(h + k).to(tl.float32)[None, :]
            acc1 += weights * tl.load(h + K + k).to(tl.float32)[None, :]
        dot0 = tl.sum(acc0, axis=1)
        dot1 = tl.sum(acc1, axis=1)
    s = tl.load(scale + rows, mask=valid, other=1.0)
    bound = tl.load(b + rows, mask=valid, other=0.0)
    c0 = dot0 * s
    r0 = bound * tl.load(norm) + 1e-5 * tl.abs(c0) + 1e-6
    tl.store(upper + rows, c0 + r0, mask=valid)
    tl.store(lower_max + tile, tl.max(tl.where(valid, c0 - r0, float("-inf")), axis=0))
    c1 = dot1 * s
    r1 = bound * tl.load(norm + 1) + 1e-5 * tl.abs(c1) + 1e-6
    tl.store(upper + V + rows, c1 + r1, mask=valid)
    tl.store(lower_max + TILES + tile, tl.max(tl.where(valid, c1 - r1, float("-inf")), axis=0))
@triton.jit
def _threshold2(lower_max, threshold, count, excluded, N: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    offsets = tl.arange(0, B)
    tau = tl.max(
        tl.load(lower_max + row * N + offsets, mask=offsets < N, other=float("-inf")), axis=0,
    )
    tl.store(threshold + row, tau - (tl.abs(tau) * 0.015625 + 1e-6))
    tl.store(count + row, 0)
    tl.store(excluded + row, float("-inf"))
@triton.jit
def _pack_survivors2(upper, threshold, indices, count, excluded,
                     V: tl.constexpr, CAP: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(1)
    rows = tl.program_id(0) * B + tl.arange(0, B)
    valid = rows < V
    u = tl.load(upper + row * V + rows, mask=valid, other=float("-inf"))
    keep = valid & (u >= tl.load(threshold + row))
    # 僅差ガード用: screening で除外した語彙のスコア上界の最大値を行ごとに集める。
    tl.atomic_max(excluded + row, tl.max(tl.where(valid & (u < tl.load(threshold + row)), u, float("-inf")), axis=0),
                  sem="relaxed")
    n = tl.sum(keep.to(tl.int32), axis=0)
    if n > 0:
        first = tl.atomic_add(count + row, n, sem="relaxed")
        pos = first + tl.cumsum(keep.to(tl.int32), axis=0) - 1
        tl.store(indices + row * CAP + pos, rows.to(tl.int64), mask=keep & (pos < CAP))
@triton.jit
def _gather2(weight, indices, count, gathered, K: tl.constexpr, CAP: tl.constexpr):
    # 行0の生存候補 [0, CAP) と行1の生存候補 [CAP, 2CAP) を1回の起動で集める。
    slot = tl.program_id(0)
    row = slot // CAP
    local = slot % CAP
    n = tl.load(count + row)
    source = tl.load(
        indices + row * CAP + tl.where(local < tl.minimum(n, CAP), local, 0),
        mask=n > 0, other=0,
    )
    cols = tl.arange(0, K)
    tl.store(gathered + slot * K + cols, tl.load(weight + source * K + cols))
@triton.jit
def _pick2(scores, indices, count, overflow, output, rows_out, history, cursor,
           excluded, margins, guard,
           V: tl.constexpr, CAP: tl.constexpr, HISTORY_CAP: tl.constexpr, TAU: tl.constexpr):
    # 行ごとに自分の候補集合だけで argmax（同点は最小 ID）、overflow は両行で累積、履歴は行0→行1。
    # 併せて僅差ガードの判定符号を guard へ書く（ホストは試行結果と同じ1回の読み出しで受け取る）:
    #   bit r: 行 r の候補内 top1-top2 の FP32 差 < TAU、bit 2+r: 除外語彙の上界で TAU 以上を保証できない、
    #   bit 4: 候補集合が空または上限超え。
    slots = tl.arange(0, CAP)
    step = tl.load(cursor)
    worst = tl.load(overflow)
    code = 0
    for r in tl.static_range(2):
        n = tl.load(count + r)
        valid = slots < n
        values = tl.load(
            scores + r * (2 * CAP) + r * CAP + slots, mask=valid, other=float("-inf"),
        ).to(tl.float32)
        rows = tl.load(indices + r * CAP + slots, mask=valid, other=V)
        best = tl.max(values, axis=0)
        winner = tl.min(tl.where(valid & (values == best), rows, V), axis=0)
        token = tl.where(winner < V, winner, 0)
        tl.store(rows_out + r, token)
        tl.store(history + step + r, token, mask=step + r < HISTORY_CAP)
        tl.store(output, token)
        worst = tl.maximum(worst, tl.where(n == 0, CAP + 1, n))
        # 第2位: 勝者以外の有効スロットの最大値（同点の別 ID はここに入り margin 0 になる）。
        second = tl.max(tl.where(valid & (rows != winner), values, float("-inf")), axis=0)
        margin = best - second
        tl.store(margins + r, margin)
        # 除外語彙の BF16 スコアは上界の BF16 丸め以下（半 ULP は |x|/256 以下）なので、余裕を持って |x|/128 を足す。
        bound = tl.load(excluded + r)
        bound = bound + tl.abs(bound) * 0.0078125
        code |= tl.where(margin < TAU, 1 << r, 0)
        code |= tl.where(best - bound < TAU, 4 << r, 0)
        code |= tl.where((n == 0) | (n > CAP), 16, 0)
    tl.store(cursor, step + 2)
    tl.store(overflow, worst)
    tl.store(guard, code.to(tl.int64))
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
    def alloc2(self):
        if getattr(self, "upper2", None) is not None:
            return
        device = self.weight.device
        def empty(shape, dtype=torch.float32):
            return torch.empty(shape, dtype=dtype, device=device)
        self.norm2 = empty((2,))
        self.upper2 = empty((2, _VOCAB))
        self.lower_max2 = empty((2, self.tiles))
        self.threshold2 = empty((2,))
        self.indices2 = empty((2 * _CAP,), torch.int64)
        self.count2 = empty((2,), torch.int32)
        self.gathered2 = empty((2 * _CAP, _HIDDEN), torch.bfloat16)
        self.scores2 = empty((2, 2 * _CAP), torch.bfloat16)
        # 僅差ガード: 行ごとの除外語彙の上界最大値と候補内 top1-top2 差（FP32）。
        self.excluded2 = empty((2,))
        self.margins2 = empty((2,))
    def launch2(self, h2, history, rows_out, guard_out):
        """h2 [2,1024] の2行を1回の screening・1回の gather・1回の BF16 行列積で採点する。"""
        _prepare_hidden2[(2,)](h2, self.norm2, 1 + 2 * _gamma(1026))
        _intervals2[(self.tiles,)](
            self.q, self.scale, self.b, h2, self.norm2, self.upper2, self.lower_max2,
            _VOCAB, _HIDDEN, self.rows, self.tile_k, self.mma, self.tiles, num_warps=4,
        )
        _threshold2[(2,)](
            self.lower_max2, self.threshold2, self.count2, self.excluded2, self.tiles,
            triton.next_power_of_2(self.tiles),
            num_warps=8, enable_fp_fusion=False,
        )
        _pack_survivors2[(triton.cdiv(_VOCAB, 1024), 2)](
            self.upper2, self.threshold2, self.indices2, self.count2, self.excluded2, _VOCAB, _CAP, 1024,
        )
        _gather2[(2 * _CAP,)](self.weight, self.indices2, self.count2, self.gathered2, _HIDDEN, _CAP)
        # 元の BF16 重み（gather した和集合）で両行を一度に採点する。
        torch.mm(h2, self.gathered2.t(), out=self.scores2)
        _pick2[(1,)](
            self.scores2, self.indices2, self.count2, self.overflow, self.output, rows_out,
            history, self.cursor, self.excluded2, self.margins2, guard_out,
            _VOCAB, _CAP, history.numel(), _GUARD_TAU,
        )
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


@triton.jit
def _add_rms_norm2(residual, update, weight, rounded, normalized,
                   WIDTH: tl.constexpr, EPS: tl.constexpr):
    # 幅2用: 1プログラム1行で、_add_rms_norm と同じ丸めと和の順を行ごとに適用する。
    cols = tl.arange(0, WIDTH)
    offs = tl.program_id(0) * WIDTH + cols
    summed = tl.load(residual + offs).to(tl.float32) + tl.load(update + offs).to(tl.float32)
    summed = summed.to(residual.dtype.element_ty)
    tl.store(rounded + offs, summed)
    x = summed.to(tl.float32)
    inv_rms = tl.rsqrt(_rms_mean(x) + EPS)
    scale = 1.0 + tl.load(weight + cols).to(tl.float32)
    tl.store(normalized + offs, (x * inv_rms * scale).to(normalized.dtype.element_ty))


class _StaticDecoder:
    """eager prefill の状態を固定バッファに移し、1トークンずつ再生する。"""

    def __init__(self, backbone, head):
        from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

        self.backbone = backbone
        self.head = head
        self.device = head.weight.device
        self._apply_rope = apply_rotary_pos_emb
        self.pos_buf = torch.zeros(1, device=self.device, dtype=torch.long)
        self.arange_buf = torch.arange(_MAX_CONTEXT, device=self.device, dtype=torch.long)
        self.hidden_buf = torch.empty_like(head.hidden)
        self.cos, self.sin = backbone.rotary_emb(self.hidden_buf, self.arange_buf[None, :])
        self.history = None
        self.graph = None
        self.graph_key = None
        # 幅2検証のグラフと退避領域は投機経路が初めて要求したときに確保する。
        self.graph2 = None
        self.graph2_key = None
        self.restore_graph = None
        self.input2 = None
        self.mtp_draft = None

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
    def _gated_delta_row(mixer, mixed_qkv, z, b, a, conv_state, recurrent_state, decay):
        """射影済みの1位置分（mixed_qkv [1,C,1]、z [1,1,H,Dv]、b/a [1,1,H]）の Gated DeltaNet。

        幅1と幅2の両方がこの関数を位置ごとに呼ぶ。conv_state と recurrent_state を書き戻し、
        出力正規化後の [1,1,H*Dv] を返す（out_proj は呼び出し側）。
        """
        batch, seq_len = z.shape[:2]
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
        return core.reshape(batch, seq_len, -1)

    @staticmethod
    def _gated_delta(mixer, hidden, conv_state, recurrent_state, decay):
        batch, seq_len, _ = hidden.shape
        mixed_qkv = mixer.in_proj_qkv(hidden).transpose(1, 2)
        z = mixer.in_proj_z(hidden).reshape(batch, seq_len, -1, mixer.head_v_dim)
        b = mixer.in_proj_b(hidden)
        a = mixer.in_proj_a(hidden)
        core = _StaticDecoder._gated_delta_row(mixer, mixed_qkv, z, b, a, conv_state, recurrent_state, decay)
        return mixer.out_proj(core)

    def _attention(self, attn, hidden, keys, values, cos, sin, mask, pos):
        input_shape = hidden.shape[:-1]
        head_shape = (*input_shape, -1, attn.head_dim)
        query, gate = attn.q_proj(hidden).view(*input_shape, -1, attn.head_dim * 2).chunk(2, dim=-1)
        gate = gate.reshape(*input_shape, -1)
        query = attn.q_norm(query.view(head_shape)).transpose(1, 2)
        key = attn.k_norm(attn.k_proj(hidden).view(head_shape)).transpose(1, 2)
        value = attn.v_proj(hidden).view(head_shape).transpose(1, 2)
        query, key = self._apply_rope(query, key, cos, sin)
        keys.index_copy_(2, pos, key.float())
        values.index_copy_(2, pos, value.float())

        # 同じ KV ヘッドを参照するクエリを束ね、位置マスクを共有する。
        query = query.reshape(1, keys.shape[1], attn.num_key_value_groups, attn.head_dim)
        output = F.scaled_dot_product_attention(
            query.float(), keys, values, attn_mask=mask,
            dropout_p=attn.attention_dropout if attn.training else 0.0,
            scale=attn.scaling,
        )
        output = output.to(hidden.dtype).reshape(*input_shape, -1).contiguous() * torch.sigmoid(gate)
        return attn.o_proj(output)

    def _prepare_row(self, token, pos):
        """1行分の埋め込み・RoPE・因果マスクを幅1と同じ [1,1] 形状で用意する。"""
        hidden = self.backbone.embed_tokens(token)
        cos = self.cos.index_select(1, pos)
        sin = self.sin.index_select(1, pos)
        # 未来位置を -inf にし、同じ行の全注意層で共有する。
        mask = (self.arange_buf > pos).view(1, 1, 1, _MAX_CONTEXT)
        mask = torch.zeros_like(mask, dtype=torch.float32).masked_fill_(mask, float("-inf"))
        return hidden, self.backbone.layers[0].input_layernorm(hidden), cos, sin, mask, pos

    def _layer_row(self, index, row, out):
        """1層・1行の処理。幅1 step と幅2試行の両方がこの関数だけを通る。"""
        residual, hidden, cos, sin, mask, pos = row
        layers = self.backbone.layers
        layer, state = layers[index], self.layer_states[index]
        if layer.layer_type == "linear_attention":
            update = self._gated_delta(layer.linear_attn, hidden, *state)
        else:
            update = self._attention(layer.self_attn, hidden, *state, cos, sin, mask, pos)
        rounded = torch.empty_like(residual)
        post_norm = layer.post_attention_layernorm
        _add_rms_norm[(1,)](
            residual, update, post_norm.weight, rounded, hidden,
            _HIDDEN, post_norm.eps, enable_fp_fusion=False,
        )

        update = layer.mlp(hidden)
        next_index = index + 1
        if next_index < len(layers):
            norm = layers[next_index].input_layernorm
            normalized = hidden
        else:
            norm = self.backbone.norm
            normalized = out
        _add_rms_norm[(1,)](
            rounded, update, norm.weight, residual, normalized,
            _HIDDEN, norm.eps, enable_fp_fusion=False,
        )

    def _forward_rows(self, rows):
        """rows = [(入力 [1,1], 絶対位置 [1], 最終 norm 出力 [1,1024]), ...] を1回のレイヤー走査で処理する。

        各層の中で行を入力順に1行ずつ処理する。行 i+1 は同じ層で行 i が書き戻した BF16 の
        conv/recurrent 状態と位置 L+i の KV を読み、それ以外の層の状態には触れない。
        """
        prepared = [self._prepare_row(token, pos) for token, pos, _ in rows]
        for index in range(len(self.backbone.layers)):
            for row, (_, _, out) in zip(prepared, rows, strict=True):
                self._layer_row(index, row, out)

    def step(self):
        self._forward_rows([(self.head.token_input, self.pos_buf, self.hidden_buf)])
        self.head.launch(self.hidden_buf, self.history)
        self.pos_buf.add_(1)

    # ---- 幅2検証（MTP 深さ1の [p, d]）: 2行を各層へまとめて渡す専用 forward ----

    def _alloc_width2(self):
        if self.input2 is not None:
            return
        like = self.head.output
        self.input2 = like.new_zeros((1, 2))
        # [p, d, 行0 argmax, 行1 argmax, 僅差ガード符号]。ホストは1サイクル1回だけこれを読む。
        self.trial_out = like.new_zeros((5,))
        self.offsets2 = torch.arange(2, device=self.device, dtype=torch.long)
        self.pos2 = torch.zeros(2, device=self.device, dtype=torch.long)
        # 最終 norm 後の2行。行0は hidden_row（ビュー）、行1は hidden_buf へ写す。
        self.hidden2 = torch.zeros((1, 2, _HIDDEN), device=self.device, dtype=self.hidden_buf.dtype)
        self.hidden_row = self.hidden2[:, 0]
        self.head.alloc2()
        # 固定側状態表の退避領域（固定アドレス、事前確保）。
        self.saved_layers = []
        for layer, state in zip(self.backbone.layers, self.layer_states, strict=True):
            if layer.layer_type == "linear_attention":
                self.saved_layers.append((torch.empty_like(state[0]), torch.empty_like(state[1])))
            else:
                self.saved_layers.append(None)
        self.saved_small = [
            (self.pos_buf, torch.empty_like(self.pos_buf)),
            (self.hidden_buf, torch.empty_like(self.hidden_buf)),
            (self.head.hidden, torch.empty_like(self.head.hidden)),
            (self.head.output, torch.empty_like(self.head.output)),
            (self.head.cursor, torch.empty_like(self.head.cursor)),
            (self.head.overflow, torch.empty_like(self.head.overflow)),
        ]

    def _save(self):
        # 6層の追記専用 KV と履歴の未確定末尾は値を退避せず、論理位置とカーソルだけを戻す。
        for state, saved in zip(self.layer_states, self.saved_layers, strict=True):
            if saved is not None:
                saved[0].copy_(state[0])
                saved[1].copy_(state[1])
        for live, saved in self.saved_small:
            saved.copy_(live)

    def restore(self):
        for state, saved in zip(self.layer_states, self.saved_layers, strict=True):
            if saved is not None:
                state[0].copy_(saved[0])
                state[1].copy_(saved[1])
        # head.output への copy_ で共有ビュー token_input も同じアドレスのまま戻る。
        for live, saved in self.saved_small:
            live.copy_(saved)

    @staticmethod
    def _gated_delta2(mixer, hidden, conv_state, recurrent_state, decay):
        """2行 [1,2,1024] の Gated DeltaNet。4つの入力射影と out_proj は2行で1回ずつ行い、
        conv と再帰は幅1と同じ _gated_delta_row を位置 L、続いて L+1 に呼んで順に書き戻す。"""
        batch, seq_len, _ = hidden.shape
        qkv = mixer.in_proj_qkv(hidden)
        z = mixer.in_proj_z(hidden).reshape(batch, seq_len, -1, mixer.head_v_dim)
        b = mixer.in_proj_b(hidden)
        a = mixer.in_proj_a(hidden)
        rows = [
            _StaticDecoder._gated_delta_row(
                mixer, qkv[:, i:i + 1].transpose(1, 2), z[:, i:i + 1], b[:, i:i + 1], a[:, i:i + 1],
                conv_state, recurrent_state, decay,
            )
            for i in range(seq_len)
        ]
        return mixer.out_proj(torch.cat(rows, dim=1))

    def _attention2(self, attn, hidden, keys, values, cos, sin, mask, pos):
        """2行の通常 attention。Q/K/V/O は2行で1回ずつ、KV は位置 L, L+1 の順に書き、行0は L+1 を見ない。"""
        rows = hidden.shape[1]
        head_shape = (1, rows, -1, attn.head_dim)
        query, gate = attn.q_proj(hidden).view(1, rows, -1, attn.head_dim * 2).chunk(2, dim=-1)
        gate = gate.reshape(1, rows, -1)
        query = attn.q_norm(query.view(head_shape)).transpose(1, 2)
        key = attn.k_norm(attn.k_proj(hidden).view(head_shape)).transpose(1, 2)
        value = attn.v_proj(hidden).view(head_shape).transpose(1, 2)
        query, key = self._apply_rope(query, key, cos, sin)
        keys.index_copy_(2, pos, key.float())
        values.index_copy_(2, pos, value.float())
        kv_heads, groups = keys.shape[1], attn.num_key_value_groups
        # [KV ヘッド, グループ, 行] の順に束ね、行ごとの因果マスク（行 r は位置 L+r まで）を共有する。
        query = query.reshape(1, kv_heads, groups * rows, attn.head_dim)
        output = F.scaled_dot_product_attention(
            query.float(), keys, values, attn_mask=mask,
            dropout_p=attn.attention_dropout if attn.training else 0.0,
            scale=attn.scaling,
        )
        output = output.view(1, kv_heads, groups, rows, attn.head_dim).permute(0, 3, 1, 2, 4)
        output = output.to(hidden.dtype).reshape(1, rows, -1) * torch.sigmoid(gate)
        return attn.o_proj(output)

    def _forward2(self):
        """input2 [p, d] を位置 pos2 = [L, L+1] で、2行まとめて全層へ通し hidden2 に最終 norm 後を書く。"""
        layers = self.backbone.layers
        residual = self.backbone.embed_tokens(self.input2)
        hidden = layers[0].input_layernorm(residual)
        cos = self.cos.index_select(1, self.pos2)
        sin = self.sin.index_select(1, self.pos2)
        groups = next(l.self_attn.num_key_value_groups for l in layers if l.layer_type != "linear_attention")
        future = self.arange_buf[None, :] > self.pos2[:, None]
        mask = torch.zeros_like(future, dtype=torch.float32).masked_fill_(future, float("-inf"))
        mask = mask.repeat(groups, 1).view(1, 1, groups * 2, _MAX_CONTEXT)
        rounded = torch.empty_like(residual)
        for index, layer in enumerate(layers):
            state = self.layer_states[index]
            if layer.layer_type == "linear_attention":
                update = self._gated_delta2(layer.linear_attn, hidden, *state)
            else:
                update = self._attention2(layer.self_attn, hidden, *state, cos, sin, mask, self.pos2)
            post_norm = layer.post_attention_layernorm
            _add_rms_norm2[(2,)](
                residual, update, post_norm.weight, rounded, hidden,
                _HIDDEN, post_norm.eps, enable_fp_fusion=False,
            )
            update = layer.mlp(hidden)
            if index + 1 < len(layers):
                norm, normalized = layers[index + 1].input_layernorm, hidden
            else:
                norm, normalized = self.backbone.norm, self.hidden2
            _add_rms_norm2[(2,)](
                rounded, update, norm.weight, residual, normalized,
                _HIDDEN, norm.eps, enable_fp_fusion=False,
            )

    def step2(self):
        """固定 [1,2] 入力 [p, d] を2行バッチで1回のレイヤー走査に通す幅2試行。

        行0は p を位置 L、行1は d を位置 L+1 で処理する。線形投影・FFN は2行の行列積を1回、
        Gated DeltaNet の conv/再帰は L → L+1 の順に BF16 で書き戻し、通常 attention は行ごとの
        位置・KV 書き込み順・因果マスクを保つ。head は2行を共有タイルで screening し、
        和集合を1回 gather して BF16 で一度に採点、行ごとの候補集合で argmax を取り history へ行0→行1で記録する。
        """
        self._save()
        self.input2[:, :1].copy_(self.head.token_input)
        self.trial_out[:2].copy_(self.input2[0])
        torch.add(self.pos_buf, self.offsets2, out=self.pos2)
        self._forward2()
        self.hidden_buf.copy_(self.hidden2[:, 1])
        self.head.launch2(self.hidden2.view(2, _HIDDEN), self.history, self.trial_out[2:4], self.trial_out[4:])
        self.pos_buf.add_(2)

    def width2_graph_valid(self):
        """幅2グラフが現在の history・ストリーム・幅1グラフに対してキャプチャ済みかの構造判定。

        2行行列積と幅1 GEMV のビット一致は前提にしない。全受理（行0 argmax == d）の判定は幅2試行
        自身の行0 argmax で行い、その終状態をそのままコミットする。不一致・EOS・例外では開始状態へ復元し、
        確定分を幅1グラフで再生する。実行時の条件（d が EOS でない、残枠と位置が範囲内）は呼び出し側が判定する。
        """
        return (
            self.graph2 is not None
            and self.graph2_key == (self.graph_key, self.history.data_ptr(), self.history.numel())
        )

    def ensure_capacity(self, steps, width2=False):
        if self.graph is None or steps > self.history.numel():
            self.graph = None
            self.graph2 = None
            self.restore_graph = None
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
            self.graph_key = (self.device, current.cuda_stream, id(graph))
        if width2 and not self.width2_graph_valid():
            # 幅2グラフと退避領域は試行の外で確保・キャプチャし、その後に prefill を stage する。
            self._alloc_width2()
            current = torch.cuda.current_stream(self.device)
            side = torch.cuda.Stream(device=self.device)
            side.wait_stream(current)
            with torch.cuda.stream(side), sdpa_kernel(SDPBackend.MATH):
                _reset[(1,)](self.head.overflow, self.head.cursor)
                self.head.output.zero_()
                self.input2.zero_()
                self.pos_buf.zero_()
                self.step2()
                self.restore()
                self.pos_buf.zero_()
            current.wait_stream(side)
            graph2 = torch.cuda.CUDAGraph()
            with sdpa_kernel(SDPBackend.MATH), torch.cuda.graph(graph2, stream=side):
                self.step2()
            restore_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(restore_graph, stream=side):
                self.restore()
            self.graph2, self.restore_graph = graph2, restore_graph
            self.graph2_key = (self.graph_key, self.history.data_ptr(), self.history.numel())


def _static_for(model, head):
    stream = torch.cuda.current_stream(head.weight.device)
    key = (stream.device, stream.cuda_stream)
    states = model.__dict__.setdefault("_qwen_backbone_static", {})
    state = states.get(key)
    if state is None or state.head is not head:
        state = _StaticDecoder(model.model, head)
        states[key] = state
    return state


def _decode_static(state, input_ids, steps, eos_token_id):
    state.ensure_capacity(steps)
    out = state.backbone(input_ids=input_ids, past_key_values=None, use_cache=True)
    state.stage_prefill(out, input_ids.shape[1])
    del out
    replay = state.graph.replay
    if eos_token_id is None:
        for _ in range(1, steps):
            replay()
        generated = steps
    else:
        for generated in range(1, steps + 1):
            if state.head.output.item() == eos_token_id or generated == steps:
                break
            replay()

    if state.head.overflow.item() > _CAP:
        return None

    # 返却結果を静的履歴から切り離し、EOS 以降も eager と同じ固定幅で返す。
    result = input_ids.new_empty((1, steps))
    result[0, :generated].copy_(state.history[:generated])
    if generated < steps:
        result[0, generated:].fill_(eos_token_id)
    return result


_MTP_KEYS = 15
# 直近の投機呼び出しと累計のカウンタ。投機経路が実際に動いたかを外から確認する。
_SPEC_LAST_STATS = {}
_SPEC_TOTALS = {}


def _mtp_for(model):
    """学習済み MTP（深さ1）をモデル単位で遅延ロードする。"""
    device = model.lm_head.weight.device
    loaded = model.__dict__.setdefault("_qwen_mtp", {})
    mtp = loaded.get(device)
    if mtp is not None:
        return mtp
    from copy import deepcopy
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from torch import nn
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5RMSNorm

    config = model.config
    if (
        getattr(config, "mtp_num_hidden_layers", None) != 1
        or getattr(config, "mtp_use_dedicated_embeddings", False)
        or model.lm_head.weight is not model.model.embed_tokens.weight
    ):
        raise ValueError("Unexpected checkpoint MTP configuration or weight tying.")
    try:
        snapshot = Path(snapshot_download(
            MODEL_ID, revision=MODEL_REVISION, local_files_only=True, token=False,
            allow_patterns=["model.safetensors*"],
        ))
    except Exception:
        snapshot = Path(snapshot_download(
            MODEL_ID, revision=MODEL_REVISION, token=False, allow_patterns=["model.safetensors*"],
        ))

    class _MTP(nn.Module):
        def __init__(self):
            super().__init__()
            cfg = deepcopy(config)
            cfg.layer_types = ["full_attention"]
            cfg._attn_implementation = "sdpa"
            width = cfg.hidden_size
            self.pre_fc_norm_embedding = Qwen3_5RMSNorm(width, cfg.rms_norm_eps)
            self.pre_fc_norm_hidden = Qwen3_5RMSNorm(width, cfg.rms_norm_eps)
            self.fc = nn.Linear(2 * width, width, bias=False)
            self.layers = nn.ModuleList([Qwen3_5DecoderLayer(cfg, 0)])
            self.norm = Qwen3_5RMSNorm(width, cfg.rms_norm_eps)

        def forward(self, backbone, hidden, tokens, positions, cache):
            old_length = cache.get_seq_length()
            if hidden.shape[:2] != tokens.shape or positions.shape != tokens.shape:
                raise ValueError("Each shifted token must have one source hidden and one position.")
            embedded = self.pre_fc_norm_embedding(backbone.embed_tokens(tokens))
            hidden = self.fc(torch.cat((embedded, self.pre_fc_norm_hidden(hidden)), dim=-1))
            rope = backbone.rotary_emb(hidden, positions)
            # MTP の KV 添字0は絶対位置1。履歴と追加分に因果マスクを掛ける。
            key_positions = torch.arange(1, old_length + tokens.shape[1] + 1, device=tokens.device)
            causal = key_positions.view(1, 1, 1, -1) <= positions[:, None, :, None]
            hidden = self.layers[0](
                hidden, position_embeddings=rope, attention_mask=causal, past_key_values=cache
            )
            if cache.get_seq_length() != old_length + tokens.shape[1]:
                raise RuntimeError("Unexpected MTP cache length after append.")
            return self.norm(hidden)

    module = _MTP().to(dtype=torch.bfloat16)
    index = json.loads((snapshot / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weights = {key: shard for key, shard in index["weight_map"].items() if key.startswith("mtp.")}
    expected = module.state_dict()
    if len(weights) != _MTP_KEYS or set(weights) != {"mtp." + name for name in expected}:
        raise ValueError("The indexed MTP tensors do not match the one-layer module.")
    tensors = {}
    for shard in sorted(set(weights.values())):
        with safe_open(str(snapshot / shard), framework="pt", device="cpu") as file:
            for key, filename in weights.items():
                if filename != shard:
                    continue
                name = key.removeprefix("mtp.")
                tensor = file.get_tensor(key)
                if tensor.shape != expected[name].shape or tensor.dtype != expected[name].dtype:
                    raise ValueError(f"Unexpected shape or dtype for {key}: {tensor.shape}, {tensor.dtype}")
                tensors[name] = tensor
    module.load_state_dict(tensors, strict=True)
    mtp = module.to(device).eval()
    loaded[device] = mtp
    return mtp


class _MtpDraft:
    """MTP 深さ1のドラフトを固定アドレスの KV と事前キャプチャした CUDA Graph で実行する。

    KV スロット j は絶対位置 j+1（shifted pair）。論理長 length はホスト側で持ち、各サイクルで
    base にステージする。追加分はスロット [length, length+n) にだけ書き、因果マスク
    （スロット j はクエリ位置 length+1+i 以下のみ可視）で論理長より後ろの古い末尾を隠す。
    保留ペア数 n=1, 2 のグラフを持ち、候補（全語彙 argmax）を state.input2 の第2列へ直接書く。
    """

    def __init__(self, state, mtp, weight):
        self.state, self.mtp, self.weight = state, mtp, weight
        attn = mtp.layers[0].self_attn
        device = state.device
        shape = (1, attn.config.num_key_value_heads, _MAX_CONTEXT, attn.head_dim)
        # FP32 で保持し、注意の行列積を FP32 のまま行う（prefill の BF16 KV は正確に変換される）。
        self.keys = torch.zeros(shape, device=device, dtype=torch.float32)
        self.values = torch.zeros_like(self.keys)
        self.hidden = torch.zeros((1, 2, _HIDDEN), device=device, dtype=weight.dtype)
        # [トークン0, トークン1, 論理長] を1回の H2D 転送でステージする（ピン留めの送り元を再利用する。
        # 各サイクルの判定読み出しで同期するため、次の書き込み時には前回の転送は完了している）。
        self.staged = torch.zeros(3, device=device, dtype=torch.long)
        self.staging = torch.zeros(3, dtype=torch.long, pin_memory=True)
        self.tokens = self.staged[:2].view(1, 2)
        self.base = self.staged[2:]
        self.offsets = torch.arange(2, device=device, dtype=torch.long)
        self.length = 0
        self.graphs = {}
        current = torch.cuda.current_stream(device)
        side = torch.cuda.Stream(device=device)
        side.wait_stream(current)
        saved_draft = state.input2[:, 1:].clone()
        with torch.cuda.stream(side):
            for n in (1, 2):
                for _ in range(2):
                    self.base.zero_()
                    self._forward(n)
        current.wait_stream(side)
        for n in (1, 2):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                self._forward(n)
            self.graphs[n] = graph
        state.input2[:, 1:].copy_(saved_draft)
        self.key = (id(mtp), id(state.input2), current.cuda_stream)

    def _forward(self, n):
        mtp, state = self.mtp, self.state
        backbone = state.backbone
        layer = mtp.layers[0]
        attn = layer.self_attn
        slots = self.base + self.offsets[:n]
        positions = slots + 1
        embedded = mtp.pre_fc_norm_embedding(backbone.embed_tokens(self.tokens[:, :n]))
        hidden = mtp.fc(torch.cat((embedded, mtp.pre_fc_norm_hidden(self.hidden[:, :n])), dim=-1))
        cos = state.cos.index_select(1, positions)
        sin = state.sin.index_select(1, positions)
        residual = hidden
        x = layer.input_layernorm(hidden)
        head_shape = (1, n, -1, attn.head_dim)
        query, gate = attn.q_proj(x).view(1, n, -1, attn.head_dim * 2).chunk(2, dim=-1)
        gate = gate.reshape(1, n, -1)
        query = attn.q_norm(query.view(head_shape)).transpose(1, 2)
        key = attn.k_norm(attn.k_proj(x).view(head_shape)).transpose(1, 2)
        value = attn.v_proj(x).view(head_shape).transpose(1, 2)
        query, key = state._apply_rope(query, key, cos, sin)
        # 追加分だけを固定 KV のスロット [length, length+n) に書く。
        self.keys.index_copy_(2, slots, key.float())
        self.values.index_copy_(2, slots, value.float())
        kv_heads, groups = self.keys.shape[1], attn.num_key_value_groups
        hidden_mask = (state.arange_buf[None, :] > slots[:, None]).repeat(groups, 1)
        query = query.reshape(1, kv_heads, groups * n, attn.head_dim).float()
        # 固定長 KV 全体に対する明示的な FP32 注意（論理長より後ろは -inf で隠す）。
        scores = torch.matmul(query, self.keys.transpose(-1, -2)) * attn.scaling
        scores.masked_fill_(hidden_mask.view(1, 1, groups * n, _MAX_CONTEXT), float("-inf"))
        output = torch.matmul(scores.softmax(dim=-1), self.values).to(hidden.dtype)
        output = output.view(1, kv_heads, groups, n, attn.head_dim).permute(0, 3, 1, 2, 4).reshape(1, n, -1)
        hidden = residual + attn.o_proj(output * torch.sigmoid(gate))
        hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        hidden = mtp.norm(hidden)
        # 共有埋め込み（LM head）で全語彙の argmax を取り、候補を固定入力の第2列へ直接書く。
        state.input2[:, 1:].copy_(F.linear(hidden[0, n - 1:], self.weight).argmax(dim=-1, keepdim=True))

    def reset(self, cache, length):
        """世代呼び出しの開始: eager MTP prefill の KV を固定バッファへ移し、論理長を初期化する。"""
        self.length = 0
        if cache is not None and length > 0:
            layer = cache.layers[0]
            self.keys[:, :, :length].copy_(layer.keys)
            self.values[:, :, :length].copy_(layer.values)
            self.length = length

    def draft(self, pairs):
        n = len(pairs)
        if n not in self.graphs or self.length + n > _MAX_CONTEXT:
            raise RuntimeError("Unsupported MTP pending pair count or context.")
        torch.cat([h for h, _ in pairs], dim=1, out=self.hidden[:, :n])
        for i, (_, token) in enumerate(pairs):
            self.staging[i] = token
        self.staging[2] = self.length
        self.staged.copy_(self.staging, non_blocking=True)
        self.graphs[n].replay()
        self.length += n


def _mtp_draft_for(state, mtp, weight):
    current = torch.cuda.current_stream(state.device)
    draft = state.mtp_draft
    if draft is None or draft.key != (id(mtp), id(state.input2), current.cuda_stream):
        draft = _MtpDraft(state, mtp, weight)
        state.mtp_draft = draft
    return draft


# 検証用の切り替え。通常経路では既定値のまま使う（計測スクリプトだけが変更する）。
#   audit: 照合モード。同一開始状態から幅2試行と幅1逐次を両方実行して行別 argmax と継続状態を検査し、
#          逐次側の結果を採用する。
#   inject_mismatch: 先頭から指定回数の「行0 argmax == d」の試行で、ホストが読む行0 argmax を別 ID に置き換える。
#   inject_failure_cycle: 指定サイクルの幅2試行直後に例外を送出する。
#   inject_overflow_cycle: 指定サイクルの試行後に overflow を上限超えにする。
#   profile: CUDA Event で draft / verify / rollback 区間を記録する。
_SPEC_OPTIONS = {
    "audit": False, "inject_mismatch": 0, "inject_failure_cycle": None,
    "inject_overflow_cycle": None, "profile": False,
}
_SPEC_PROFILE = []


def _audit_state(state, length):
    """照合用に固定側の状態（18層の conv/recurrent、6層の有効 KV、位置・hidden・pending・履歴）を複製する。"""
    tensors = []
    for layer, live in zip(state.backbone.layers, state.layer_states, strict=True):
        if layer.layer_type == "linear_attention":
            tensors += [live[0].clone(), live[1].clone()]
        else:
            tensors += [live[0][:, :, :length].clone(), live[1][:, :, :length].clone()]
    head = state.head
    cursor = int(head.cursor.item())
    tensors += [
        state.pos_buf.clone(), state.hidden_buf.clone(), head.hidden.clone(), head.output.clone(),
        head.token_input.clone(), head.cursor.clone(), head.overflow.clone(),
        state.history[:cursor].clone(),
    ]
    return tensors


def _same_state(left, right):
    return len(left) == len(right) and all(
        a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        for a, b in ((x.contiguous(), y.contiguous()) for x, y in zip(left, right))
    )


def _state_max_abs_diff(left, right):
    """照合用: 浮動小数の状態テンソル間の最大絶対差（幅2と幅1逐次の数値差の大きさを記録する）。"""
    worst = 0.0
    for a, b in zip(left, right):
        if a.is_floating_point() and a.shape == b.shape:
            worst = max(worst, float((a.float() - b.float()).abs().max().item()))
    return worst


def _decode_spec(model, mtp, head, input_ids, steps, eos_token_id, return_logits=False):
    """MTP 深さ1の投機デコード（固定側の幅2検証）。

    1サイクル: 保留ペア数（1 または 2）に対応する MTP ドラフトグラフが d を固定入力 [p, d] の2列目へ書き、
    2行バッチの幅2グラフを1回再生する。
    - 全受理（幅2試行の行0 argmax == d、d が EOS でない）: 試行の終状態（2行行列積で計算した状態）を
      そのままコミットし d と行1 argmax を出力する。幅1 GEMV とのビット一致は前提にしない。
    - 拒否: 開始状態へ復元し、p だけを既存幅1 graph で消費してその argmax を訂正トークンにする。
      逐次結果が試行と食い違い、しかも d と一致した場合は d も幅1 graph で再生する（逐次救済）。
    - 僅差ガード: 全受理になる試行でも、幅2 head が判定したどちらかの行の top1-top2 差（FP32）が
      _GUARD_TAU 未満（または除外語彙の上界で保証できない）なら、直接コミットせず拒否と同じ復元・幅1再生で確定する。
    訂正または追加トークンは次サイクルの pending になる。
    return_logits=True でもトークン選択と状態更新は同じで、確定トークンを予測したターゲットの
    最終 norm 後 hidden（prefill 最終位置、全受理の試行行0・行1、確定した幅1リプレイの各行）を
    生成順に呼び出し専用リストへ複製し、確定後に全語彙の lm_head で1行ずつ射影する。
    """
    from transformers import DynamicCache

    backbone = model.model
    weight = model.lm_head.weight
    device = input_ids.device
    length = input_ids.shape[1]
    options = _SPEC_OPTIONS
    stats = dict(
        calls=1, cycles=0, proposed=0, accepted=0, new_tokens=0,
        full_accepts=0, rejects=0, sequential_rechecks=0, argmax_mismatches=0,
        eos_restores=0, width1_replays_full_accept=0, width1_replays_reject=0,
        width1_replays_other=0, restores=0, fallbacks=0, overflow_fallbacks=0,
        audit_cycles=0, audit_row_mismatches=0, audit_state_mismatches=0, audit_restore_mismatches=0,
        width2_trials=0, guard_flags=0, guards=0, guard_bound_only=0, width1_replays_guard=0,
        guard_row0_changed=0, guard_row1_changed=0,
        fallback_errors=[], accepted_positions=[], audit_state_max_abs_diff=0.0,
    )
    profile = [] if options["profile"] else None

    state = _static_for(model, head)
    state.ensure_capacity(steps, width2=True)
    drafter = _mtp_draft_for(state, mtp, weight)
    out = backbone(input_ids=input_ids, past_key_values=None, use_cache=True)
    state.stage_prefill(out, length)
    hidden = out.last_hidden_state
    replay = state.graph.replay
    pending = int(state.head.output.item())
    outputs = [pending]
    done = eos_token_id is not None and pending == eos_token_id
    consumed = length
    # MTP KV は固定側と分離し、呼び出しごとに shifted pair を位置1から eager で prefill して、
    # その KV を MTP 専用の固定アドレスのバッファへ移す（論理長と有効範囲もここで初期化する）。
    mtp_cache = None
    if length > 1 and steps > 1 and not done:
        mtp_cache = DynamicCache()
        positions = torch.arange(1, length, device=device)[None, :]
        mtp(backbone, hidden[:, :-1], input_ids[:, 1:], positions, mtp_cache)
    drafter.reset(mtp_cache, length - 1 if mtp_cache is not None else 0)
    del mtp_cache
    # MTP へ未投入の確定ペア（ターゲットの最終 norm 後 hidden, 実際の入力トークン）。
    pairs = [(hidden[:, -1:].clone(), pending)]
    # return_logits 専用: outputs と同じ順序・同じ長さで、各確定トークンを予測した hidden の複製を保持する。
    # ID のみの経路では None のまま（追加の採取・射影・同期をしない）。
    rows = [pairs[0][0]] if return_logits else None
    del out, hidden
    speculate = True
    injected = 0

    def step(counter):
        # 固定側で pending を1トークン消費し、次の確定トークンと hidden を得る。
        nonlocal consumed, pending, done
        replay()
        stats[counter] += 1
        consumed += 1
        pending = int(state.head.output.item())
        outputs.append(pending)
        stats["new_tokens"] += 1
        if eos_token_id is not None and pending == eos_token_id:
            done = True
        # 次の graph 再生で上書きされる前に複製する（pairs と logits 採取で同じ複製を共有する）。
        h = state.hidden_buf.clone()[:, None]
        if rows is not None:
            rows.append(h)
        return h

    def event():
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    while not done and len(outputs) < steps:
        remaining = min(steps - len(outputs), _MAX_CONTEXT - (consumed + 1))
        if remaining <= 0:
            break
        if not speculate or remaining == 1:
            # 残枠1（またはフォールバック中）は幅1で p だけを検証・消費する。
            if speculate:
                stats["cycles"] += 1
            pairs = [(step("width1_replays_other"), pending)]
            continue
        p = pending
        if options["inject_overflow_cycle"] == stats["cycles"]:
            # 検証用: 確定済みの採点が screening の上限を超えた状況を作る。
            state.head.overflow.fill_(_CAP + 1)
        mtp_saved = drafter.length
        audit_before = _audit_state(state, consumed) if options["audit"] else None
        trial_started = False
        marks = [event()] if profile is not None else None
        try:
            if not state.width2_graph_valid():
                raise RuntimeError("Width-2 graph is not valid for the current history and stream.")
            if drafter.length + len(pairs) != consumed:
                raise RuntimeError("The target and shifted MTP histories are out of alignment.")
            # 入力・絶対位置・論理長をステージしてグラフを再生する。候補はデバイス上で
            # 固定入力の2列目へ直接書かれ、ホスト同期を挟まない。
            drafter.draft(pairs)
            if marks is not None:
                marks.append(event())
            trial_started = True
            state.graph2.replay()
            if marks is not None:
                marks.append(event())
            if options["inject_failure_cycle"] == stats["cycles"]:
                raise RuntimeError("injected failure")
            trial_p, d, a0, a1, guard = state.trial_out.tolist()
            if trial_p != p:
                raise RuntimeError("Width-2 trial read an unexpected pending token.")
        except Exception as exc:
            # 試行の途中状態を開始状態へ戻し、確定 prefix から非投機の幅1で続ける。
            torch.cuda.synchronize(device)
            if trial_started:
                state.restore_graph.replay()
                stats["restores"] += 1
            # MTP の論理長を戻す。書きかけの末尾は以後の因果マスクで不可視になり、次の追記で上書きされる。
            drafter.length = mtp_saved
            stats["fallbacks"] += 1
            stats["fallback_errors"].append(f"{type(exc).__name__}: {exc}")
            speculate = False
            continue
        stats["cycles"] += 1
        stats["proposed"] += 1
        stats["width2_trials"] += 1
        stats["guard_flags"] += int(guard != 0)
        if injected < options["inject_mismatch"] and a0 == d:
            # 検証用: 試行の行0 argmax が逐次と食い違った状況を作る。
            injected += 1
            a0 = (d + 1) % _VOCAB
        d_is_eos = eos_token_id is not None and d == eos_token_id
        committed = len(outputs)

        if options["audit"]:
            # 照合モード: 試行の行別 argmax と終状態を、同一開始状態からの幅1逐次と比較し、逐次側を採用する。
            stats["audit_cycles"] += 1
            trial_after = _audit_state(state, consumed + 2) + [state.hidden_row.clone()]
            state.restore_graph.replay()
            stats["restores"] += 1
            if not _same_state(audit_before, _audit_state(state, consumed)):
                stats["audit_restore_mismatches"] += 1
            if state.head.token_input.data_ptr() != state.head.output.data_ptr():
                stats["audit_restore_mismatches"] += 1
            h0 = step("width1_replays_other")
            t0 = pending
            stats["audit_row_mismatches"] += int(t0 != a0)
            if t0 != d:
                pairs = [(h0, t0)]
                continue
            stats["accepted"] += 1
            stats["accepted_positions"].append(committed)
            if done:
                pairs = [(h0, d)]
                break
            row0_hidden = h0[:, 0].clone()
            h1 = step("width1_replays_other")
            stats["audit_row_mismatches"] += int(pending != a1)
            sequential_after = _audit_state(state, consumed) + [row0_hidden]
            stats["audit_state_mismatches"] += int(not _same_state(trial_after, sequential_after))
            stats["audit_state_max_abs_diff"] = max(
                stats["audit_state_max_abs_diff"], _state_max_abs_diff(trial_after, sequential_after))
            pairs = [(h0, d), (h1, pending)]
            continue

        # 僅差ガード: 全受理になる試行でも、どちらかの行の margin が TAU 未満なら直接コミットせず破棄し、
        # 通常の拒否と同じ復元・幅1再生で逐次結果を確定する（ガードは通常拒否と別に数える）。
        guarded = a0 == d and not d_is_eos and guard != 0
        if a0 == d and not d_is_eos and not guarded:
            # 全受理: 幅2グラフが有効（width2_graph_valid）で行0 argmax == d なので、試行の終状態を直接コミットする。
            stats["accepted"] += 1
            stats["full_accepts"] += 1
            stats["accepted_positions"].append(committed)
            outputs += [d, a1]
            stats["new_tokens"] += 2
            consumed += 2
            pending = a1
            if eos_token_id is not None and a1 == eos_token_id:
                done = True
            pairs = [(state.hidden_row.clone()[:, None], d), (state.hidden_buf.clone()[:, None], a1)]
            if rows is not None:
                # d は試行の行0、a1 は行1 が予測した。幅2グラフの再生前に複製済み。
                rows += [pairs[0][0], pairs[1][0]]
            if marks is not None:
                profile.append(("full_accept", marks))
            continue

        # 拒否、または受理候補が EOS: 開始状態へ戻し、p だけを既存幅1 graph で消費する。
        # 試行で EOS 後の行を実行していても、その状態は復元で捨てる。
        if marks is not None:
            # ホストの判定待ち（同期）の後、復元の直前に境界を置く。
            marks.append(event())
        state.restore_graph.replay()
        stats["restores"] += 1
        rejected = a0 != d
        if guarded:
            stats["guards"] += 1
            stats["guard_bound_only"] += int((guard & 3) == 0)
            counter = "width1_replays_guard"
        else:
            counter = "width1_replays_reject" if rejected else "width1_replays_other"
            stats["rejects" if rejected else "eos_restores"] += 1
        h0 = step(counter)
        t0 = pending
        if t0 != a0:
            stats["guard_row0_changed" if guarded else "argmax_mismatches"] += 1
        if t0 != d:
            pairs = [(h0, t0)]
        else:
            # 逐次の判定を優先する。d が受理されたので、EOS でなければ d も幅1 graph で再生する
            # （サイクル開始時に残枠2以上を確認済み）。
            stats["accepted"] += 1
            stats["accepted_positions"].append(committed)
            pairs = [(h0, d)]
            if not done:
                if not guarded:
                    stats["sequential_rechecks"] += 1
                h1 = step("width1_replays_guard" if guarded else "width1_replays_other")
                stats["guard_row1_changed"] += int(guarded and pending != a1)
                pairs.append((h1, pending))
        if marks is not None:
            marks.append(event())
            profile.append(("guard_redo" if guarded else "restore", marks))

    if profile is not None:
        torch.cuda.synchronize(device)
        for kind, marks in profile:
            # [draft, verify] または [draft, verify, 判定待ち, rollback / guard-redo]（ミリ秒）。
            times = [a.elapsed_time(b) for a, b in zip(marks, marks[1:])]
            _SPEC_PROFILE.append((kind, times))
    _SPEC_LAST_STATS.clear()
    _SPEC_LAST_STATS.update(stats)
    for key, value in stats.items():
        if isinstance(value, int):
            _SPEC_TOTALS[key] = _SPEC_TOTALS.get(key, 0) + value
    if state.head.overflow.item() > _CAP:
        # 非投機経路と同じく、screening の overflow 時は全語彙の eager 経路へ戻す。
        _SPEC_LAST_STATS["overflow_fallbacks"] = 1
        return None
    generated = len(outputs)
    # 確定履歴と停止状態はここで公開する。
    if int(state.head.cursor.item()) != generated or outputs != state.history[:generated].tolist():
        raise RuntimeError("Committed tokens differ from the fixed-side history.")
    result = input_ids.new_empty((1, steps))
    result[0, :generated].copy_(state.history[:generated])
    if generated < steps:
        # EOS 以降は既存 API と同じく EOS で埋める。
        result[0, generated:].fill_(eos_token_id)
    if rows is None:
        return result
    if len(rows) != generated:
        raise RuntimeError("Collected hidden rows do not match the committed tokens.")
    logits = torch.empty((1, steps, model.config.vocab_size), dtype=model.dtype, device=device)
    for index, row in enumerate(rows):
        # 既存 eager 経路と同じ [1,1024] × 全語彙重みの射影。logits から ID は選び直さない。
        logits[:, index, :] = F.linear(row[:, 0], weight).to(model.dtype)
    if generated < steps:
        # EOS 埋めの位置に対応する予測行はない。
        logits[:, generated:, :].zero_()
    return result, logits


def _spec_enabled(model, input_ids):
    return (
        os.environ.get("QWEN_SPEC_ENABLE", "0") == "1"
        and input_ids.ndim == 2
        and input_ids.shape[0] == 1
        and input_ids.shape[1] > 0
        and input_ids.is_cuda
        and model.lm_head.weight.is_cuda
        and model.lm_head.weight.dtype == torch.bfloat16
    )


@torch.inference_mode()
def decode_greedy(model, input_ids, max_new_tokens, eos_token_id=None, return_logits=False):
    batch = input_ids.shape[0]
    if max_new_tokens <= 0 or batch == 0:
        return _decode(model, None, input_ids, max_new_tokens, eos_token_id, return_logits)
    if input_ids.ndim == 2 and input_ids.shape[1] + max_new_tokens > _MAX_CONTEXT:
        return _decode(model, None, input_ids, max_new_tokens, eos_token_id, return_logits)
    if _spec_enabled(model, input_ids):
        with torch.cuda.device(model.lm_head.weight.device):
            head = _head_for(model.lm_head.weight)
            # 両モードで同じ投機経路を使い、return_logits のときだけ確定行の logits を併せて返す。
            result = _decode_spec(
                model, _mtp_for(model), head, input_ids, max_new_tokens, eos_token_id, return_logits
            )
            if result is not None:
                return result
            return _decode(model, None, input_ids, max_new_tokens, eos_token_id, return_logits)
    with torch.cuda.device(model.lm_head.weight.device):
        head = _head_for(model.lm_head.weight)
        if batch == 1 and input_ids.ndim == 2 and input_ids.shape[1] > 0 and not return_logits:
            state = _static_for(model, head)
            result = _decode_static(state, input_ids, max_new_tokens, eos_token_id)
            if result is not None:
                return result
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
# EVOLVE-BLOCK-END
