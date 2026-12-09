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
_VOCAB = 248320
_HIDDEN = 1024
_CAP = 64
_U32 = 2.0 ** -24
_HEADS = {}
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
@torch.inference_mode()
def decode_greedy(model, input_ids, max_new_tokens, eos_token_id=None, return_logits=False):
    batch = input_ids.shape[0]
    if max_new_tokens <= 0 or batch == 0:
        return _decode(model, None, input_ids, max_new_tokens, eos_token_id, return_logits)
    with torch.cuda.device(model.lm_head.weight.device):
        head = _head_for(model.lm_head.weight)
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
