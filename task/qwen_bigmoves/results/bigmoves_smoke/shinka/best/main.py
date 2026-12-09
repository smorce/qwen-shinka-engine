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
_U32 = 2.0 ** -24
_CAP = 64
_BLOCK_N1 = 32
_BLOCK_K1 = 128
_BLOCK_N2 = 2048
_HEAD_CACHE = {}
def _gamma(n):
    """FP32 の n 項内積に対する Higham の誤差係数。"""
    return n * _U32 / (1 - n * _U32)
def _artifacts_dir():
    env = os.environ.get("LM_HEAD_ARTIFACTS_DIR")
    if env:
        return Path(env).resolve()
    return Path(sys.prefix).resolve().parent / "artifacts" / "lm_head_basis" / MODEL_REVISION
def _round_up_f32(x64):
    x32 = x64.float()
    return torch.where(
        x32.double() < x64, torch.nextafter(x32, torch.full_like(x32, float("inf"))), x32
    )
@triton.jit
def _coarse_kernel(
    q_ptr, scale_ptr, b_ptr, h_ptr, U_ptr, bmax_ptr, cnt_ptr, V, hn_up,
    K: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < V
    acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    hsq = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for k0 in tl.static_range(0, K, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        hv = tl.load(h_ptr + cols).to(tl.float32)
        q = tl.load(
            q_ptr + rows[:, None].to(tl.int64) * K + cols[None, :],
            mask=rmask[:, None], other=0,
        )
        acc += q.to(tl.float32) * hv[None, :]
        hsq += hv * hv
    c = tl.sum(acc, axis=1) * tl.load(scale_ptr + rows, mask=rmask, other=1.0)
    hn = tl.sqrt_rn(tl.sum(hsq, axis=0)) * hn_up
    # 量子化誤差、FP32 内積誤差、上界自体の計算余白を加える。
    slack = tl.load(b_ptr + rows, mask=rmask, other=0.0) * hn + 1e-5 * tl.abs(c) + 1e-6
    tl.store(U_ptr + rows, c + slack, mask=rmask)
    tl.store(bmax_ptr + pid, tl.max(tl.where(rmask, c - slack, float("-inf")), axis=0))
    if pid == 0:
        tl.store(cnt_ptr, 0)
@triton.jit
def _compact_kernel(
    U_ptr, bmax_ptr, nblk, idx_ptr, cnt_ptr, V,
    CAP: tl.constexpr, NB: tl.constexpr, BLOCK: tl.constexpr,
):
    offs = tl.arange(0, NB)
    tau = tl.max(tl.load(bmax_ptr + offs, mask=offs < nblk, other=float("-inf")), axis=0)
    thr = tau - (tl.abs(tau) * 0.015625 + 1e-6)
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    u = tl.load(U_ptr + rows, mask=rows < V, other=float("-inf"))
    keep = (rows < V) & (u >= thr)
    flags = keep.to(tl.int32)
    count = tl.sum(flags, axis=0)
    if count > 0:
        # 上限超過時も全候補数を記録し、再実行の判定に使う。
        base = tl.atomic_add(cnt_ptr, count, sem="relaxed")
        slots = base + tl.cumsum(flags, axis=0) - 1
        tl.store(idx_ptr + slots, rows.to(tl.int64), mask=keep & (slots < CAP))
@triton.jit
def _gather_kernel(w_ptr, idx_ptr, cnt_ptr, wg_ptr, gidx_ptr, K: tl.constexpr, CAP: tl.constexpr):
    i = tl.program_id(0)
    n = tl.load(cnt_ptr)
    j = tl.where(i < tl.minimum(n, CAP), i, 0)
    row = tl.load(idx_ptr + j)
    cols = tl.arange(0, K)
    tl.store(wg_ptr + i * K + cols, tl.load(w_ptr + row * K + cols))
    tl.store(gidx_ptr + i, row)
@triton.jit
def _select_kernel(
    o_ptr, gidx_ptr, id_ptr, cnt_ptr, maxcnt_ptr, V,
    CAP: tl.constexpr, TRACK_OVERFLOW: tl.constexpr,
):
    offs = tl.arange(0, CAP)
    o = tl.load(o_ptr + offs).to(tl.float32)
    gid = tl.load(gidx_ptr + offs)
    # 同じ BF16 スコアなら語彙 ID が最小の候補を選ぶ。
    m = tl.max(o, axis=0)
    tl.store(id_ptr, tl.min(tl.where(o == m, gid, V), axis=0))
    if TRACK_OVERFLOW:
        tl.store(maxcnt_ptr, tl.maximum(tl.load(maxcnt_ptr), tl.load(cnt_ptr)))
class _LtGemv:
    """全幅の参照 F.linear が選ぶ cuBLASLt アルゴリズムで候補行を採点する。"""
    def __init__(self, weight):
        import nvidia.cublas
        ct = ctypes
        self.lt = lt = ct.CDLL(str(Path(nvidia.cublas.__path__[0]) / "lib" / "libcublasLt.so.11"))
        class Algo(ct.Structure):
            _fields_ = [("data", ct.c_uint64 * 8)]
        class Heur(ct.Structure):
            _fields_ = [
                ("algo", Algo), ("ws", ct.c_size_t), ("state", ct.c_int),
                ("waves", ct.c_float), ("res", ct.c_int * 4),
            ]
        def ok(status, what):
            if status != 0:
                raise RuntimeError(f"cublasLt {what} failed: status {status}")
        self.ok = ok
        self.handle = ct.c_void_p()
        ok(lt.cublasLtCreate(ct.byref(self.handle)), "create")
        self.desc = ct.c_void_p()
        ok(lt.cublasLtMatmulDescCreate(ct.byref(self.desc), 68, 0), "desc")
        opT, opN = ct.c_int32(1), ct.c_int32(0)
        ok(lt.cublasLtMatmulDescSetAttribute(self.desc, 3, ct.byref(opT), 4), "transa")
        ok(lt.cublasLtMatmulDescSetAttribute(self.desc, 4, ct.byref(opN), 4), "transb")
        def layout(rows, cols, ld):
            lay = ct.c_void_p()
            ok(lt.cublasLtMatrixLayoutCreate(
                ct.byref(lay), 14, ct.c_uint64(rows), ct.c_uint64(cols), ct.c_int64(ld)
            ), "layout")
            return lay
        self.Bl = layout(_HIDDEN, 1, _HIDDEN)
        Af, Cf = layout(_HIDDEN, _VOCAB, _HIDDEN), layout(_VOCAB, 1, _VOCAB)
        self.A, self.C = layout(_HIDDEN, _CAP, _HIDDEN), layout(_CAP, 1, _CAP)
        # ワークスペースとアラインメントを参照の条件に合わせる。
        pref = ct.c_void_p()
        ok(lt.cublasLtMatmulPreferenceCreate(ct.byref(pref)), "pref")
        ws = ct.c_uint64(8519680)
        ok(lt.cublasLtMatmulPreferenceSetAttribute(pref, 1, ct.byref(ws), 8), "pref ws")
        for attr in (5, 6, 7, 8):
            al = ct.c_uint32(16)
            ok(lt.cublasLtMatmulPreferenceSetAttribute(pref, attr, ct.byref(al), 4), "pref align")
        heur, nret = Heur(), ct.c_int()
        ok(lt.cublasLtMatmulAlgoGetHeuristic(
            self.handle, self.desc, Af, self.Bl, Cf, Cf, pref, 1,
            ct.byref(heur), ct.byref(nret),
        ), "heuristic")
        assert nret.value == 1 and heur.state == 0 and heur.ws == 0, (nret.value, heur.state, heur.ws)
        self.algo = heur.algo
        chk = Heur()
        ok(lt.cublasLtMatmulAlgoCheck(
            self.handle, self.desc, self.A, self.Bl, self.C, self.C,
            ct.byref(self.algo), ct.byref(chk),
        ), "algo check")
        assert chk.ws == 0
        self.alpha, self.beta = ct.c_float(1.0), ct.c_float(0.0)
        g = torch.Generator(device=weight.device).manual_seed(0)
        h = (torch.randn(1, _HIDDEN, device=weight.device, generator=g) * 4).bfloat16()
        out = torch.empty(_VOCAB, dtype=torch.bfloat16, device=weight.device)
        self._run(weight, h, out, Af, Cf)
        if not torch.equal(out.view(torch.int16), F.linear(h, weight)[0].view(torch.int16)):
            raise RuntimeError("cublasLt output differs from reference F.linear")
    def _run(self, Wm, h, out, A, C):
        ct = ctypes
        self.ok(self.lt.cublasLtMatmul(
            self.handle, self.desc, ct.byref(self.alpha), ct.c_void_p(Wm.data_ptr()), A,
            ct.c_void_p(h.data_ptr()), self.Bl, ct.byref(self.beta), ct.c_void_p(out.data_ptr()), C,
            ct.c_void_p(out.data_ptr()), C, ct.byref(self.algo), None, ct.c_size_t(0),
            ct.c_void_p(torch.cuda.current_stream().cuda_stream),
        ), "matmul")
    def __call__(self, Wg, h, out):
        self._run(Wg, h, out, self.A, self.C)
class _Fast:
    """アラインメントが一致する場合はコンパイル済みカーネルを直接起動する。"""
    def __init__(self, fn, grid, num_warps, **constexprs):
        self.fn = fn
        self.grid = grid
        self.num_warps = num_warps
        self.constexprs = constexprs
        self.constexpr_values = tuple(constexprs.values())
        self.k = None
    def __call__(self, *args):
        aligned = all(a.data_ptr() % 16 == 0 for a in args if isinstance(a, torch.Tensor))
        if self.k is None or not aligned:
            k = self.fn[self.grid](*args, **self.constexprs, num_warps=self.num_warps)
            if aligned:
                self.k = k
            return
        k = self.k
        k.run(
            self.grid[0], 1, 1, torch.cuda.current_stream().cuda_stream,
            k.function, k.packed_metadata, None, None, None, *args, *self.constexpr_values,
        )
def _get_head(weight):
    art = _artifacts_dir()
    key = (str(art), weight.device, weight.data_ptr())
    d = _HEAD_CACHE.get(key)
    if d is not None:
        return d
    assert weight.dtype == torch.bfloat16 and weight.shape == (_VOCAB, _HIDDEN), (weight.dtype, weight.shape)
    assert not torch.backends.cuda.matmul.allow_tf32, "The error bound requires TF32 to be disabled"
    manifest = art / "manifest.json"
    if manifest.exists():
        rev = json.loads(manifest.read_text(encoding="utf-8")).get("model_revision")
        if rev != MODEL_REVISION:
            raise ValueError(f"LM head artifacts revision {rev} != {MODEL_REVISION}")
    dev = weight.device
    q8 = torch.empty(weight.shape, dtype=torch.int8, device=dev)
    scale = torch.empty(_VOCAB, dtype=torch.float32, device=dev)
    bcoef = torch.empty(_VOCAB, dtype=torch.float32, device=dev)
    g = _gamma(1025)
    for s in range(0, _VOCAB, 16384):
        w = weight[s:s + 16384].double()
        sc = (w.abs().amax(1) / 127).float()
        sc = torch.where(sc > 0, sc, torch.ones_like(sc))
        q = (w / sc.double()[:, None]).round().clamp(-127, 127)
        wt = q * sc.double()[:, None]
        b = ((w - wt).norm(dim=1) * (1 + 1e-12) + g * (wt.norm(dim=1) + w.norm(dim=1)) * (1 + 1e-12)) * (1 + 1e-4)
        q8[s:s + 16384] = q.to(torch.int8)
        scale[s:s + 16384] = sc
        bcoef[s:s + 16384] = _round_up_f32(b)
    nblk = triton.cdiv(_VOCAB, _BLOCK_N1)
    d = {
        "q8": q8,
        "scale": scale,
        "b": bcoef,
        "nblk": nblk,
        "hn_up": 1 + 2 * _gamma(1026),
        "U": torch.empty(_VOCAB, dtype=torch.float32, device=dev),
        "bmax": torch.empty(nblk, dtype=torch.float32, device=dev),
        "idx": torch.empty(_CAP, dtype=torch.int64, device=dev),
        "cnt": torch.zeros(1, dtype=torch.int32, device=dev),
        "maxcnt": torch.zeros(1, dtype=torch.int32, device=dev),
        "Wg": torch.empty(_CAP, _HIDDEN, dtype=torch.bfloat16, device=dev),
        "gidx": torch.empty(_CAP, dtype=torch.int64, device=dev),
        "o": torch.empty(_CAP, dtype=torch.bfloat16, device=dev),
        "lt": _LtGemv(weight),
        "coarse": _Fast(_coarse_kernel, (nblk,), 4, K=_HIDDEN, BLOCK_N=_BLOCK_N1, BLOCK_K=_BLOCK_K1),
        "compact": _Fast(
            _compact_kernel, (triton.cdiv(_VOCAB, _BLOCK_N2),), 8,
            CAP=_CAP, NB=triton.next_power_of_2(nblk), BLOCK=_BLOCK_N2,
        ),
        "gather": _Fast(_gather_kernel, (_CAP,), 4, K=_HIDDEN, CAP=_CAP),
        "select": _Fast(_select_kernel, (1,), 4, CAP=_CAP, TRACK_OVERFLOW=True),
        "select_sync": _Fast(_select_kernel, (1,), 4, CAP=_CAP, TRACK_OVERFLOW=False),
    }
    _HEAD_CACHE[key] = d
    return d
def _screen_argmax(d, weight, h, sync):
    ids = torch.empty(h.shape[0], dtype=torch.int64, device=h.device)
    select = d["select_sync"] if sync else d["select"]
    cnt = d["cnt"]
    for b in range(h.shape[0]):
        row = h[b].contiguous()
        d["coarse"](
            d["q8"], d["scale"], d["b"], row, d["U"], d["bmax"], cnt, _VOCAB, d["hn_up"],
        )
        d["compact"](d["U"], d["bmax"], d["nblk"], d["idx"], cnt, _VOCAB)
        if sync and int(cnt.item()) > _CAP:
            ids[b] = F.linear(row[None], weight)[0].argmax()
            continue
        d["gather"](weight, d["idx"], cnt, d["Wg"], d["gidx"])
        d["lt"](d["Wg"], row, d["o"])
        select(d["o"], d["gidx"], ids[b:], cnt, d["maxcnt"], _VOCAB)
    return ids
def _screen_graph(d, weight, h):
    """単一系列の LM ヘッドを静的バッファで再生する。"""
    g = d.get("graph")
    if g is None:
        d["h_static"] = torch.empty(1, _HIDDEN, dtype=torch.bfloat16, device=h.device)
        d["h_static"].copy_(h)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                _screen_argmax(d, weight, d["h_static"], False)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            d["ids_static"] = _screen_argmax(d, weight, d["h_static"], False)
        d["graph"] = g
    d["h_static"].copy_(h)
    g.replay()
    return d["ids_static"]
_LAST_HEAD = [None, None]
def _head_for(weight):
    if "LM_HEAD_ARTIFACTS_DIR" not in os.environ:
        key = (weight.device, weight.data_ptr())
        if _LAST_HEAD[0] == key:
            return _LAST_HEAD[1]
        d = _get_head(weight)
        _LAST_HEAD[0], _LAST_HEAD[1] = key, d
        return d
    return _get_head(weight)
@torch.inference_mode()
def decode_greedy(model, input_ids, max_new_tokens, eos_token_id=None, return_logits=False):
    weight = model.lm_head.weight
    head = _head_for(weight)
    maxcnt = head["maxcnt"]
    maxcnt.zero_()
    if input_ids.shape[0] == 1 and eos_token_id is None and not return_logits and max_new_tokens > 0:
        result = _decode_fast(model, head, weight, input_ids, max_new_tokens)
    else:
        result = _decode(model, head, weight, input_ids, max_new_tokens, eos_token_id, return_logits, False)
    if int(maxcnt.item()) > _CAP:
        # 打ち切られた候補があれば、入力から再開して各ステップの選択を確定する。
        result = _decode(model, head, weight, input_ids, max_new_tokens, eos_token_id, return_logits, True)
    return result
def _decode_fast(model, head, weight, input_ids, max_new_tokens):
    generated_ids = input_ids.new_empty((1, max_new_tokens))
    cols = generated_ids.unbind(1)
    mm = model.model
    out = mm(input_ids=input_ids, past_key_values=None, use_cache=True)
    _screen_graph(head, weight, out.last_hidden_state[:, -1, :])
    h_static, ids_static = head["h_static"], head["ids_static"]
    replay = head["graph"].replay
    cur = ids_static[:, None]
    cols[0].copy_(ids_static)
    for col in cols[1:]:
        out = mm(input_ids=cur, past_key_values=out.past_key_values, use_cache=True)
        h_static.copy_(out.last_hidden_state[:, -1, :])
        replay()
        col.copy_(ids_static)
    return generated_ids
def _decode(model, head, weight, input_ids, max_new_tokens, eos_token_id, return_logits, sync):
    batch_size = input_ids.shape[0]
    generated_ids = input_ids.new_empty((batch_size, max_new_tokens))
    step_logits = None
    if return_logits:
        step_logits = torch.empty(
            (batch_size, max_new_tokens, model.config.vocab_size),
            dtype=model.dtype,
            device=input_ids.device,
        )
    current_ids = input_ids
    past_key_values = None
    finished = None
    if eos_token_id is not None:
        finished = torch.zeros(batch_size, dtype=torch.bool, device=input_ids.device)
    for step in range(max_new_tokens):
        out = model.model(input_ids=current_ids, past_key_values=past_key_values, use_cache=True)
        past_key_values = out.past_key_values
        h = out.last_hidden_state[:, -1, :]
        if sync or batch_size != 1:
            next_ids = _screen_argmax(head, weight, h, sync)
        else:
            next_ids = _screen_graph(head, weight, h)
        if finished is not None:
            # 終了済みの系列を EOS で埋め、固定長の出力を保つ。
            next_ids = next_ids.masked_fill(finished, eos_token_id)
            finished = next_ids == eos_token_id
        generated_ids[:, step] = next_ids
        if step_logits is not None:
            step_logits[:, step, :] = F.linear(h, weight).to(model.dtype)
        current_ids = next_ids[:, None]
    if return_logits:
        return generated_ids, step_logits
    return generated_ids
# EVOLVE-BLOCK-END
