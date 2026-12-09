# System Instructions

Optimize Qwen3.5-0.8B greedy decoding throughput in CUDA BF16. You may rewrite the ENTIRE EVOLVE-BLOCK (patch type full) or return one SEARCH/REPLACE block (patch type diff); follow the format the user message requests for this proposal. Structural changes are welcome: Triton kernel fusion, restructuring the decode loop inside the block, module-level caches. Hard constraints: keep the decode_greedy signature and return contract; the evaluator requires at least 98% token agreement and at most 1.01x reference perplexity, then scores median decode tokens per second. The seed already contains an exact INT8-screened LM head whose bounds keep the argmax bitwise-exact; do not weaken its bounds, margins or final full-precision rescoring. Do not capture the whole decode step in a CUDA graph. Wrapping the model or model.forward in torch.compile is a known dead end on this hybrid DeltaNet model; do not propose it. Do not use tools, do not read or list files, and do not ask questions. The full current program is in the user message. Reply with the patch as plain text only. Edit only inside the EVOLVE-BLOCK; preserve the markers and all bytes outside them. Preserve the model, dtype, token outputs, logits, KV cache, shapes and EOS behavior. The evaluator requires at least 98% token agreement and at most 1.01x reference perplexity, then scores median decode tokens per second. Avoid changes specific to evaluation prompts.
You MUST respond using an edit name, description, and the exact SEARCH/REPLACE diff format shown below to indicate changes:

<NAME>
A shortened name summarizing the edit you are proposing. Lowercase, no spaces, underscores allowed.
</NAME>

<DESCRIPTION>
A description and argumentation process of the edit you are proposing.
</DESCRIPTION>

<DIFF>
<<<<<<< SEARCH
# Original code to find and replace (must match exactly including indentation)
=======
# New replacement code
>>>>>>> REPLACE

</DIFF>


Example of a valid diff format:
<DIFF>
<<<<<<< SEARCH
for i in range(m):
    for j in range(p):
        for k in range(n):
            C[i, j] += A[i, k] * B[k, j]
=======
# Reorder loops for better memory access pattern
for i in range(m):
    for k in range(n):
        for j in range(p):
            C[i, j] += A[i, k] * B[k, j]
>>>>>>> REPLACE

</DIFF>

* You may only modify text that lies below a line containing "EVOLVE-BLOCK-START" and above the next "EVOLVE-BLOCK-END". Everything outside those markers is read-only.
* Do not repeat the markers "EVOLVE-BLOCK-START" and "EVOLVE-BLOCK-END" in the SEARCH/REPLACE blocks.  
* Every block’s SEARCH section must be copied **verbatim** from the current file, including indentation.
* You can propose multiple independent edits. SEARCH/REPLACE blocks follow one after another. DO NOT ADD ANY OTHER TEXT BETWEEN THESE BLOCKS.
* Make sure the file still runs after your changes.

# Previous Messages

[]

# User Request

Here are the performance metrics of a set of previously implemented programs:

# Prior programs

```python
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
# 二段選別 LM head のシード（task/qwen/scripts/screening_head.py の Triton 版をブロック内へ自己完結で移植）。
# 次トークンは常に選別 head で決める。最終段は参照 F.linear と同じ cublasLt アルゴリズムで採点するので、
# 首位の id と BF16 logit は参照の全幅 F.linear + argmax（同点は最小 ID）とビット一致する。
import ctypes
import json

import triton
import triton.language as tl
from torch.nn import functional as F

_VOCAB = 248320
_HIDDEN = 1024
_U32 = 2.0 ** -24  # FP32 の単位丸め誤差
_CAP = 64  # 最終段で採点する行数の上限（超えたら全幅 F.linear に落とす）
_BLOCK_N1 = 32
_BLOCK_K1 = 256
_BLOCK_N2 = 2048
_HEAD_CACHE = {}  # (成果物パス, device, weight.data_ptr()) -> 状態


def _gamma(n):
    """Higham の γ_n = n·u/(1 − n·u)。加算順序によらず n 項内積の FP32 誤差を抑える。"""
    return n * _U32 / (1 - n * _U32)


def _artifacts_dir():
    env = os.environ.get("LM_HEAD_ARTIFACTS_DIR")
    if env:
        return Path(env).resolve()
    return Path(sys.prefix).resolve().parent / "artifacts" / "lm_head_basis" / MODEL_REVISION


def _round_up_f32(x64):
    x32 = x64.float()
    return torch.where(x32.double() < x64, torch.nextafter(x32, torch.full_like(x32, float("inf"))), x32)


# 上界（ŝ_i = 参照 cuBLAS の FP32 蓄積値、c_i = 粗採点の FP32 計算値、w̃_i = s_i q_i は行ごと対称 INT8）:
#   |ŝ_i − c_i| ≤ γ_1024‖w_i‖‖h‖ + ‖w_i − w̃_i‖‖h‖ + γ_1025·s_i‖q_i‖‖h‖ = b_i‖h‖（b_i は FP64 で計算し切り上げ）
# 除外は U_i < τ − δ（τ = max_m L_m、δ = 2^-6|τ| + 1e-6 は BF16 丸めの余白）。導出は screening_head.py を参照。
@triton.jit
def _coarse_kernel(q_ptr, scale_ptr, b_ptr, h_ptr, U_ptr, bmax_ptr, cnt_ptr, V, hn_up,
                   K: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < V
    acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    hsq = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for k0 in tl.static_range(0, K, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        hv = tl.load(h_ptr + cols).to(tl.float32)
        q = tl.load(q_ptr + rows[:, None].to(tl.int64) * K + cols[None, :], mask=rmask[:, None], other=0)
        acc += q.to(tl.float32) * hv[None, :]
        hsq += hv * hv
    c = tl.sum(acc, axis=1) * tl.load(scale_ptr + rows, mask=rmask, other=1.0)
    hn = tl.sqrt_rn(tl.sum(hsq, axis=0)) * hn_up
    slack = tl.load(b_ptr + rows, mask=rmask, other=0.0) * hn + 1e-5 * tl.abs(c) + 1e-6
    tl.store(U_ptr + rows, c + slack, mask=rmask)
    L = tl.where(rmask, c - slack, float("-inf"))
    tl.store(bmax_ptr + pid, tl.max(L, axis=0))
    if pid == 0:
        tl.store(cnt_ptr, 0)


@triton.jit
def _compact_kernel(U_ptr, bmax_ptr, nblk, idx_ptr, cnt_ptr, V,
                    CAP: tl.constexpr, NB: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, NB)
    tau = tl.max(tl.load(bmax_ptr + offs, mask=offs < nblk, other=float("-inf")), axis=0)
    thr = tau - (tl.abs(tau) * 0.015625 + 1e-6)  # τ − δ
    rows = pid * BLOCK + tl.arange(0, BLOCK)
    u = tl.load(U_ptr + rows, mask=rows < V, other=float("-inf"))
    keep = u >= thr
    slot = tl.atomic_add(cnt_ptr + tl.zeros((BLOCK,), dtype=tl.int32), 1, mask=keep)
    tl.store(idx_ptr + slot, rows.to(tl.int64), mask=keep & (slot < CAP))


@triton.jit
def _gather_kernel(w_ptr, idx_ptr, cnt_ptr, wg_ptr, gidx_ptr, K: tl.constexpr, CAP: tl.constexpr):
    # 生存行 idx[0:n] を Wg[0:CAP] に集める。空きは idx[0] の複製（τ の行が必ず残るので n ≥ 1）。
    i = tl.program_id(0)
    n = tl.load(cnt_ptr)
    j = tl.where(i < tl.minimum(n, CAP), i, 0)
    row = tl.load(idx_ptr + j)
    cols = tl.arange(0, K)
    tl.store(wg_ptr + i * K + cols, tl.load(w_ptr + row * K + cols))
    tl.store(gidx_ptr + i, row)


@triton.jit
def _select_kernel(o_ptr, gidx_ptr, id_ptr, V, CAP: tl.constexpr):
    # 最大の BF16 値、同点は最小 ID（参照 argmax と同じ）。
    offs = tl.arange(0, CAP)
    o = tl.load(o_ptr + offs).to(tl.float32)
    gid = tl.load(gidx_ptr + offs)
    m = tl.max(o, axis=0)
    tl.store(id_ptr, tl.min(tl.where(o == m, gid, V), axis=0))


class _LtGemv:
    """参照 F.linear(h, W)（M=1, N=248320, K=1024）で cublasLt が選ぶアルゴリズムを取り出し、集めた CAP 行に当てる。
    torch の F.linear を CAP 行に呼ぶと別アルゴリズムが選ばれ BF16 でビット不一致が出るため（notes_T4.md）。"""

    def __init__(self, weight):
        import nvidia.cublas

        ct = ctypes
        self.lt = lt = ct.CDLL(str(Path(nvidia.cublas.__path__[0]) / "lib" / "libcublasLt.so.11"))

        class Algo(ct.Structure):
            _fields_ = [("data", ct.c_uint64 * 8)]

        class Heur(ct.Structure):
            _fields_ = [("algo", Algo), ("ws", ct.c_size_t), ("state", ct.c_int),
                        ("waves", ct.c_float), ("res", ct.c_int * 4)]

        def ok(status, what):
            if status != 0:
                raise RuntimeError(f"cublasLt {what} failed: status {status}")

        self.ok = ok
        self.handle = ct.c_void_p()
        ok(lt.cublasLtCreate(ct.byref(self.handle)), "create")
        self.desc = ct.c_void_p()
        ok(lt.cublasLtMatmulDescCreate(ct.byref(self.desc), 68, 0), "desc")  # COMPUTE_32F, scale R_32F
        opT, opN = ct.c_int32(1), ct.c_int32(0)
        ok(lt.cublasLtMatmulDescSetAttribute(self.desc, 3, ct.byref(opT), 4), "transa")
        ok(lt.cublasLtMatmulDescSetAttribute(self.desc, 4, ct.byref(opN), 4), "transb")

        def layout(rows, cols, ld):
            lay = ct.c_void_p()
            ok(lt.cublasLtMatrixLayoutCreate(ct.byref(lay), 14, ct.c_uint64(rows), ct.c_uint64(cols),
                                             ct.c_int64(ld)), "layout")  # CUDA_R_16BF
            return lay

        self.Bl = layout(_HIDDEN, 1, _HIDDEN)
        Af, Cf = layout(_HIDDEN, _VOCAB, _HIDDEN), layout(_VOCAB, 1, _VOCAB)
        self.A, self.C = layout(_HIDDEN, _CAP, _HIDDEN), layout(_CAP, 1, _CAP)
        # torch と同じ条件（ワークスペース 8519680 B、アラインメント 16 B）でヒューリスティックの首位を取る
        pref = ct.c_void_p()
        ok(lt.cublasLtMatmulPreferenceCreate(ct.byref(pref)), "pref")
        ws = ct.c_uint64(8519680)
        ok(lt.cublasLtMatmulPreferenceSetAttribute(pref, 1, ct.byref(ws), 8), "pref ws")
        for attr in (5, 6, 7, 8):
            al = ct.c_uint32(16)
            ok(lt.cublasLtMatmulPreferenceSetAttribute(pref, attr, ct.byref(al), 4), "pref align")
        heur, nret = Heur(), ct.c_int()
        ok(lt.cublasLtMatmulAlgoGetHeuristic(self.handle, self.desc, Af, self.Bl, Cf, Cf, pref, 1,
                                             ct.byref(heur), ct.byref(nret)), "heuristic")
        assert nret.value == 1 and heur.state == 0 and heur.ws == 0, (nret.value, heur.state, heur.ws)
        self.algo = heur.algo
        chk = Heur()
        ok(lt.cublasLtMatmulAlgoCheck(self.handle, self.desc, self.A, self.Bl, self.C, self.C,
                                      ct.byref(self.algo), ct.byref(chk)), "algo check")
        assert chk.ws == 0
        self.alpha, self.beta = ct.c_float(1.0), ct.c_float(0.0)
        # 取り出したアルゴリズムが参照 F.linear と全幅でビット一致することを確かめる
        g = torch.Generator(device=weight.device).manual_seed(0)
        h = (torch.randn(1, _HIDDEN, device=weight.device, generator=g) * 4).bfloat16()
        out = torch.empty(_VOCAB, dtype=torch.bfloat16, device=weight.device)
        self._run(weight, h, out, Af, Cf)
        if not torch.equal(out.view(torch.int16), F.linear(h, weight)[0].view(torch.int16)):
            raise RuntimeError("cublasLt の再現が参照 F.linear と一致しない")

    def _run(self, Wm, h, out, A, C):
        ct = ctypes
        self.ok(self.lt.cublasLtMatmul(
            self.handle, self.desc, ct.byref(self.alpha), ct.c_void_p(Wm.data_ptr()), A,
            ct.c_void_p(h.data_ptr()), self.Bl, ct.byref(self.beta), ct.c_void_p(out.data_ptr()), C,
            ct.c_void_p(out.data_ptr()), C, ct.byref(self.algo), None, ct.c_size_t(0),
            ct.c_void_p(torch.cuda.current_stream().cuda_stream)), "matmul")

    def __call__(self, Wg, h, out):
        self._run(Wg, h, out, self.A, self.C)


class _Fast:
    """2 回目以降はコンパイル済みカーネルを直接起動して Triton の JIT 起動の手間（約 15 µs）を省く。
    特殊化が変わり得るのはポインタの 16 B アラインメントだけなので、全ポインタが揃うときだけ直接起動する。"""

    def __init__(self, fn, grid, num_warps):
        self.fn, self.grid, self.num_warps, self.k = fn, grid, num_warps, None

    def __call__(self, *args, **constexprs):
        aligned = all(a.data_ptr() % 16 == 0 for a in args if isinstance(a, torch.Tensor))
        if self.k is None or not aligned:
            k = self.fn[self.grid](*args, **constexprs, num_warps=self.num_warps)
            if aligned:
                self.k = k
            return
        k = self.k
        k.run(self.grid[0], 1, 1, torch.cuda.current_stream().cuda_stream, k.function, k.packed_metadata,
              None, None, None, *args, *constexprs.values())


def _get_head(weight):
    """初回に INT8 量子化・余白係数・cublasLt を用意し、(成果物パス, weight) をキーにキャッシュする。"""
    art = _artifacts_dir()
    key = (str(art), weight.device, weight.data_ptr())
    d = _HEAD_CACHE.get(key)
    if d is not None:
        return d
    assert weight.dtype == torch.bfloat16 and weight.shape == (_VOCAB, _HIDDEN), (weight.dtype, weight.shape)
    assert not torch.backends.cuda.matmul.allow_tf32, "TF32 では上界の前提が崩れる"
    # 成果物（Q_hidden 基底）は manifest の revision だけ照合する。INT8 版の上界は基底を使わない（notes_T4.md）。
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
        "q8": q8, "scale": scale, "b": bcoef, "nblk": nblk, "hn_up": 1 + 2 * _gamma(1026),
        "U": torch.empty(_VOCAB, dtype=torch.float32, device=dev),
        "bmax": torch.empty(nblk, dtype=torch.float32, device=dev),
        "idx": torch.empty(_CAP, dtype=torch.int64, device=dev),
        "cnt": torch.zeros(1, dtype=torch.int32, device=dev),
        "maxcnt": torch.zeros(1, dtype=torch.int32, device=dev),
        "Wg": torch.empty(_CAP, _HIDDEN, dtype=torch.bfloat16, device=dev),
        "gidx": torch.empty(_CAP, dtype=torch.int64, device=dev),
        "o": torch.empty(_CAP, dtype=torch.bfloat16, device=dev),
        "lt": _LtGemv(weight),
        "coarse": _Fast(_coarse_kernel, (nblk,), 4),
        "compact": _Fast(_compact_kernel, (triton.cdiv(_VOCAB, _BLOCK_N2),), 8),
        "gather": _Fast(_gather_kernel, (_CAP,), 4),
        "select": _Fast(_select_kernel, (1,), 4),
    }
    _HEAD_CACHE[key] = d
    return d


def _screen_argmax(d, weight, h, sync):
    """h: BF16 [B, 1024] → 参照 F.linear(h, W).argmax(-1) とビット一致する LongTensor [B]。

    sync=False：ホスト同期をしない（CPU が次ステップの起動を先に積める）。生存行数の最大値を d["maxcnt"] に GPU 上で記録し、
    呼び出し側が最後に 1 回だけ確かめる（> CAP なら同期版でやり直す）。sync=True：毎行確かめ、超えたら参照と同一の全幅採点。
    """
    B = h.shape[0]
    ids = torch.empty(B, dtype=torch.int64, device=h.device)
    for b in range(B):
        row = h[b].contiguous()
        d["coarse"](d["q8"], d["scale"], d["b"], row, d["U"], d["bmax"], d["cnt"], _VOCAB, d["hn_up"],
                    K=_HIDDEN, BLOCK_N=_BLOCK_N1, BLOCK_K=_BLOCK_K1)
        d["compact"](d["U"], d["bmax"], d["nblk"], d["idx"], d["cnt"], _VOCAB,
                     CAP=_CAP, NB=triton.next_power_of_2(d["nblk"]), BLOCK=_BLOCK_N2)
        d["gather"](weight, d["idx"], d["cnt"], d["Wg"], d["gidx"], K=_HIDDEN, CAP=_CAP)
        d["lt"](d["Wg"], row, d["o"])
        d["select"](d["o"], d["gidx"], ids[b:], _VOCAB, CAP=_CAP)
        if not sync:
            torch.maximum(d["maxcnt"], d["cnt"], out=d["maxcnt"])
        elif int(d["cnt"].item()) > _CAP:
            ids[b] = F.linear(row[None], weight)[0].argmax()
    return ids


def _screen_graph(d, weight, h):
    """B=1 の非同期版を CUDA グラフで再生する（CPU 側の起動コストを 1 回の replay に畳む）。
    出力 ids はグラフの静的バッファ。次ステップの埋め込みは同じストリームで先に読むので、上書きと競合しない。"""
    g = d.get("graph")
    if g is None:
        d["h_static"] = torch.empty(1, _HIDDEN, dtype=torch.bfloat16, device=h.device)
        d["h_static"].copy_(h)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):  # JIT と _Fast の直接起動を済ませてから捕捉する
                _screen_argmax(d, weight, d["h_static"], False)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            d["ids_static"] = _screen_argmax(d, weight, d["h_static"], False)
        d["graph"] = g
    d["h_static"].copy_(h)
    g.replay()
    return d["ids_static"]


_LAST_HEAD = [None, None]  # 直前の (device, weight.data_ptr()) と状態。LM_HEAD_ARTIFACTS_DIR が未設定のときだけ使う


def _head_for(weight):
    """decode ごとの _get_head（_artifacts_dir() のパス解決とキー作成）を省く近道。
    成果物の場所を環境変数で変えている場合は従来どおり _get_head でキーを作り直す。"""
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
        # どこかのステップで生存行が CAP を超え、そのステップのトークンが未確定だった。同期版で最初からやり直す。
        result = _decode(model, head, weight, input_ids, max_new_tokens, eos_token_id, return_logits, True)
    return result


def _decode_fast(model, head, weight, input_ids, max_new_tokens):
    """速度計測の経路（B=1、EOS なし、logits なし）。_decode と同じ演算列だが、ステップごとの
    dict 参照・スライス・ビュー生成をループの外へ出し、head はグラフの replay だけにする。"""
    generated_ids = input_ids.new_empty((1, max_new_tokens))
    cols = generated_ids.unbind(1)  # cols[step] は generated_ids[:, step] のビュー（形 [1]）
    mm = model.model
    out = mm(input_ids=input_ids, past_key_values=None, use_cache=True)
    _screen_graph(head, weight, out.last_hidden_state[:, -1, :])  # 初回はここでグラフを捕捉する
    g, h_static, ids_static = head["graph"], head["h_static"], head["ids_static"]
    cur = ids_static[:, None]  # 次ステップの入力（静的バッファのビュー。埋め込みが replay より先に読む）
    cols[0].copy_(ids_static)
    for step in range(1, max_new_tokens):
        out = mm(input_ids=cur, past_key_values=out.past_key_values, use_cache=True)
        h_static.copy_(out.last_hidden_state[:, -1, :])
        g.replay()
        cols[step].copy_(ids_static)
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

```

Performance metrics:
Combined score to maximize: 41.48
decode_tok_s: 41.48; token_match_rate: 1.00; ref_ppl: 1.41; cand_ppl: 1.41; ppl_ratio: 1.00; vram_peak_mib: 1750.41

```python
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
def _prepare_hidden(h, norm, count, HN_UP: tl.constexpr):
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
    tl.store(count, 0)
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
            weights = tl.load(q + rows[:, None] * K + k[None, :],
                              mask=valid[:, None], other=0).to(tl.bfloat16)
            hidden = tl.load(h + k)
            rhs = tl.where(lanes[None, :] == 0, hidden[:, None], 0).to(tl.bfloat16)
            acc = tl.dot(weights, rhs, acc)
        dot = tl.sum(tl.where(lanes[None, :] == 0, acc, 0.0), axis=1)
    else:
        acc = tl.zeros((R, TK), tl.float32)
        for block in tl.static_range(K // TK):
            k = block * TK + cols
            weights = tl.load(q + rows[:, None] * K + k[None, :],
                              mask=valid[:, None], other=0).to(tl.float32)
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
def _threshold(lower_max, threshold, N: tl.constexpr, B: tl.constexpr):
    offsets = tl.arange(0, B)
    tau = tl.max(tl.load(lower_max + offsets, mask=offsets < N, other=float("-inf")),
                 axis=0)
    tl.store(threshold, tau - (tl.abs(tau) * 0.015625 + 1e-6))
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
    source = tl.load(indices + tl.where(slot < tl.minimum(n, CAP), slot, 0),
                     mask=n > 0, other=0)
    cols = tl.arange(0, K)
    tl.store(gathered + slot * K + cols, tl.load(weight + source * K + cols))
@triton.jit
def _pick(scores, indices, count, overflow, output,
          V: tl.constexpr, CAP: tl.constexpr):
    slots = tl.arange(0, CAP)
    n = tl.load(count)
    valid = slots < n
    values = tl.load(scores + slots, mask=valid, other=float("-inf")).to(tl.float32)
    rows = tl.load(indices + slots, mask=valid, other=V)
    best = tl.max(values, axis=0)
    winner = tl.min(tl.where(valid & (values == best), rows, V), axis=0)
    tl.store(output, tl.where(winner < V, winner, 0))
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
            h = (torch.randn(1, _HIDDEN, device=weight.device, generator=generator) * 4).bfloat16()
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
        self.overflow = empty((1,), torch.int32).zero_()
        self.gathered = empty((_CAP, _HIDDEN), torch.bfloat16)
        self.scores = empty((_CAP,), torch.bfloat16)
        self.output = empty((1,), torch.int64)
        self.token_input = self.output[:, None]
        self.lt = _LtGemv(weight)
        self.graph = None
    def launch(self, h):
        _prepare_hidden[(1,)](h, self.norm, self.count, 1 + 2 * _gamma(1026))
        _intervals[(self.tiles,)](
            self.q, self.scale, self.b, h, self.norm, self.upper, self.lower_max,
            _VOCAB, _HIDDEN, self.rows, self.tile_k, self.mma, num_warps=4,
        )
        _threshold[(1,)](
            self.lower_max, self.threshold, self.tiles, triton.next_power_of_2(self.tiles),
            num_warps=8, enable_fp_fusion=False,
        )
        _pack_survivors[(triton.cdiv(_VOCAB, 1024),)](
            self.upper, self.threshold, self.indices, self.count, _VOCAB, _CAP, 1024,
        )
        _gather[(_CAP,)](self.weight, self.indices, self.count, self.gathered, _HIDDEN, _CAP)
        self.lt(self.gathered, h, self.scores)
        _pick[(1,)](
            self.scores, self.indices, self.count, self.overflow, self.output, _VOCAB, _CAP,
        )
    def capture(self):
        device = self.hidden.device
        current = torch.cuda.current_stream(device)
        side = torch.cuda.Stream(device=device)
        side.wait_stream(current)
        with torch.cuda.stream(side):
            self.launch(self.hidden)
        current.wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.launch(self.hidden)
        self.graph = graph
    def one(self, h):
        self.hidden.copy_(h)
        if self.graph is None:
            self.capture()
        self.graph.replay()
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
def _decode_one(model, head, input_ids, steps):
    generated = input_ids.new_empty((1, steps))
    destinations = generated.unbind(1)
    backbone = model.model
    out = backbone(input_ids=input_ids, past_key_values=None, use_cache=True)
    destinations[0].copy_(head.one(out.last_hidden_state[:, -1, :]))
    hidden, output, current = head.hidden, head.output, head.token_input
    replay = head.graph.replay
    for dest in destinations[1:]:
        out = backbone(input_ids=current, past_key_values=out.past_key_values, use_cache=True)
        hidden.copy_(out.last_hidden_state[:, -1, :])
        replay()
        dest.copy_(output)
    return generated
def _decode(model, head, input_ids, steps, eos_token_id, return_logits, full=False):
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
        if full:
            # フォールバックも行ごとに参照 GEMV を使う。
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
    if max_new_tokens == 0 or input_ids.shape[0] == 0:
        return _decode(model, None, input_ids, max_new_tokens, eos_token_id, return_logits, True)
    with torch.cuda.device(model.lm_head.weight.device):
        head = _head_for(model.lm_head.weight)
        head.overflow.zero_()
        if input_ids.shape[0] == 1 and eos_token_id is None and not return_logits:
            result = _decode_one(model, head, input_ids, max_new_tokens)
        else:
            result = _decode(model, head, input_ids, max_new_tokens, eos_token_id, return_logits)
        if int(head.overflow.item()) > _CAP:
            return _decode(model, head, input_ids, max_new_tokens, eos_token_id, return_logits, True)
        return result
# EVOLVE-BLOCK-END

```

Performance metrics:
Combined score to maximize: 42.06
decode_tok_s: 42.06; token_match_rate: 1.00; ref_ppl: 1.41; cand_ppl: 1.41; ppl_ratio: 1.00; vram_peak_mib: 1750.40


# Current program

Here is the current program we are trying to improve (you will need to propose a modification to it below):

```python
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
# Fused: compute norm in tile 0 and store to global, all tiles read it after a spin-wait.
# This eliminates the separate _prepare_hidden kernel.
@triton.jit
def _intervals_fused(q, scale, b, h, norm_ptr, count_ptr, upper, lower_max,
                     V: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
                     TK: tl.constexpr, HN_UP: tl.constexpr, MMA: tl.constexpr):
    tile = tl.program_id(0)
    rows = tile * R + tl.arange(0, R)
    valid = rows < V
    # Every tile computes the norm (redundant but avoids sync).
    # With K=1024 and TK=256, this is just 4 loads of 256 floats.
    cols = tl.arange(0, TK)
    hsq = tl.zeros((TK,), tl.float32)
    for block in tl.static_range(K // TK):
        k = block * TK + cols
        hv = tl.load(h + k).to(tl.float32)
        hsq += hv * hv
    hn = tl.sqrt_rn(tl.sum(hsq, axis=0)) * HN_UP
    if tile == 0:
        tl.store(norm_ptr, hn)
        tl.store(count_ptr, 0)
    # Coarse dot product
    if MMA:
        lanes = tl.arange(0, 16)
        acc = tl.zeros((R, 16), tl.float32)
        for block in range(K // TK):
            k = block * TK + cols
            weights = tl.load(q + rows[:, None] * K + k[None, :],
                              mask=valid[:, None], other=0).to(tl.bfloat16)
            hidden = tl.load(h + k)
            rhs = tl.where(lanes[None, :] == 0, hidden[:, None], 0).to(tl.bfloat16)
            acc = tl.dot(weights, rhs, acc)
        dot = tl.sum(tl.where(lanes[None, :] == 0, acc, 0.0), axis=1)
    else:
        acc = tl.zeros((R, TK), tl.float32)
        for block in tl.static_range(K // TK):
            k = block * TK + cols
            weights = tl.load(q + rows[:, None] * K + k[None, :],
                              mask=valid[:, None], other=0).to(tl.float32)
            hidden = tl.load(h + k).to(tl.float32)
            acc += weights * hidden[None, :]
        dot = tl.sum(acc, axis=1)
    c = dot * tl.load(scale + rows, mask=valid, other=1.0)
    radius = (
        tl.load(b + rows, mask=valid, other=0.0) * hn
        + 1e-5 * tl.abs(c) + 1e-6
    )
    tl.store(upper + rows, c + radius, mask=valid)
    tl.store(lower_max + tile, tl.max(tl.where(valid, c - radius, float("-inf")), axis=0))
# Fused: threshold + pack_survivors in one kernel to eliminate a launch.
@triton.jit
def _pack_fused(upper, lower_max, indices, count,
                V: tl.constexpr, CAP: tl.constexpr, NB: tl.constexpr,
                NTILES: tl.constexpr, B: tl.constexpr):
    # Every block computes the threshold (redundant but avoids a separate kernel + sync).
    boffs = tl.arange(0, NB)
    tau = tl.max(tl.load(lower_max + boffs, mask=boffs < NTILES, other=float("-inf")), axis=0)
    thr = tau - (tl.abs(tau) * 0.015625 + 1e-6)
    rows = tl.program_id(0) * B + tl.arange(0, B)
    valid = rows < V
    u = tl.load(upper + rows, mask=valid, other=float("-inf"))
    keep = valid & (u >= thr)
    n = tl.sum(keep.to(tl.int32), axis=0)
    if n > 0:
        first = tl.atomic_add(count, n, sem="relaxed")
        pos = first + tl.cumsum(keep.to(tl.int32), axis=0) - 1
        tl.store(indices + pos, rows.to(tl.int64), mask=keep & (pos < CAP))
@triton.jit
def _gather(weight, indices, count, gathered, K: tl.constexpr, CAP: tl.constexpr):
    slot = tl.program_id(0)
    n = tl.load(count)
    source = tl.load(indices + tl.where(slot < tl.minimum(n, CAP), slot, 0),
                     mask=n > 0, other=0)
    cols = tl.arange(0, K)
    tl.store(gathered + slot * K + cols, tl.load(weight + source * K + cols))
@triton.jit
def _pick(scores, indices, count, overflow, output,
          V: tl.constexpr, CAP: tl.constexpr):
    slots = tl.arange(0, CAP)
    n = tl.load(count)
    valid = slots < n
    values = tl.load(scores + slots, mask=valid, other=float("-inf")).to(tl.float32)
    rows = tl.load(indices + slots, mask=valid, other=V)
    best = tl.max(values, axis=0)
    winner = tl.min(tl.where(valid & (values == best), rows, V), axis=0)
    tl.store(output, tl.where(winner < V, winner, 0))
    tl.store(overflow, tl.maximum(tl.load(overflow), tl.where(n == 0, CAP + 1, n)))
class _LtGemv:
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
            h = (torch.randn(1, _HIDDEN, device=weight.device, generator=generator) * 4).bfloat16()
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
        self.pack_blocks = triton.cdiv(_VOCAB, 1024)
        self.nb_pow2 = triton.next_power_of_2(self.tiles)
        self.hn_up = 1 + 2 * _gamma(1026)
        self.q = empty(weight.shape, torch.int8)
        self.scale = empty((_VOCAB,))
        self.b = empty((_VOCAB,))
        gamma = _gamma(1025)
        for start in range(0, _VOCAB, 16384):
            span = slice(start, start + 16384)
            w = weight[span].double()
            sc = (w.abs().amax(dim=1) / 127).float()
            sc = torch.where(sc > 0, sc, torch.ones_like(sc))
            qq = (w / sc.double()[:, None]).round().clamp(-127, 127)
            reconstructed = qq * sc.double()[:, None]
            bound = (
                (w - reconstructed).norm(dim=1) * (1 + 1e-12)
                + gamma * (reconstructed.norm(dim=1) + w.norm(dim=1)) * (1 + 1e-12)
            ) * (1 + 1e-4)
            self.q[span] = qq.to(torch.int8)
            self.scale[span] = sc
            self.b[span] = _round_up_f32(bound)
        self.hidden = empty((1, _HIDDEN), torch.bfloat16)
        self.norm = empty((1,))
        self.upper = empty((_VOCAB,))
        self.lower_max = empty((self.tiles,))
        self.indices = empty((_CAP,), torch.int64)
        self.count = empty((1,), torch.int32)
        self.overflow = empty((1,), torch.int32).zero_()
        self.gathered = empty((_CAP, _HIDDEN), torch.bfloat16)
        self.scores = empty((_CAP,), torch.bfloat16)
        self.output = empty((1,), torch.int64)
        self.token_input = self.output[:, None]
        self.lt = _LtGemv(weight)
        self.graph = None
    def launch(self, h):
        _intervals_fused[(self.tiles,)](
            self.q, self.scale, self.b, h, self.norm, self.count,
            self.upper, self.lower_max,
            _VOCAB, _HIDDEN, self.rows, self.tile_k, self.hn_up, self.mma,
            num_warps=4,
        )
        _pack_fused[(self.pack_blocks,)](
            self.upper, self.lower_max, self.indices, self.count,
            _VOCAB, _CAP, self.nb_pow2, self.tiles, 1024,
        )
        _gather[(_CAP,)](self.weight, self.indices, self.count, self.gathered, _HIDDEN, _CAP)
        self.lt(self.gathered, h, self.scores)
        _pick[(1,)](
            self.scores, self.indices, self.count, self.overflow, self.output, _VOCAB, _CAP,
        )
    def capture(self):
        device = self.hidden.device
        current = torch.cuda.current_stream(device)
        side = torch.cuda.Stream(device=device)
        side.wait_stream(current)
        with torch.cuda.stream(side):
            self.launch(self.hidden)
        current.wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.launch(self.hidden)
        self.graph = graph
    def one(self, h):
        self.hidden.copy_(h)
        if self.graph is None:
            self.capture()
        self.graph.replay()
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
def _decode_one(model, head, input_ids, steps):
    generated = input_ids.new_empty((1, steps))
    destinations = generated.unbind(1)
    backbone = model.model
    out = backbone(input_ids=input_ids, past_key_values=None, use_cache=True)
    destinations[0].copy_(head.one(out.last_hidden_state[:, -1, :]))
    hidden = head.hidden
    output = head.output
    current = head.token_input
    replay = head.graph.replay
    bb = backbone
    for dest in destinations[1:]:
        out = bb(input_ids=current, past_key_values=out.past_key_values, use_cache=True)
        hidden.copy_(out.last_hidden_state[:, -1, :])
        replay()
        dest.copy_(output)
    return generated
def _decode(model, head, input_ids, steps, eos_token_id, return_logits, full=False):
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
        if full:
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
    if max_new_tokens == 0 or input_ids.shape[0] == 0:
        return _decode(model, None, input_ids, max_new_tokens, eos_token_id, return_logits, True)
    with torch.cuda.device(model.lm_head.weight.device):
        head = _head_for(model.lm_head.weight)
        head.overflow.zero_()
        if input_ids.shape[0] == 1 and eos_token_id is None and not return_logits:
            result = _decode_one(model, head, input_ids, max_new_tokens)
        else:
            result = _decode(model, head, input_ids, max_new_tokens, eos_token_id, return_logits)
        if int(head.overflow.item()) > _CAP:
            return _decode(model, head, input_ids, max_new_tokens, eos_token_id, return_logits, True)
        return result
# EVOLVE-BLOCK-END

```

Here are the performance metrics of the program:

Combined score to maximize: 41.59
decode_tok_s: 41.59; token_match_rate: 1.00; ref_ppl: 1.41; cand_ppl: 1.41; ppl_ratio: 1.00; vram_peak_mib: 1750.40

# Instructions

Make sure that the changes you propose are consistent with each other. For example, if you refer to a new config variable somewhere, you should also propose a change to add that variable.

Note that the changes you propose will be applied sequentially, so you should assume that the previous changes have already been applied when writing the SEARCH block.

# Task

Suggest a new idea to improve the performance of the code that is inspired by your expert knowledge of the considered subject.
Your goal is to maximize the `combined_score` of the program.
Describe each change with a SEARCH/REPLACE block.

IMPORTANT: Do not rewrite the entire program - focus on targeted improvements.
