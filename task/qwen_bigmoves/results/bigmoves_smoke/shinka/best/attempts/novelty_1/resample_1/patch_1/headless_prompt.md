# System Instructions

Optimize Qwen3.5-0.8B greedy decoding throughput in CUDA BF16. You may rewrite the ENTIRE EVOLVE-BLOCK (patch type full) or return one SEARCH/REPLACE block (patch type diff); follow the format the user message requests for this proposal. Structural changes are welcome: Triton kernel fusion, restructuring the decode loop inside the block, module-level caches. Hard constraints: keep the decode_greedy signature and return contract; the evaluator requires at least 98% token agreement and at most 1.01x reference perplexity, then scores median decode tokens per second. The seed already contains an exact INT8-screened LM head whose bounds keep the argmax bitwise-exact; do not weaken its bounds, margins or final full-precision rescoring. Do not capture the whole decode step in a CUDA graph. Wrapping the model or model.forward in torch.compile is a known dead end on this hybrid DeltaNet model; do not propose it. Do not use tools, do not read or list files, and do not ask questions. The full current program is in the user message. Reply with the patch as plain text only. Edit only inside the EVOLVE-BLOCK; preserve the markers and all bytes outside them. Preserve the model, dtype, token outputs, logits, KV cache, shapes and EOS behavior. The evaluator requires at least 98% token agreement and at most 1.01x reference perplexity, then scores median decode tokens per second. Avoid changes specific to evaluation prompts.
Analyze the current program to identify its key parameters and algorithmic components, then design a new algorithm with different parameter settings and configurations.
You MUST respond using a short summary name, description and the full code:

<NAME>
A shortened name summarizing the code you are proposing. Lowercase, no 
spaces, underscores allowed.
</NAME>

<DESCRIPTION>
Identify the key parameters in the current approach and explain how your new parameter choices or algorithmic configuration will lead to better performance.
</DESCRIPTION>

<CODE>
```{language}
# The new parametric algorithm implementation here.
```
</CODE>

* Keep the markers "EVOLVE-BLOCK-START" and "EVOLVE-BLOCK-END" in the code.
* Identify parameters like: learning rates, iteration counts, thresholds, weights, selection criteria, etc.
* Design a new algorithm with different parameter values or configurations.
* Consider adaptive parameters, different optimization strategies, or alternative heuristics.
* Maintain the same inputs and outputs as the original program.
* Use the <NAME>, <DESCRIPTION>, and <CODE> delimiters to structure your response. It will be parsed afterwards.

# Previous Messages

[]

# User Request


# Current program

Here is the current program we are trying to improve (you will need to propose a new program with the same inputs and outputs as the original program, but with improved internal implementation):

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

Here are the performance metrics of the program:

Combined score to maximize: 41.92
decode_tok_s: 41.92; token_match_rate: 1.00; ref_ppl: 1.41; cand_ppl: 1.41; ppl_ratio: 1.00; vram_peak_mib: 1750.41

# Task

Rewrite the program to improve its performance on the specified metrics.
Provide the complete new program code.

IMPORTANT: Make sure your rewritten program maintains the same inputs and outputs as the original program, but with improved internal implementation.
