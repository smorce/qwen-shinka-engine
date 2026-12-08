"""二段選別 LM head（BIGMOVES_DESIGN.md 2.2 節の厳密一致規約、Phase 2）。

契約（T3 の bench_lm_head.py が使う）:
    ScreeningHead(weight: BF16 [248320, 1024] cuda, artifacts_dir, basis="Q_hidden")
    head(h BF16 [B, 1024]) -> LongTensor [B]
    head.forward_with_stats(h) -> (token_ids, top1_logit BF16 [B], stats)
        stats = {"stage1_survivors": int, "stage2_survivors": int, "full_eval_idx": LongTensor}
環境変数 SCREENING_HEAD_IMPL=torch|triton（既定 triton）。

T4 の結論（notes_T4.md）：この上界では 1 行も除外できない（全幅採点率 100%）。
そのため Triton 版は作っていない。SCREENING_HEAD_IMPL=triton を指定するとエラーにする。

上界の導出（g = Q_kᵀh の計算値、p_i = Q_kᵀw_i、p̂_i = 保存した BF16 射影値）:
    w_i·h = (w_i − Q_k p_i)·(h − Q_k g) + p_i·(Q_kᵀh − g) + p_i·((I − Q_kᵀQ_k) g) + p_i·g
したがって
    |w_i·h − p̂_i·g| ≤ rem_k[i]·‖h − Q_k g‖ + proj_err_k[i]·‖g‖ + ‖p_i‖·‖g − Q_kᵀh‖
rem_k と proj_err_k は T2 が FP64 で計算して切り上げた値（後者は ‖p̂−p‖ と非直交項を含む）。
第3項は FP32 で g を計算した誤差の項で、ε に含める。
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
from torch.nn import functional as F

VOCAB_SIZE = 248320
HIDDEN_SIZE = 1024
U32 = 2.0 ** -24  # FP32 の単位丸め誤差


def gamma(n: int) -> float:
    """Higham の γ_n = n·u/(1 − n·u)。加算順序（木・FMA）によらず n 項内積の誤差を抑える。"""
    return n * U32 / (1 - n * U32)


_CACHE: dict = {}


def _load(weight: torch.Tensor, artifacts_dir: Path, basis: str) -> dict:
    key = (str(artifacts_dir), basis, weight.device, weight.data_ptr())
    if key in _CACHE:
        return _CACHE[key]
    dev = weight.device

    def ld(rel: str) -> torch.Tensor:
        return torch.load(artifacts_dir / rel, map_location=dev, weights_only=True)

    Q = ld(f"{basis}.pt").float().contiguous()
    W64 = ld(f"{basis}/W64.pt")
    W64_256 = ld(f"{basis}/W64_256.pt")
    assert Q.shape == (HIDDEN_SIZE, 256), Q.shape
    assert W64.shape == (VOCAB_SIZE, 64) and W64_256.shape == (VOCAB_SIZE, 192)
    P = torch.cat([W64, W64_256], dim=1).contiguous()  # [V, 256] BF16
    d = {
        "Q": Q,
        "W64": W64.contiguous(),
        "P": P,
        "rem": {k: ld(f"{basis}/rem_norm_{k}.pt").float() for k in (64, 256)},
        "perr": {k: ld(f"{basis}/proj_err_{k}.pt").float() for k in (64, 256)},
    }
    # 一度だけ計算する定数（FP64 で計算し、相対 1e-6 切り上げ）
    wmax = float(weight.double().norm(dim=1).max()) * (1 + 1e-6)  # max_i ‖w_i‖
    qmax = float(Q.double().norm(dim=0).max()) * (1 + 1e-6)  # Q の列ノルム最大
    c = {"wmax": wmax, "qmax": qmax}
    for k in (64, 256):
        pmax = float(P[:, :k].double().norm(dim=1).max()) * (1 + 1e-6)  # max ‖p̂_i‖
        c[k] = {"pmax": pmax, "ptrue_max": pmax + float(d["perr"][k].max())}  # ‖p_i‖ ≤ ‖p̂_i‖ + proj_err
    d["const"] = c
    _CACHE[key] = d
    return d


class ScreeningHead:
    def __init__(self, weight: torch.Tensor, artifacts_dir, basis: str = "Q_hidden"):
        assert weight.dtype == torch.bfloat16 and weight.shape == (VOCAB_SIZE, HIDDEN_SIZE)
        self.impl = os.environ.get("SCREENING_HEAD_IMPL", "triton")
        if self.impl not in ("torch", "triton"):
            raise ValueError(f"SCREENING_HEAD_IMPL must be torch or triton: {self.impl}")
        if self.impl == "triton":
            raise NotImplementedError(
                "Triton 版は未実装。Cauchy-Schwarz 上界では除外できる行が 0 で、"
                "融合しても参照より速くならない（task/qwen/bigmoves/notes_T4.md）。"
            )
        self.weight = weight
        self.d = _load(weight, Path(artifacts_dir), basis)

    def __call__(self, h: torch.Tensor) -> torch.Tensor:
        return self.forward_with_stats(h)[0]

    # ---- 上界・下界 -------------------------------------------------------------
    def _bounds(self, hf: torch.Tensor, hn: torch.Tensor, k: int, rows):
        """ŝ_i（参照 cuBLAS の FP32 蓄積値）の上界 U と下界 L を返す。hf: FP32 [1024]。

        ε の内訳（すべて FP32 演算の最悪誤差、γ_n は加算順序によらない）:
          e_g   : ‖g − Q_kᵀh‖ ≤ γ_1024·√k·qmax·‖h‖            （g の内積誤差、成分ごとに γ_1024·‖q_j‖‖h‖）
          r_up  : ‖h − Q_k g‖ ≤ r_comp(1+2γ_1026) + γ_{k+1}(‖h‖ + √k·qmax·‖g‖)
                  （d = h − Q_k g の成分誤差 ≤ γ_{k+1}(|h_j| + Σ|Q_jl||g_l|)、ノルム計算の相対誤差）
          gn_up : ‖g‖ ≤ gn_comp(1+2γ_{k+1})
          e_dot : |fl(p̂_i·g) − p̂_i·g| ≤ γ_k·pmax·gn_up
          e_ref : |ŝ_i − w_i·h| ≤ γ_1024·wmax·‖h‖（参照も FP32 蓄積。BF16 積は FP32 で厳密）
          第3項 : ‖p_i‖·e_g ≤ ptrue_max·e_g
          丸め  : slack と U/L の加減算の丸め（相対数 u）を 1e-5·(slack + pmax·gn_up) で覆う
        Q の非直交性は T2 の proj_err に含まれている（‖p_i‖·‖I − Q_kᵀQ_k‖₂）。
        """
        d, c = self.d, self.d["const"]
        Qk = d["Q"][:, :k]
        g = hf @ Qk  # [k] FP32
        resid = hf - Qk @ g
        sk = k ** 0.5
        gn_up = g.norm() * (1 + 2 * gamma(k + 1))
        r_up = resid.norm() * (1 + 2 * gamma(1026)) + gamma(k + 1) * (hn + sk * c["qmax"] * gn_up)
        e_g = gamma(1024) * sk * c["qmax"] * hn
        ck = c[k]
        eps = (
            ck["ptrue_max"] * e_g
            + gamma(k) * ck["pmax"] * gn_up
            + gamma(1024) * c["wmax"] * hn
            + 1e-5 * ck["pmax"] * gn_up
            + 1e-6
        )
        P = d["W64"] if k == 64 else d["P"]
        rem, perr = d["rem"][k], d["perr"][k]
        if rows is not None:
            P, rem, perr = P[rows], rem[rows], perr[rows]
        dot = P.float() @ g  # [n] FP32
        slack = (rem * r_up + perr * gn_up) * (1 + 1e-5) + eps
        return dot + slack, dot - slack

    @staticmethod
    def _keep(U: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        # 参照は FP32 で計算してから BF16 に丸め、同点は最小 ID。
        # bf16(ŝ_i) ≥ bf16(τ) となり得るのは ŝ_i ≥ τ − (bf16 の丸め幅) のとき。
        # 丸め幅は ≤ 2^-7·|τ|(1+2^-8) なので δ = 2^-6·|τ| + 1e-6 を余白に取る。
        delta = tau.abs() * 2.0 ** -6 + 1e-6
        return U >= tau - delta

    @torch.inference_mode()
    def forward_with_stats(self, h: torch.Tensor):
        assert h.dtype == torch.bfloat16 and h.dim() == 2 and h.shape[1] == HIDDEN_SIZE
        assert not torch.backends.cuda.matmul.allow_tf32, "TF32 では ε の前提が崩れる"
        ids, logits, s1, s2, idx = [], [], 0, 0, None
        for row in h:
            hf = row.float()
            hn = hf.norm() * (1 + 2 * gamma(1025))
            # 第1段（k=64、全行）
            U1, L1 = self._bounds(hf, hn, 64, None)
            tau1 = L1.max()
            keep1 = self._keep(U1, tau1).nonzero().squeeze(1)  # 昇順
            # 第2段（k=256、通過行のみ）
            U2, L2 = self._bounds(hf, hn, 256, keep1)
            tau2 = torch.maximum(L2.max(), tau1)
            sel = keep1[self._keep(U2, tau2)]
            # 最終段：元の W の行を BF16 入力・FP32 蓄積・BF16 出力で採点
            if len(sel) == VOCAB_SIZE:
                scores = F.linear(row[None], self.weight)[0]  # 参照と同一の呼び出し
            else:
                # 注意：集めた行の F.linear は n ≥ 500 で参照とビット不一致が出る（logs/T4/bitexact.log）。
                # 本 T4 の計測では全行が残るためこの分岐は通らない。
                scores = F.linear(row[None], self.weight[sel])[0]
            j = scores.argmax()  # 最大値の最初の位置 = 最小 ID（sel は昇順）
            ids.append(sel[j])
            logits.append(scores[j])
            s1 += len(keep1)
            s2 += len(sel)
            idx = sel
        stats = {"stage1_survivors": s1, "stage2_survivors": s2, "full_eval_idx": idx}
        return torch.stack(ids), torch.stack(logits), stats
