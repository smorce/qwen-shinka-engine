# テンソルコア（mma）の蓄積順序の仮説を、Triton tl.dot で再現して参照 F.linear と比べる
import sys, torch, triton, triton.language as tl
from torch.nn import functional as F
sys.path[:0] = ["task/qwen", "task/qwen/scripts"]
import bench_lm_head as B
cache, _ = B.read_cache(B.CACHE)
model, _ = B.load_model()
W = model.lm_head.weight; del model
H = cache["hidden"].cuda()

@triton.jit
def k_dot(h_ptr, w_ptr, out_ptr, N, KS: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
          SPLIT: tl.constexpr, WT: tl.constexpr):
    # out[s, n] = 第 s 分割（K/SPLIT）の部分和、mma の連鎖で計算
    pid = tl.program_id(0); s = tl.program_id(1)
    rn = pid * BN + tl.arange(0, BN)
    rm = tl.arange(0, 16)
    acc = tl.zeros((16, BN), dtype=tl.float32) if WT == 0 else tl.zeros((BN, 16), dtype=tl.float32)
    for k0 in range(s * KS, (s + 1) * KS, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(h_ptr + rm[:, None] * K + rk[None, :], mask=rm[:, None] < 1, other=0.0)  # [16, BK]
        b = tl.load(w_ptr + rn[None, :].to(tl.int64) * K + rk[:, None], mask=rn[None, :] < N, other=0.0)  # [BK, BN]
        if WT == 0:
            acc = tl.dot(a, b, acc)
        else:
            acc = tl.dot(tl.trans(b), tl.trans(a), acc)
    if WT == 0:
        row = tl.sum(tl.where(rm[:, None] == 0, acc, 0.0), axis=0)
    else:
        row = tl.sum(tl.where(rm[None, :] == 0, acc, 0.0), axis=1)
    tl.store(out_ptr + s * N + rn, row, mask=rn < N)

g = torch.Generator(device="cuda").manual_seed(0)
steps = list(range(0, 10000, 250))
refs = [F.linear(H[t:t+1], W)[0].view(torch.int16) for t in steps]
for WT in (0, 1):
    for SPLIT in (1, 2, 4, 8, 16):
        for BK in (16, 32, 64):
            KS = 1024 // SPLIT
            if BK > KS: continue
            bad_seq = bad_tree = 0
            for t, ref in zip(steps, refs):
                out = torch.empty(SPLIT, len(W), device="cuda")
                k_dot[(triton.cdiv(len(W), 64), SPLIT)](H[t:t+1], W, out, len(W), KS=KS, K=1024, BN=64, BK=BK, SPLIT=SPLIT, WT=WT)
                seq = out[0].clone()
                for s in range(1, SPLIT): seq = seq + out[s]
                tr = out
                while tr.shape[0] > 1: tr = tr[: tr.shape[0] // 2] + tr[tr.shape[0] // 2:]
                bad_seq += (seq.bfloat16().view(torch.int16) != ref).sum().item()
                bad_tree += (tr[0].bfloat16().view(torch.int16) != ref).sum().item()
            print(f"WT={WT} SPLIT={SPLIT} BK={BK}: seq {bad_seq}  tree {bad_tree}  (rows {len(steps)*len(W)})", flush=True)
