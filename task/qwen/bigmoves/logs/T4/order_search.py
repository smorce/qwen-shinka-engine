# 参照 F.linear(h, W)（M=1, N=248320, K=1024）の FP32 蓄積順序を推定する。
# 積 w_j·h_j は FP32 で厳密なので、加算の順序だけを変えたエミュレーションと BF16 ビットを比べる。
import sys, itertools, torch
from torch.nn import functional as F
sys.path[:0] = ["task/qwen", "task/qwen/scripts"]
import bench_lm_head as B
cache, _ = B.read_cache(B.CACHE)
model, _ = B.load_model()
W = model.lm_head.weight; del model
H = cache["hidden"].cuda()
g = torch.Generator(device="cuda").manual_seed(0)
K = 1024
Ps, refs, ref32 = [], [], []
for t in range(0, 10000, 200):
    h = H[t:t+1]
    full = F.linear(h, W)[0]
    rows = torch.randperm(len(W), device="cuda", generator=g)[:4096]
    Ps.append(W[rows].float() * h.float())
    refs.append(full[rows])
P = torch.cat(Ps); ref = torch.cat(refs).view(torch.int16)
print("rows", len(P), flush=True)

def tree(a):  # a: [R, T]、半分ずつ足す（shfl_down / xor と同じ木）
    while a.shape[1] > 1:
        h = a.shape[1] // 2
        a = a[:, :h] + a[:, h:]
    return a[:, 0]

def seq(a):  # a: [R, n] を左から順に
    acc = a[:, 0].clone()
    for i in range(1, a.shape[1]):
        acc = acc + a[:, i]
    return acc

def check(name, out):
    bad = (out.bfloat16().view(torch.int16) != ref).sum().item()
    print(f"{name}: mismatches {bad}", flush=True)
    return bad

check("sequential", seq(P))
check("pairwise-tree", tree(P))
res = {}
for T in (32, 64, 128, 256, 512):
    for v in (1, 2, 4, 8):
        if T * v > K: continue
        S = K // (T * v)
        # 要素 j = s*T*v + t*v + e、スレッド t は s→e の順に逐次加算、最後に木
        A = P.view(-1, S, T, v).permute(0, 2, 1, 3).reshape(-1, T, S * v)
        thr = torch.stack([seq(A[:, t]) for t in range(T)], 1) if False else None
        acc = A[:, :, 0].clone()
        for i in range(1, S * v):
            acc = acc + A[:, :, i]
        res[(T, v, "strided")] = check(f"T={T} v={v} strided+tree", tree(acc))
        # 連続チャンク：スレッド t は j = t*(K/T) + i
        A2 = P.view(-1, T, K // T)
        acc = A2[:, :, 0].clone()
        for i in range(1, K // T):
            acc = acc + A2[:, :, i]
        res[(T, v, "chunk")] = check(f"T={T} chunk+tree", tree(acc))
