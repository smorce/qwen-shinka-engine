# 第1段 INT8 カーネルの構成別の所要時間（ms、中央値）
import sys, torch, triton
sys.path[:0] = ["task/qwen", "task/qwen/scripts"]
import screening_head as S
from torch.nn import functional as F
W = (torch.randn(248320, 1024, device="cuda") * 0.02).bfloat16()
h = torch.randn(1024, device="cuda").bfloat16() * 4
d = S._load_int8(W)
def bench(f, n=300):
    for _ in range(30): f()
    torch.cuda.synchronize(); ts = []
    for _ in range(n):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True); s.record(); f(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
    return sorted(ts)[n // 2]
print("ref F.linear", bench(lambda: F.linear(h[None], W)))
print("torch int8 read (sum)", bench(lambda: d["q8"].view(torch.int64).sum()))
for BN in (8, 16, 32, 64):
    for BK in (128, 256, 512, 1024):
        for nw in (2, 4, 8):
            if BN * BK > 65536: continue
            nblk = triton.cdiv(248320, BN)
            bmax = torch.empty(nblk, device="cuda")
            f = lambda: S._coarse_kernel[(nblk,)](d["q8"], d["scale"], d["b"], h, d["U"], bmax, d["cnt"], 248320, d["hn_up"], K=1024, BLOCK_N=BN, BLOCK_K=BK, num_warps=nw)
            try:
                print(f"BN={BN} BK={BK} nw={nw}: {bench(f):.4f}", flush=True)
            except Exception as ex:
                print(f"BN={BN} BK={BK} nw={nw}: fail {type(ex).__name__}", flush=True)
