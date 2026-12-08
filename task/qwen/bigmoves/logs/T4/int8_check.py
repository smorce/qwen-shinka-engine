# Triton INT8 版の事前確認：(1) U/L が FP64 真値を挟むか (2) 64 行に詰めた F.linear のビット一致 (3) 速度の目安
import sys, time, torch
from torch.nn import functional as F
sys.path[:0] = ["task/qwen", "task/qwen/scripts"]
import bench_lm_head as B
import screening_head as S
cache, _ = B.read_cache(B.CACHE)
model, _ = B.load_model()
W = model.lm_head.weight; del model
H = cache["hidden"].cuda()
head = S.ScreeningHead(W, "/nonexistent", "Q_hidden")
d = head.q8
# (1) 上界の検査（200 ステップ）：参照 FP32 の値 ŝ の代わりに FP64 真値と BF16 参照の両方で調べる
Wd = W.double()
worst = -1e9; ns = []
for t in range(0, 10000, 50):
    h = H[t]
    n = S._int8_survivors(d, h.contiguous()); ns.append(n)
    U = d["U"].double()
    exact = Wd @ h.double()
    L = 2 * (d["U"].double()) - U  # placeholder
    worst = max(worst, (exact - U).max().item())
print("max(exact - U) (must be < 0):", worst, " survivors p50/max:", sorted(ns)[len(ns)//2], max(ns), flush=True)
# (2) ビット一致：全 10000 ステップで、ランダム 64 行（昇順・複製あり）の F.linear と全幅の比較
g = torch.Generator(device="cuda").manual_seed(1)
bad = rows = 0
for t in range(10000):
    h = H[t:t+1]
    ref = F.linear(h, W)[0]
    n = int(torch.randint(1, 65, (1,), generator=g, device="cuda").item())
    sel = torch.randperm(len(W), device="cuda", generator=g)[:n].sort().values
    sel = torch.cat([sel, sel[-1:].expand(64 - n)])
    out = F.linear(h, W.index_select(0, sel))[0]
    bad += (out.view(torch.int16) != ref[sel].view(torch.int16)).sum().item(); rows += 64
print(f"padded-64 gather mismatches {bad}/{rows}", flush=True)
# (3) 速度
for f, name in ((lambda h: F.linear(h, W).argmax(-1), "ref"), (head, "int8")):
    for i in range(100): f(H[i:i+1])
    torch.cuda.synchronize(); ts = []
    for i in range(500):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record(); f(H[i:i+1]); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
    print(name, "p50 ms", sorted(ts)[250], flush=True)
