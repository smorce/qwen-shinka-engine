# 行を集めて F.linear したときに参照（全幅 F.linear）と BF16 でビット一致するかを調べる
import sys, torch
from torch.nn import functional as F
sys.path[:0] = ["task/qwen", "task/qwen/scripts"]
import bench_lm_head as B
cache, _ = B.read_cache(B.CACHE)
model, _ = B.load_model()
W = model.lm_head.weight
del model
H = cache["hidden"].cuda()
g = torch.Generator(device="cuda").manual_seed(0)
for n in (1, 7, 64, 500, 4096, 12416, 50000):
    bad = rows = 0
    for t in range(0, 10000, 100):
        h = H[t:t+1]
        ref = F.linear(h, W)[0]
        idx = torch.randperm(len(W), device="cuda", generator=g)[:n].sort().values
        for name, out in (("gather", F.linear(h, W[idx])[0]),):
            bad += (out.view(torch.int16) != ref[idx].view(torch.int16)).sum().item(); rows += n
    print(f"n={n} gathered F.linear mismatched rows {bad}/{rows}", flush=True)
