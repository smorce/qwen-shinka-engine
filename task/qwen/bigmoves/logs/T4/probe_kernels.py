# 参照 F.linear と、集めた行の F.linear・INT8 経路が使う CUDA カーネルを調べる
import torch
from torch.nn import functional as F
from torch.profiler import profile, ProfilerActivity
W = torch.randn(248320, 1024, device="cuda", dtype=torch.bfloat16) * 0.02
h = torch.randn(1, 1024, device="cuda", dtype=torch.bfloat16)
for n in (248320, 64, 1, 16):
    Wg = W[:n].contiguous()
    F.linear(h, Wg); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        F.linear(h, Wg); torch.cuda.synchronize()
    print(n, [e.name for e in p.events() if e.device_type.name == "CUDA"])
