# 代替案(c)の見積もり：行ごと対称 INT8 量子化 W で粗採点し、|Δw_i|·|h| の CS 上界で除外できる行の割合
import sys, torch
sys.path[:0] = ["task/qwen", "task/qwen/scripts"]
import bench_lm_head as B
cache, _ = B.read_cache(B.CACHE)
model, _ = B.load_model()
W = model.lm_head.weight.float(); del model
H = cache["hidden"].cuda()[::50].float()
L = H @ W.T
hn = H.norm(dim=1, keepdim=True)
for bits in (8, 4):
    qmax = 2 ** (bits - 1) - 1
    s = W.abs().amax(1, keepdim=True) / qmax
    Wq = (W / s).round().clamp(-qmax, qmax) * s
    dn = (W - Wq).norm(dim=1)[None]
    C = H @ Wq.T
    slack = dn * hn * 1.001 + 1e-3 + 0.01 * C.abs().amax(1, keepdim=True)  # 粗い余白（FP32 誤差・BF16 丸め）
    tau = (C - slack).max(1, keepdim=True).values
    surv = ((C + slack) >= tau).float().sum(1) / W.shape[0]
    viol = ((L.argmax(1)[:, None] == torch.arange(W.shape[0], device='cuda')[None]) & ((C + slack) < tau)).sum().item()
    q = torch.tensor([.5, .95, 1.0], device='cuda')
    print(f"INT{bits}: slack med {slack.median().item():.3f}  survivor rate p50/p95/max {[round(x,6) for x in surv.quantile(q).tolist()]}  violations {viol}", flush=True)
