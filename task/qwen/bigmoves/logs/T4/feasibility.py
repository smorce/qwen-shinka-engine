# 上界の効きを見積もる探索用スクリプト（T4 の作業ログ用）
import sys, torch
from pathlib import Path
sys.path[:0] = ["task/qwen", "task/qwen/scripts"]
import bench_lm_head as B
cache, _ = B.read_cache(B.CACHE)
model, _ = B.load_model()
W = model.lm_head.weight
del model
art = Path(B.ARTIFACTS) / "lm_head_basis" / B.MODEL_REVISION
H = cache["hidden"].cuda()[::20]
Wf = W.float()
wn = Wf.norm(dim=1)
print("hnorm", H.float().norm(dim=1).quantile(torch.tensor([0.05,.5,.95],device='cuda')).tolist())
print("wnorm max/mean", wn.max().item(), wn.mean().item())
for basis in B.BASES:
    Q = torch.load(art/f"{basis}.pt").cuda()
    P = torch.cat([torch.load(art/basis/"W64.pt"), torch.load(art/basis/"W64_256.pt")],1).cuda().float()
    rem = {k: torch.load(art/basis/f"rem_norm_{k}.pt").cuda() for k in (64,256)}
    pe = {k: torch.load(art/basis/f"proj_err_{k}.pt").cuda() for k in (64,256)}
    s1, s2 = [], []
    for h in H.split(1):
        hf = h.float()[0]
        logits = (Wf @ hf)
        res = {}
        for k in (64,256):
            g = Q[:, :k].T @ hf
            r = (hf - Q[:, :k] @ g).norm()
            c = P[:, :k] @ g
            slack = rem[k]*r + pe[k]*g.norm() + 1e-3*hf.norm()*wn.max()
            res[k] = (c+slack, c-slack)
        U1, L1 = res[64]
        keep1 = U1 >= L1.max() - 0.01*L1.max().abs()
        U2, L2 = res[256]
        tau2 = L2[keep1].max()
        keep2 = keep1 & (U2 >= tau2 - 0.01*tau2.abs())
        assert keep2[logits.argmax()]
        s1.append(keep1.sum().item()); s2.append(keep2.sum().item())
    s1 = torch.tensor(s1, dtype=torch.float)/248320; s2 = torch.tensor(s2, dtype=torch.float)/248320
    print(basis, "stage1 p50/p95", s1.quantile(.5).item(), s1.quantile(.95).item(), "stage2 p50/p95", s2.quantile(.5).item(), s2.quantile(.95).item(), flush=True)
