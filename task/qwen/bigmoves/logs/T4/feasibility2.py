# 上界が効かない原因の内訳（r_k/‖h‖、首位 logit、slack の大きさ）
import sys, torch
from pathlib import Path
sys.path[:0] = ["task/qwen", "task/qwen/scripts"]
import bench_lm_head as B
cache, _ = B.read_cache(B.CACHE)
model, _ = B.load_model()
W = model.lm_head.weight
del model
art = Path(B.ARTIFACTS) / "lm_head_basis" / B.MODEL_REVISION
H = cache["hidden"].cuda()[::50].float()
Wf = W.float()
q = torch.tensor([0.05,.5,.95],device='cuda')
L = H @ Wf.T
top = L.max(1).values
print("top1 logit q", top.quantile(q).tolist())
print("logit std per step median", L.std(1).median().item(), "mean", L.mean(1).median().item())
print("rank-1000 logit gap median", (top - L.topk(1000,dim=1).values[:,-1]).median().item())
print("rank-12416 gap median", (top - L.topk(12416,dim=1).values[:,-1]).median().item())
for basis in B.BASES:
    Q = torch.load(art/f"{basis}.pt").cuda()
    for k in (64,256):
        G = H @ Q[:, :k]
        R = (H - G @ Q[:, :k].T).norm(dim=1) / H.norm(dim=1)
        rem = torch.load(art/basis/f"rem_norm_{k}.pt").cuda()
        P = torch.cat([torch.load(art/basis/"W64.pt"), torch.load(art/basis/"W64_256.pt")],1).cuda().float()[:, :k]
        C = G @ P.T
        err = (L - C).abs()
        slack = rem[None] * (H - G @ Q[:, :k].T).norm(dim=1)[:, None]
        print(basis, k, "r/|h| q", [round(x,3) for x in R.quantile(q).tolist()], "rem med", rem.median().item(),
              "slack med", slack.median().item(), "actual |err| med", err.median().item(), "max err/slack", (err/slack).max().item(), flush=True)
