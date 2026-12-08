# Triton 版の事前確認（全 10000 ステップ）：token・logit ビット一致、生存行数、速度
import sys, torch
from torch.nn import functional as F
sys.path[:0] = ["task/qwen", "task/qwen/scripts"]
import bench_lm_head as B
import screening_head as S
cache, _ = B.read_cache(B.CACHE)
model, _ = B.load_model()
W = model.lm_head.weight; del model
H = cache["hidden"].cuda()
head = S.ScreeningHead(W, "/nonexistent", "Q_hidden")
bad_id = bad_lg = viol = 0; ns = []
for t in range(10000):
    h = H[t:t+1]
    ref = F.linear(h, W)[0]; rid = ref.argmax()
    ids, lg, st = head.forward_with_stats(h)
    bad_id += int(ids[0] != rid); bad_lg += int(lg[0].view(torch.int16) != ref[rid].view(torch.int16))
    viol += int(not (st["full_eval_idx"] == rid).any()); ns.append(st["stage1_survivors"])
ns.sort()
print(f"token mismatches {bad_id}  logit mismatches {bad_lg}  bound violations {viol}  survivors p50 {ns[5000]} p95 {ns[9500]} max {ns[-1]}", flush=True)
for f, name in ((lambda h: F.linear(h, W).argmax(-1), "ref"), (head, "int8")):
    for i in range(100): f(H[i:i+1])
    torch.cuda.synchronize(); ts = []
    for i in range(1000):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record(); f(H[i:i+1]); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
    print(name, "p50 ms", sorted(ts)[500], flush=True)
