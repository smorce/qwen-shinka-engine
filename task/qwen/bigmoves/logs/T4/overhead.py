# 各段のホスト側起動コストと GPU 時間の内訳
import sys, time, torch, triton
sys.path[:0] = ["task/qwen", "task/qwen/scripts"]
import screening_head as S
W = (torch.randn(248320, 1024, device="cuda") * 0.02).bfloat16()
head = S.ScreeningHead(W, "/x", "Q_hidden"); d = head.q8
h = (torch.randn(1, 1024, device="cuda") * 4).bfloat16(); row = h[0]
ids = torch.empty(1, dtype=torch.int64, device="cuda"); lg = torch.empty(1, dtype=torch.bfloat16, device="cuda")
steps = {
 "coarse": lambda: S._coarse_kernel[(d["nblk"],)](d["q8"], d["scale"], d["b"], row, d["U"], d["bmax"], d["cnt"], 248320, d["hn_up"], K=1024, BLOCK_N=S.BLOCK_N1, BLOCK_K=S.BLOCK_K1, num_warps=4),
 "compact": lambda: S._compact_kernel[(triton.cdiv(248320, S.BLOCK_N2),)](d["U"], d["bmax"], d["nblk"], d["idx"], d["cnt"], 248320, CAP=S.CAP, NB=triton.next_power_of_2(d["nblk"]), BLOCK=S.BLOCK_N2, num_warps=8),
 "gather": lambda: S._gather_kernel[(S.CAP,)](W, d["idx"], d["cnt"], d["Wg"], d["gidx"], K=1024, CAP=S.CAP),
 "lt": lambda: head.lt(d["Wg"], row, d["o"]),
 "select": lambda: S._select_kernel[(1,)](d["o"], d["gidx"], ids, lg, 248320, CAP=S.CAP),
 "item": lambda: d["cnt"].item(),
 "call": lambda: head(h),
}
for name, f in steps.items():
    for _ in range(50): f()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(500): f()
    cpu = (time.perf_counter() - t0) / 500 * 1e6
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(200): f()
    e.record(); torch.cuda.synchronize()
    print(f"{name:8s} host {cpu:7.1f} us/call   stream {s.elapsed_time(e)/200*1000:7.1f} us/call", flush=True)
