"""T5 診断：同一プロセスでベースライン decode とシード decode を交互に回し、64 トークン生成の時間を比べる（ID 一致も確認）。"""
import importlib.util, json, sys, time, statistics
import torch
def load(p, name):
    spec = importlib.util.spec_from_file_location(name, p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
base = load("task/qwen/initial.py", "base"); seed = load(sys.argv[1], "seed")
model, tok = base.load_model_and_tokenizer()
hold = json.load(open("task/qwen/prompts_holdout.json"))
inputs = [tok(p["text"], return_tensors="pt").input_ids.cuda() for p in hold["prompts"]]
N = hold["max_new_tokens"]
tb, ts = [], []
for it in range(int(sys.argv[2]) if len(sys.argv) > 2 else 5):
    for name, fn, acc in (("base", base.decode_greedy, tb), ("seed", seed.decode_greedy, ts)):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        outs = [fn(model, x.clone(), N) for x in inputs]
        torch.cuda.synchronize(); acc.append(time.perf_counter() - t0)
        if name == "base": ref = outs
        else: assert all(torch.equal(a, b) for a, b in zip(ref, outs)), "ID 不一致"
tok_n = N * len(inputs)
mb, ms = statistics.median(tb[1:]), statistics.median(ts[1:])
print(f"base median {tok_n/mb:.3f} tok/s, seed median {tok_n/ms:.3f} tok/s, seed/base {mb/ms:.4f}")
print("base runs", [round(tok_n/x, 2) for x in tb]); print("seed runs", [round(tok_n/x, 2) for x in ts])
