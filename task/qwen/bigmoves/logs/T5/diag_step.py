"""T5 診断：1 ステップの内訳（model.model 本体、選別 head、参照 head）の CPU 時間と同期込み時間を測る。"""
import importlib.util, sys, time
from pathlib import Path
import torch
spec = importlib.util.spec_from_file_location("seed", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
model, tok = m.load_model_and_tokenizer()
ids = tok("The quick brown fox " * 40, return_tensors="pt").input_ids.cuda()
W = model.lm_head.weight
d = m._get_head(W)
with torch.inference_mode():
    out = model.model(input_ids=ids, use_cache=True); pkv = out.past_key_values
    h = out.last_hidden_state[:, -1, :]
    cur = ids[:, -1:]
    def t(name, fn, n=200):
        for _ in range(10): fn()
        torch.cuda.synchronize(); c0 = time.perf_counter()
        for _ in range(n): fn()
        c1 = time.perf_counter(); torch.cuda.synchronize(); c2 = time.perf_counter()
        print(f"{name}: cpu_enqueue {1e3*(c1-c0)/n:.3f} ms/it, wall {1e3*(c2-c0)/n:.3f} ms/it")
    t("screen(async)", lambda: m._screen_argmax(d, W, h, False))
    t("screen(sync)", lambda: m._screen_argmax(d, W, h, True))
    t("ref linear+argmax", lambda: torch.nn.functional.linear(h, W).argmax(-1))
    import copy
    def fwd_base():
        o = model.model(input_ids=cur, past_key_values=pkv, use_cache=True)
    t("model.model step (cache grows)", fwd_base, n=50)
    def fwd_full():
        o = model(input_ids=cur, past_key_values=pkv, use_cache=True, logits_to_keep=1)
    t("model(...logits_to_keep=1) step", fwd_full, n=50)
