"""T5 診断：model.model の 1 デコードステップ中のホスト同期箇所と CPU プロファイル上位。"""
import importlib.util, sys, warnings, traceback, collections
import torch
spec = importlib.util.spec_from_file_location("seed", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
model, tok = m.load_model_and_tokenizer()
ids = tok("The quick brown fox " * 40, return_tensors="pt").input_ids.cuda()
with torch.inference_mode():
    out = model.model(input_ids=ids, use_cache=True); pkv = out.past_key_values
    cur = ids[:, -1:]
    model.model(input_ids=cur, past_key_values=pkv, use_cache=True)
    torch.cuda.set_sync_debug_mode("warn")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        model.model(input_ids=cur, past_key_values=pkv, use_cache=True)
    torch.cuda.set_sync_debug_mode(0)
    print("sync warnings:", len(w))
    for x in w[:10]:
        print(" ", x.filename, x.lineno, str(x.message)[:120])
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        for _ in range(5):
            model.model(input_ids=cur, past_key_values=pkv, use_cache=True)
    print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=25))
