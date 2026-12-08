"""Build task/qwen/bigmoves/BASELINE.json from run{1,2,3}/metrics.json (run from repo root)."""
import datetime, json, os, statistics, sys
sys.path.insert(0, "task/qwen")
import initial, torch, transformers

LOG = "task/qwen/bigmoves/logs/T1"
runs = []
for i in (1, 2, 3):
    d = f"{LOG}/run{i}"
    c = json.load(open(f"{d}/correct.json"))
    p = json.load(open(f"{d}/metrics.json"))["public"]
    runs.append({"run": i, "correct": c["correct"], "decode_tok_s": p["decode_tok_s"],
                 "vram_peak_mib": p["vram_peak_mib"], "token_match_rate": p["token_match_rate"],
                 "ppl_ratio": p["ppl_ratio"], "results_dir": d})
mtime = max(os.path.getmtime(f"{r['results_dir']}/metrics.json") for r in runs)
out = {
    "model_id": initial.MODEL_ID if hasattr(initial, "MODEL_ID") else "Qwen/Qwen3.5-0.8B",
    "model_revision": initial.MODEL_REVISION,
    "runs": runs,
    "median_tok_per_sec": statistics.median(r["decode_tok_s"] for r in runs),
    "vram_peak_mib": max(r["vram_peak_mib"] for r in runs),
    "gpu": torch.cuda.get_device_name(),
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "command": "$PY task/qwen/evaluate.py --program_path task/qwen/initial.py --results_dir task/qwen/bigmoves/logs/T1/run{1,2,3}  (PY=" + sys.executable + "; run sequentially from worktree root via logs/T1/run_one.sh, output tee'd to runN/run.log)",
    "measured_at": datetime.datetime.fromtimestamp(mtime).astimezone().isoformat(timespec="seconds"),
}
json.dump(out, open("task/qwen/bigmoves/BASELINE.json", "w"), indent=2, ensure_ascii=False)
open("task/qwen/bigmoves/BASELINE.json", "a").write("\n")
print(json.dumps(out, indent=2))
