"""T5：logs/T5/run{1,2,3} の correct.json / metrics.json と BASELINE.json から SEED_EVAL.json を作る（転記のみ）。"""
import json, statistics, datetime, subprocess
from pathlib import Path
B = Path("task/qwen/bigmoves")
base = json.loads((B / "BASELINE.json").read_text())
runs = []
for i in (1, 2, 3):
    d = B / "logs/T5" / f"run{i}"
    c = json.loads((d / "correct.json").read_text()); m = json.loads((d / "metrics.json").read_text()); p = m["public"]
    runs.append({"run": i, "correct": c["correct"], "error": c["error"], "combined_score": m["combined_score"],
                 "decode_tok_s": p["decode_tok_s"], "token_match_rate": p["token_match_rate"], "ppl_ratio": p["ppl_ratio"],
                 "vram_peak_mib": p["vram_peak_mib"], "results_dir": str(d)})
def verify_run():
    """確認方法（logs/T5/verify.sh）を 1 回実行した結果を verify1.log の最終行から転記する（runs とは別の 3 回）。"""
    import ast
    log = (B / "logs/T5/verify1.log").read_text().splitlines()
    line = next(l for l in log if l.startswith("seed median"))
    parts = line.split(" ", 5)
    return {"log": "task/qwen/bigmoves/logs/T5/verify1.log", "exit": log[-1],
            "median_combined_score": float(parts[2]), "combined_scores": ast.literal_eval(parts[5]),
            "ratio_to_baseline": float(parts[2]) / base["median_tok_per_sec"]}


med = lambda k: statistics.median(r[k] for r in runs)
seed_med = med("combined_score")
out = {
    "program": "task/qwen_bigmoves/initial.py",
    "model_id": base["model_id"], "model_revision": base["model_revision"],
    "runs": runs,
    "median": {k: med(k) for k in ("combined_score", "decode_tok_s", "token_match_rate", "ppl_ratio", "vram_peak_mib")},
    "baseline": {"median_tok_per_sec": base["median_tok_per_sec"], "vram_peak_mib": base["vram_peak_mib"], "source": "task/qwen/bigmoves/BASELINE.json"},
    "ratio_to_baseline": {"decode_tok_s": seed_med / base["median_tok_per_sec"],
                          "vram_peak_mib": med("vram_peak_mib") / base["vram_peak_mib"]},
    "gate": {"all_correct": all(r["correct"] for r in runs),
             "all_token_match_ge_0.98": all(r["token_match_rate"] >= 0.98 for r in runs),
             "all_ppl_ratio_le_1.01": all(r["ppl_ratio"] <= 1.01 for r in runs),
             "median_ge_baseline": seed_med >= base["median_tok_per_sec"]},
    "LM_HEAD_ARTIFACTS_DIR": "unset",
    "verify_run": verify_run(),
    "command": "$PY task/qwen_bigmoves/evaluate.py --program_path task/qwen_bigmoves/initial.py --results_dir task/qwen/bigmoves/logs/T5/run{1,2,3}  (PY=/home/smorce/agent-manager-projects/qwen-shinka-engine/task/qwen/.venv/bin/python; sequential; pre-run nvidia-smi in runN/nvidia_smi_before.log)",
    "generated_by": "task/qwen/bigmoves/logs/T5/make_seed_eval.py",
    "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
}
(B / "SEED_EVAL.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
print(json.dumps({k: out[k] for k in ("median", "ratio_to_baseline", "gate")}, indent=1))
