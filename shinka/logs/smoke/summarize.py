"""Summarize a smoke run's programs.sqlite into JSON (read-only).

Usage: python logs/smoke/summarize.py logs/smoke/<agent>/results
"""
import json
import sqlite3
import sys
from pathlib import Path

results = Path(sys.argv[1])
con = sqlite3.connect(f"file:{results / 'programs.sqlite'}?mode=ro", uri=True)
rows = con.execute(
    "select id, generation, parent_id, correct, combined_score, public_metrics, "
    "embedding, metadata from programs order by generation"
).fetchall()
programs = []
for pid, gen, parent, correct, score, public, emb, meta in rows:
    meta = json.loads(meta or "{}")
    programs.append(
        {
            "id": pid,
            "generation": gen,
            "parent_id": parent,
            "correct": bool(correct),
            "combined_score": score,
            "public_metrics": json.loads(public or "{}"),
            "embedding_len": len(json.loads(emb)) if emb else 0,
            "patch_type": meta.get("patch_type"),
            "patch_name": meta.get("patch_name"),
            "model_name": meta.get("model_name"),
            "api_costs": meta.get("api_costs"),
        }
    )
evolved = [p for p in programs if p["generation"] > 0]
valid = [p for p in evolved if p["correct"] and p["combined_score"] is not None]
summary = {
    "results_dir": str(results),
    "total_programs": len(programs),
    "evolved_programs": len(evolved),
    "valid_mutations": len(valid),
    "best_valid_mutation_score": max((p["combined_score"] for p in valid), default=None),
    "seed_score": next((p["combined_score"] for p in programs if p["generation"] == 0), None),
    "programs": programs,
}
print(json.dumps(summary, indent=2, ensure_ascii=False))
