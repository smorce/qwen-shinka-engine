"""最小 sine 連携の結果 DB（programs.sqlite）に保存された埋め込みを検証し、Shinka の類似度計算と二段階判定を適用する。

shinka/.venv の Python で実行する。結果 DB は一時ディレクトリへコピーしてから開く（元ファイルは変更しない）。

    shinka/.venv/bin/python task/embedding/shinka_db_similarity.py \
        --db <sine 実行の出力先>/results/programs.sqlite \
        --out <新しい出力先>/sine_db_similarity.json  # 提出済みログを上書きしないこと（sine/run.sh は自動で実行する）
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dedup  # noqa: E402

from shinka.database import DatabaseConfig, ProgramDatabase  # noqa: E402
from shinka.embed import EmbeddingClient  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--model", default=dedup.SHINKA_EMBEDDING_MODEL)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    failures: list[str] = []

    with tempfile.TemporaryDirectory() as tmp:
        db_copy = Path(tmp) / "programs.sqlite"
        shutil.copy2(args.db, db_copy)
        conn = sqlite3.connect(db_copy)
        conn.row_factory = sqlite3.Row
        rows = [dict(r) for r in conn.execute(
            "SELECT id, generation, island_idx, parent_id, combined_score, correct, code, embedding "
            "FROM programs ORDER BY generation")]
        conn.close()

        programs = []
        for r in rows:
            emb = json.loads(r["embedding"] or "[]")
            programs.append({**r, "embedding": emb})
            print(f"[db] gen={r['generation']} id={r['id']} island={r['island_idx']} correct={r['correct']} "
                  f"score={r['combined_score']} embedding_dim={len(emb)} l2_norm={float(np.linalg.norm(emb)) if emb else 0.0:.6f}")
            if len(emb) != dedup.EMBEDDING_DIM:
                failures.append(f"gen {r['generation']} embedding dim {len(emb)}")

        # Shinka の新規性判定と同じ DB 側類似度計算（ProgramDatabase.compute_similarity）
        db = ProgramDatabase(DatabaseConfig(db_path=str(db_copy)), embedding_model=args.model)
        client = EmbeddingClient(model_name=args.model)
        results = []
        for child in programs:
            if child["generation"] == 0:
                continue
            parent = next(p for p in programs if p["id"] == child["parent_id"])
            db_scores = db.compute_similarity(child["embedding"], child["island_idx"])
            # 子自身を除いた最大類似度（Shinka の新規性判定は DB 追加前に計算するため自身は含まれない）
            others = [p for p in programs if p["island_idx"] == child["island_idx"] and p["id"] != child["id"]]
            idx, sims = client.get_closest_k_neighbors(child["code"], [p["embedding"] for p in others], top_k=len(others))
            re_emb, _ = client.get_embedding(child["code"])
            stored_vs_fresh = dedup.cosine(re_emb, child["embedding"])
            pc = dedup.cosine(child["embedding"], parent["embedding"])
            reason = dedup.judge(parent["code"], child["code"], pc)
            row = {
                "child_id": child["id"], "parent_id": parent["id"], "child_generation": child["generation"],
                "db_compute_similarity_all_in_island": db_scores,
                "get_closest_k_neighbors": [{"id": others[i]["id"], "cosine": float(s)} for i, s in zip(idx, sims)],
                "parent_child_cosine": pc,
                "stored_vs_fresh_embedding_cosine": stored_vs_fresh,
                "shinka_builtin_rejects_at_0_99": pc > 0.99,
                "shinka_builtin_rejects_at_configured_1_0": pc > 1.0,
                "two_stage_reason": reason,
                "two_stage_candidate": dedup.is_candidate(reason),
            }
            results.append(row)
            print(f"[sim] child gen={child['generation']} vs parent gen={parent['generation']}: "
                  f"cosine={pc:.5f} db.compute_similarity={['%.5f' % s for s in db_scores]} "
                  f"get_closest_k_neighbors={['%.5f' % s for s in sims]} stored_vs_fresh={stored_vs_fresh:.6f} "
                  f"two_stage={reason}")
            if abs(stored_vs_fresh - 1.0) > 1e-4:
                failures.append("stored embedding differs from fresh embedding")
            if not sims or abs(float(sims[0]) - pc) > 1e-4:
                failures.append("get_closest_k_neighbors disagrees with direct cosine")

    if not results:
        failures.append("no evolved program in DB")
    out = {"db": args.db, "model": args.model, "low_threshold": dedup.LOW_THRESHOLD,
           "programs": [{k: v for k, v in p.items() if k not in ("code", "embedding")} | {"embedding_dim": len(p["embedding"])}
                        for p in programs],
           "pairs": results, "failures": failures}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("RESULT:", "OK" if not failures else f"FAILED {failures}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
