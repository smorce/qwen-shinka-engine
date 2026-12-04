"""Shinka の SQLite と各 CLI の記録から煙試験の結果を集計する。"""

from contextlib import closing
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
from tempfile import NamedTemporaryFile


def read_events(path):
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        if line.startswith("{"):
            yield json.loads(line)


def update_smoke_report(task, out, report):
    document = task / "SMOKE_EVOLUTION.md"
    title, _, history = document.read_text().partition("\n")
    heading = "## 合格した再実行\n"
    end = "<!-- 合格した再実行の記録ここまで -->"
    if history.lstrip().startswith(heading):
        history = history.split(end, 1)[1]
    run = out.relative_to(task)
    lines = [
        title, "", heading.rstrip(), "",
        f"同じ実行で世代 0〜4 を採点し、Shinka の終了コードは `{report['shinka_exit']}`。",
        f"[集計]({run}/summary.json)・[SQLite]({run}/shinka/programs.sqlite)・"
        f"[設定]({run}/config.yaml)・[実行ログ]({run}/run.log)・[キーの unset 記録]({run}/environment.log)",
        "", "スコアはデコード速度の中央値（tok/s）。", "",
        "| 世代 | 系統 | correct | スコア | 証跡 |",
        "|---:|---|---|---:|---|",
    ]
    for program in report["programs"]:
        generation = program["generation"]
        model = f"`{program['model']}`" if generation else "初期プログラム"
        correct = str(program["correct"]).lower()
        score = program["combined_score"]
        evidence = f"[評価]({run}/shinka/gen_{generation}/results/correct.json)"
        lines.append(f"| {generation} | {model} | {correct} | {score} | {evidence} |")
    lines.append("")
    for model, count in report["correct_mutations"].items():
        lines.append(f"- `{model}` の有効変異は {count} 件。")
    lines.extend([
        "", f"Codex の実モデルは `gpt-6.2-sol`。 [モデル記録]({run}/codex_turn_contexts.json)",
        "", end, "", history.lstrip(),
    ])
    # 中断されても報告書が途中までの内容で上書きされないようにする。
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=task, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write("\n".join(lines))
    try:
        temporary.chmod(document.stat().st_mode & 0o777)
        temporary.replace(document)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    out, root = (Path(arg) for arg in sys.argv[1:])
    sys.path.insert(0, str(root / "task/embedding"))
    import dedup

    models = ("headless/codex@gpt-6.2-sol", "headless/claude", "headless/antigravity")
    counts = dict.fromkeys(models, 0)
    failures = []
    if dedup.LOW_THRESHOLD != 0.7880:
        failures.append("Unexpected novelty threshold.")

    codex_events = list(read_events(out / "codex.jsonl"))
    # 枠切れなどの失敗行は、CLI が出した JSON を加工せず保存する。
    if codex_events:
        failures_path = out / "codex_turn_failed.jsonl"
        with failures_path.open("w") as stream:
            for line in (out / "codex.jsonl").read_text().splitlines():
                if line.startswith("{") and json.loads(line).get("type") == "turn.failed":
                    print(line, file=stream)
        if not failures_path.stat().st_size:
            failures_path.unlink()
    codex_home = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
    observed_models = {}
    turn_contexts = []
    codex_rate_limits = []
    for event in codex_events:
        thread = event.get("thread_id", "")
        if event.get("type") != "thread.started" or not re.fullmatch(r"[0-9a-f-]{36}", thread):
            continue
        observed_models[thread] = []
        for directory in ("sessions", "archived_sessions"):
            for path in (codex_home / directory).rglob(f"*{thread}.jsonl"):
                for entry in read_events(path):
                    payload = entry.get("payload") or {}
                    if entry.get("type") == "turn_context" and payload.get("model"):
                        turn_contexts.append({
                            "thread_id": thread, "source": str(path.relative_to(codex_home)),
                            "timestamp": entry.get("timestamp"), "type": entry["type"],
                            "model": payload["model"],
                        })
                        observed_models[thread].append(payload["model"])
                    if payload.get("type") == "token_count" and payload.get("rate_limits"):
                        limits = payload["rate_limits"]
                        codex_rate_limits.append({
                            "thread_id": thread, "plan": limits.get("plan_type"),
                            "credits": limits.get("credits"),
                        })
        observed_models[thread] = sorted(set(observed_models[thread]))
    if turn_contexts:
        (out / "codex_turn_contexts.json").write_text(json.dumps(turn_contexts, indent=2) + "\n")
    if not observed_models or any(names != ["gpt-6.2-sol"] for names in observed_models.values()):
        failures.append("Could not confirm gpt-6.2-sol for every recorded Codex invocation.")

    claude_events = list(read_events(out / "claude.jsonl"))
    claude_sources = [
        event.get("apiKeySource") for event in claude_events
        if event.get("type") == "system" and event.get("subtype") == "init"
    ]
    if not claude_sources or any(source != "none" for source in claude_sources):
        failures.append("Claude stream did not confirm subscription-only authentication.")

    database = out / "shinka/programs.sqlite"
    failed_proposals = []
    try:
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            rows = list(db.execute(
                "SELECT id, generation, parent_id, correct, combined_score, metadata, code, embedding "
                "FROM programs ORDER BY generation, id"
            ))
            for row in db.execute(
                "SELECT generation, details FROM attempt_log "
                "WHERE stage = 'proposal' AND status = 'failed' ORDER BY generation, id"
            ):
                details = json.loads(row["details"] or "{}")
                if details.get("node_kind") != "failed_proposal" or not details.get("failure_json_path"):
                    continue
                generation = row["generation"]
                gen_dir = out / "shinka" / f"gen_{generation}"
                quota_messages = [
                    {"file": str(path.relative_to(out)), "message": path.read_text()}
                    for path in sorted(gen_dir.glob("attempts/**/llm_response.txt"))
                    if "quota reached" in path.read_text().lower()
                ]
                failed_proposals.append({
                    "generation": generation, "model": details.get("model_name"),
                    "correct": None, "combined_score": None,
                    "reason": details.get("failure_reason"), "quota_messages": quota_messages,
                })
    except sqlite3.Error as error:
        failures.append(str(error))
        rows = []
    if sorted({row["generation"] for row in rows}) != list(range(5)):
        failures.append("Expected evaluated programs for all generations 0 through 4.")

    programs = []
    by_id = {row["id"]: row for row in rows}
    for row in rows:
        generation = row["generation"]
        model = json.loads(row["metadata"] or "{}").get("model_name")
        correct = bool(row["correct"])
        entry = {
            "id": row["id"], "generation": generation, "model": model,
            "correct": correct, "combined_score": row["combined_score"],
        }
        programs.append(entry)
        if generation == 0:
            if not correct:
                failures.append("The initial program did not pass evaluation.")
            continue
        parent = by_id.get(row["parent_id"])
        if not parent:
            failures.append(f"Generation {generation} has no saved parent.")
            continue
        if model in counts and correct and row["code"] != parent["code"]:
            counts[model] += 1
        vectors = [json.loads(program["embedding"] or "[]") for program in (parent, row)]
        if any(len(vector) != dedup.EMBEDDING_DIM for vector in vectors):
            failures.append(f"Missing CodeRankEmbed vector for generation {generation} or its parent.")
            continue
        similarity = dedup.cosine(*vectors)
        reason = dedup.judge(parent["code"], row["code"], similarity, dedup.LOW_THRESHOLD)
        entry["novelty_review"] = {
            "parent_generation": parent["generation"], "cosine": similarity,
            "reason": reason, "candidate": dedup.is_candidate(reason),
        }

    for model, count in counts.items():
        if not count:
            failures.append(f"No correct mutation for {model}.")
    shinka_exit = int((out / "SHINKA_EXIT").read_text())
    report = {
        "shinka_exit": shinka_exit, "programs": programs, "failed_proposals": failed_proposals,
        "correct_mutations": counts,
        "novelty_threshold": dedup.LOW_THRESHOLD, "codex_turn_context_models": observed_models,
        "codex_rate_limits": codex_rate_limits, "claude_api_key_sources": claude_sources,
        "claude_rate_limits": [
            event.get("rate_limit_info") for event in claude_events if event.get("type") == "rate_limit_event"
        ],
        "failures": failures,
    }
    summary = json.dumps(report, ensure_ascii=False, indent=2)
    (out / "summary.json").write_text(summary + "\n")
    print(summary)
    if failures or shinka_exit != 0:
        return 1
    task = root / "task/qwen"
    attempt = task / "results/attempt_1"
    if out == attempt or out.parent == attempt / "reruns":
        update_smoke_report(task, out, report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
