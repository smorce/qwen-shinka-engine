"""claude_tee.sh が記録した stream-json から認証方式と課金関連の値を抜き出して検証する。

使い方: python3 -I check_claude_stream.py <claude_stream.jsonl> <auth_status.json> <out.json>
合格条件: claude -p 呼び出しが 1 回以上あり（init イベント数と一致）、全 init イベントの apiKeySource が "none"（API キー不使用）、
auth status が authMethod=claude.ai / apiProvider=firstParty / subscriptionType 非空、全 result が is_error=false。
"""
import json
import sys

stream_path, auth_path, out_path = sys.argv[1:4]
calls, inits, results = [], [], []
for line in open(stream_path, encoding="utf-8"):
    line = line.strip()
    if not line.startswith("{"):
        continue
    ev = json.loads(line)
    if "_wrapper" in ev:
        calls.append({"time": ev["time"], "argv": ev["argv"]})
    elif ev.get("type") == "system" and ev.get("subtype") == "init":
        inits.append({k: ev.get(k) for k in ("apiKeySource", "model", "claude_code_version", "permissionMode")})
    elif ev.get("type") == "result":
        results.append({k: ev.get(k) for k in ("subtype", "is_error", "num_turns", "duration_ms", "total_cost_usd")})
auth = json.load(open(auth_path, encoding="utf-8"))
checks = {
    "prompt_calls>=1": any("-p" in c["argv"] for c in calls),
    # headless は起動確認で `claude --version` も呼ぶ（stream 出力なし）。推論呼び出し（-p）とだけ対応させる。
    "init_events==prompt_calls": len(inits) == sum("-p" in c["argv"] for c in calls),
    "all_apiKeySource_none": bool(inits) and all(i["apiKeySource"] == "none" for i in inits),
    "auth_loggedIn": auth.get("loggedIn") is True,
    "auth_authMethod_claude.ai": auth.get("authMethod") == "claude.ai",
    "auth_apiProvider_firstParty": auth.get("apiProvider") == "firstParty",
    "auth_subscriptionType_set": bool(auth.get("subscriptionType")),
    "all_results_ok": bool(results) and all(r["is_error"] is False for r in results),
}
report = {"auth_status": auth, "claude_calls": calls, "init_events": inits, "result_events": results,
          "checks": checks, "pass": all(checks.values()),
          "note": "total_cost_usd は Claude CLI が出す API 換算の推定値。apiKeySource=none かつ authMethod=claude.ai はサブスクリプション（OAuth）認証で、API キーの従量課金ではない。"}
json.dump(report, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps(report, ensure_ascii=False, indent=2))
sys.exit(0 if report["pass"] else 1)
