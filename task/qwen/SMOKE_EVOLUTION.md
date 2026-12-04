# Qwen 5世代煙試験

2026-12-04 に RTX 4090 上で `run_smoke.sh attempt_1` を実行した。Shinka は世代番号 0〜4 を使い切って終了コード `0` を返した。採点できたのは 3 世代、全系統に有効変異があるという条件は未達。煙試験のスクリプト全体は検証結果を反映して `1` を返した。 [実行ログ](results/attempt_1/run.log)・[集計 JSON](results/attempt_1/summary.json)

## スコアと系統

スコアは Qwen 評価器が記録したデコード速度の中央値（tok/s）。提案段階で終了した世代にはスコアと `correct` の評価結果がない。

| 世代 | 系統 | correct | スコア | 証跡 |
|---:|---|---|---:|---|
| 0 | 初期プログラム | true | 40.0510214411006 | [評価](results/attempt_1/shinka/gen_0/results/correct.json) |
| 1 | `headless/codex@gpt-6.2-sol` | true | 38.284114781042724 | [評価](results/attempt_1/shinka/gen_1/results/correct.json) |
| 2 | `headless/antigravity` | 未評価 | — | [最初の応答](results/attempt_1/shinka/gen_2/attempts/novelty_1/resample_1/patch_1/llm_response.txt)・[失敗記録](results/attempt_1/shinka/gen_2/failure.json) |
| 3 | `headless/claude` | 未評価 | — | [失敗記録](results/attempt_1/shinka/gen_3/failure.json) |
| 4 | `headless/codex@gpt-6.2-sol` | true | 39.98437456899348 | [評価](results/attempt_1/shinka/gen_4/results/correct.json) |

- **Codex 2件。** 世代 1 と 4 の評価で `correct=true`。Codex が記録した全4呼び出しの `turn_context.model` は `gpt-6.2-sol`。生出力に `turn.failed` は0件。 [モデル記録](results/attempt_1/codex_turn_contexts.json)・[CLI 生ログ](results/attempt_1/codex.jsonl)
- **Antigravity 0件。** ACP の4試行すべてで個人利用枠の上限に達した。初回の応答は「⚠ Individual quota reached. Please upgrade your subscription to increase your limits. Resets in 95h4m41s.」。 [全4試行](results/attempt_1/summary.json)
- **Claude 0件。** 初回の呼び出しが180秒でタイムアウトし、残った子プロセスを終了した。残りの呼び出しは `--effort low` と CLI 制限150秒で実行した。返った4本のパッチはすべて `SEARCH text not found in editable regions` で、評価には進まなかった。提出スクリプトにはこの CLI 制限と、短い `SEARCH` ブロックを求める指示を反映した。 [復旧記録](results/attempt_1/claude_timeout_recovery.log)・[パッチ適用エラー](results/attempt_1/shinka/gen_3/failure.json)・[CLI 生ログ](results/attempt_1/claude.jsonl)

## 新規性と利用経路

`novelty_llm_models: null` と `code_embed_sim_threshold: 1.0` を指定し、CPU の CodeRankEmbed を `http://localhost:18080/v1` で使用した。採点済みの変異には親子間で構文木比較とコサイン下側閾値 `0.7880` の二段階判定を事後適用した。世代 1 は `0.9969170513438548`、世代 4 は `0.9988474552359895` で、どちらも `keep`。埋め込み費用のログは `$0.0000`。 [実行時設定](results/attempt_1/config.yaml)・[ヘルス応答](results/attempt_1/health.json)・[Shinka 生ログ](results/attempt_1/shinka/evolution_run.log)

実行前に指定キーと課金経路の環境変数を unset した。Codex Plus の実行記録で `has_credits=false`、Claude Pro で `apiKeySource=none`、`isUsingOverage=false`、`overageDisabledReason=org_level_disabled` を確認した。Antigravity は ACP で個人利用枠の拒否が返った。Shinka に表示された LLM のドル額は利用量の API 換算値。 [環境ログ](results/attempt_1/environment.log)・[認証・利用枠の集計](results/attempt_1/summary.json)

埋め込みキャッシュが欠けていた最初の起動は Shinka 実行前に終了した。固定リビジョンのキャッシュを用意して同じ `attempt_1` 引数で再実行した。Python は評価用・Shinka 用・埋め込み用の uv 仮想環境を使用した。 [初回起動ログ](results/attempt_1_preflight_cache_miss/run.log)・[実行スクリプト](run_smoke.sh)
