# Qwen 5世代煙試験

## 合格した再実行

同じ実行で世代 0〜4 を採点し、Shinka の終了コードは `0`。
[集計](results/attempt_1/reruns/20261208T030956605739817Z/summary.json)・[SQLite](results/attempt_1/reruns/20261208T030956605739817Z/shinka/programs.sqlite)・[設定](results/attempt_1/reruns/20261208T030956605739817Z/config.yaml)・[実行ログ](results/attempt_1/reruns/20261208T030956605739817Z/run.log)・[キーの unset 記録](results/attempt_1/reruns/20261208T030956605739817Z/environment.log)

スコアはデコード速度の中央値（tok/s）。

| 世代 | 系統 | correct | スコア | 証跡 |
|---:|---|---|---:|---|
| 0 | 初期プログラム | true | 40.49648239471241 | [評価](results/attempt_1/reruns/20261208T030956605739817Z/shinka/gen_0/results/correct.json) |
| 1 | `headless/codex@gpt-6.2-sol` | true | 41.072373118894994 | [評価](results/attempt_1/reruns/20261208T030956605739817Z/shinka/gen_1/results/correct.json) |
| 2 | `headless/antigravity` | true | 39.78664388550736 | [評価](results/attempt_1/reruns/20261208T030956605739817Z/shinka/gen_2/results/correct.json) |
| 3 | `headless/claude` | true | 41.26494219122254 | [評価](results/attempt_1/reruns/20261208T030956605739817Z/shinka/gen_3/results/correct.json) |
| 4 | `headless/codex@gpt-6.2-sol` | true | 41.20655969385352 | [評価](results/attempt_1/reruns/20261208T030956605739817Z/shinka/gen_4/results/correct.json) |

- `headless/codex@gpt-6.2-sol` の有効変異は 2 件。
- `headless/claude` の有効変異は 1 件。
- `headless/antigravity` の有効変異は 1 件。

Codex の実モデルは `gpt-6.2-sol`。 [モデル記録](results/attempt_1/reruns/20261208T030956605739817Z/codex_turn_contexts.json)

<!-- 合格した再実行の記録ここまで -->

## 差し戻し後の再実行

2026-12-04 16:39（日本時間）の再確認でも、Antigravity の週次枠は残量 **0%**、回復予定は **2026-12-08 15:19:30（日本時間）** だった。Codex と Claude の課金経路の照会は通過し、Antigravity の利用枠チェックで終了コード `1` を返した。この起動での推論回数は 0 回。 [事前確認の JSON](results/attempt_1/reruns/20261204T073958006169221Z/billing_preflight.json)・[実行ログ](results/attempt_1/reruns/20261204T073958006169221Z/run.log)・[キーの unset 記録](results/attempt_1/reruns/20261204T073958006169221Z/environment.log)

枠回復予定を過ぎた **2026-12-08 15:21（日本時間）** に、この作業コピーの `run_smoke.sh attempt_1` を実行するユーザータイマー `qwen-smoke-3d058ade-t2.timer` を登録した。再実行時にも無料枠と追加課金設定を確認する。検証に通過すると集計 JSON と同じデータから、この文書の冒頭にスコア表と各系統の証跡を記録する。

2026-12-04 16:36（日本時間）に提出版の `run_smoke.sh attempt_1` を起動した。Antigravity の `agy usage --json` は Gemini の週次枠の残量 **0%**、回復予定 **2026-12-08 15:19:30（日本時間）** を返した。煙試験は事前確認で終了コード `1` を返した。Shinka の起動と変異生成はこの段階で止まったため、新しい採点や Shinka 終了コードはない。 [事前確認の JSON](results/attempt_1/reruns/20261204T073620319963306Z/billing_preflight.json)・[実行ログ](results/attempt_1/reruns/20261204T073620319963306Z/run.log)・[終了コード](results/attempt_1/reruns/20261204T073620319963306Z/EXIT)

実行前の照会で Codex は ChatGPT Plus、追加クレジット残高 0、通常枠使用可を確認した。Claude は Pro の first-party 認証で、`/usage` に `Usage credits are off` と表示された。Antigravity は個人 OAuth 認証で、AI クレジットの設定は CLI 既定のオフだった。指定したキー類はすべて unset と記録した。 [環境ログ](results/attempt_1/reruns/20261204T073620319963306Z/environment.log)・[Antigravity CLI の設定仕様](https://antigravity.google/docs/cli/reference)

再実行時の設定には、編集可能範囲内に一度だけ現れる 1〜4 行を `SEARCH` にそのまま使う指示を保存した。Claude の低推論設定と CLI の 150 秒制限はスクリプトに組み込んである。枠の回復後に必要な確認は、5 世代すべての採点、Shinka の終了コード `0`、各系統の `correct=true` の変異 1 件以上。 [実行時設定](results/attempt_1/reruns/20261204T073620319963306Z/config.yaml)・[実行スクリプト](run_smoke.sh)

## 前回の実行結果

2026-12-04 に RTX 4090 上で実行した。Shinka は世代番号 0〜4 を使い切って終了コード `0` を返した。採点できたのは 3 世代で、煙試験全体は検証結果を反映して `1` を返した。 [実行ログ](results/attempt_1/run.log)・[集計 JSON](results/attempt_1/summary.json)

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
