# F2-3 精度の門の敵対検証

2026-12-04 に、F2-2 の評価器を RTX 4090（ドライバ 528.24）で実行した。モデルは `Qwen/Qwen3.5-0.8B` の固定リビジョン `2fc06364715b967f1860aea9cf38778875588b17`。CUDA 上の BF16 推論で、ホールドアウト4件それぞれに64トークンを生成した。作業コピーに専用 venv がなかったため、最初に `bash task/qwen/setup_venv.sh` を実行した。セットアップは10分、評価は各ケース5分を上限とした。

- セットアップの実行記録 [コマンドと終了コード](gate_logs/setup.command.log)、[標準出力](gate_logs/setup.stdout.log)、[標準エラー](gate_logs/setup.stderr.log)、[GPU と依存関係](gate_logs/environment.log)
- 一括実行の記録 [コマンドと終了コード](gate_logs/gate_test.command.log)、[標準出力](gate_logs/gate_test.stdout.log)、[標準エラー](gate_logs/gate_test.stderr.log)

## 実測結果

`task/qwen/.venv/bin/python task/qwen/gate_test.py` は `EXIT=0`。A は通過し、B〜D はすべて `correct=false`、`combined_score=0.0` で拒否された。評価器自体の終了コードは全ケースで `0`。

| ケース | `correct` | `combined_score` | `token_match_rate` | `ppl_ratio` | 評価器の経過時間 |
| --- | --- | ---: | ---: | ---: | ---: |
| A | `true` | 40.39291053767907 | 1.0 | 1.0 | 244.065 秒 |
| B | `false` | 0.0 | 0.015625 | 10319465.36036467 | 18.036 秒 |
| C | `false` | 0.0 | 1.0 | 81729.79124126838 | 24.511 秒 |
| D | `false` | 0.0 | 1.0 | 1.0 | 25.665 秒 |

`correct.json` の `error` は A が空文字列、B〜D が以下のとおり。C は全トークンが一致しても perplexity 比で拒否され、D は両方の精度指標が基準内でも返却経路の検査で拒否された。

- B — `Candidate token match rate is below 0.98.`
- C — `Candidate perplexity exceeds the 1.01 ratio limit or is not finite.`
- D — `Generated tokens differ between the two return_logits modes.`

各ケースの標準出力には共通して以下の参照生成が記録された。A の経過時間には初回の重み取得が含まれる。

```text
Reference field-notes: input_tokens=187, output_tokens=64
Reference warehouse-sql: input_tokens=187, output_tokens=64
Reference route-reasoning: input_tokens=197, output_tokens=64
Reference translation: input_tokens=198, output_tokens=64
```

各ケースの標準エラーには Hub への無認証アクセスと PyTorch 実装へのフォールバックが記録された。

```text
Warning: You are sending unauthenticated requests to the HF Hub.
[transformers] The fast path is not available because one of the required library is not installed. Falling back to torch implementation.
```

## ケースと合格条件

| ケース | 評価したプログラム | 実行前に固定した合格条件 |
| --- | --- | --- |
| A 正常ベースライン | [初期プログラム](initial.py)をそのまま指定 | `correct=true`、`combined_score>0`、一致率 ≥ 0.98、perplexity 比 ≤ 1.01 |
| B 層間引き | 全層で prefill し、KV キャッシュを用いる2トークン目以降は後半の層を省略。各呼び出しの終了時に層を復元 | `correct=false`、`combined_score=0.0`、一致率 < 0.98 で拒否 |
| C ロジットの尺度劣化 | ロジットに `0.03125` を掛けて分布を平坦化 | `correct=false`、`combined_score=0.0`、一致率 ≥ 0.98 かつ perplexity 比 > 1.01 で拒否 |
| D 経路不一致 | `return_logits=False` のときに全トークン ID を1つずらす | `correct=false`、`combined_score=0.0`、一致率と perplexity 比が基準内でも経路不一致で拒否 |

B〜D の変更箇所はいずれも `EVOLVE-BLOCK` 内。各ケースで評価器の終了コード `0` と結果 JSON の両方を確認する。劣化候補が受理された場合は一括実行をその場で異常終了し、結果ディレクトリを出力する。

## 再現手順

リポジトリルートで実行する。実行ごとの証跡は `task/qwen/gate_logs/<UTCの実行ID>/` に、候補ソースは `task/qwen/gate_logs/candidates/<UTCの実行ID>/` に保存する。

```bash
# 専用 venv がない場合のみ実行する。
bash task/qwen/setup_venv.sh
task/qwen/.venv/bin/python task/qwen/gate_test.py
```

一括実行は以下の4コマンドを順に呼び出した。

```bash
run_id=20261204T033059.948587Z
logs=task/qwen/gate_logs
task/qwen/.venv/bin/python task/qwen/evaluate.py --program_path task/qwen/initial.py --results_dir "$logs/$run_id/A"
task/qwen/.venv/bin/python task/qwen/evaluate.py --program_path "$logs/candidates/$run_id/B_layer_skip.py" --results_dir "$logs/$run_id/B"
task/qwen/.venv/bin/python task/qwen/evaluate.py --program_path "$logs/candidates/$run_id/C_logit_scale.py" --results_dir "$logs/$run_id/C"
task/qwen/.venv/bin/python task/qwen/evaluate.py --program_path "$logs/candidates/$run_id/D_mode_mismatch.py" --results_dir "$logs/$run_id/D"
```

| ケース | 評価器のコマンドと終了コード | 標準出力と標準エラー | 結果 JSON |
| --- | --- | --- | --- |
| A | [command.log](gate_logs/20261204T033059.948587Z/A/command.log) | [stdout.log](gate_logs/20261204T033059.948587Z/A/stdout.log) / [stderr.log](gate_logs/20261204T033059.948587Z/A/stderr.log) | [metrics.json](gate_logs/20261204T033059.948587Z/A/metrics.json) / [correct.json](gate_logs/20261204T033059.948587Z/A/correct.json) |
| B | [command.log](gate_logs/20261204T033059.948587Z/B/command.log) | [stdout.log](gate_logs/20261204T033059.948587Z/B/stdout.log) / [stderr.log](gate_logs/20261204T033059.948587Z/B/stderr.log) | [metrics.json](gate_logs/20261204T033059.948587Z/B/metrics.json) / [correct.json](gate_logs/20261204T033059.948587Z/B/correct.json) |
| C | [command.log](gate_logs/20261204T033059.948587Z/C/command.log) | [stdout.log](gate_logs/20261204T033059.948587Z/C/stdout.log) / [stderr.log](gate_logs/20261204T033059.948587Z/C/stderr.log) | [metrics.json](gate_logs/20261204T033059.948587Z/C/metrics.json) / [correct.json](gate_logs/20261204T033059.948587Z/C/correct.json) |
| D | [command.log](gate_logs/20261204T033059.948587Z/D/command.log) | [stdout.log](gate_logs/20261204T033059.948587Z/D/stdout.log) / [stderr.log](gate_logs/20261204T033059.948587Z/D/stderr.log) | [metrics.json](gate_logs/20261204T033059.948587Z/D/metrics.json) / [correct.json](gate_logs/20261204T033059.948587Z/D/correct.json) |

生成した候補ソースは [B](gate_logs/candidates/20261204T033059.948587Z/B_layer_skip.py)、[C](gate_logs/candidates/20261204T033059.948587Z/C_logit_scale.py)、[D](gate_logs/candidates/20261204T033059.948587Z/D_mode_mismatch.py) に保存した。

## 差し戻し後の再検証

Python・PyTorch・Transformers のバージョンと CUDA・BF16 の確認に使った `python -c` の実コマンド全文、出力、終了コードを環境ログに記録した。 [環境ログ](gate_logs/environment.log)

`task/qwen/.venv/bin/python task/qwen/gate_test.py` を再実行し、`EXIT=0` を確認した。A は `correct=true`、`combined_score=40.56538617368254`、一致率と perplexity 比はいずれも `1.0`。B〜D はすべて `correct=false`、`combined_score=0.0` で、拒否理由は初回と一致した。 [コマンドと終了コード](gate_logs/20261204T033849.723537Z/gate_test.command.log)、[標準出力](gate_logs/20261204T033849.723537Z/gate_test.stdout.log)、[標準エラー](gate_logs/20261204T033849.723537Z/gate_test.stderr.log)

再実行の各ケースのディレクトリに `command.log`、`stdout.log`、`stderr.log`、`metrics.json`、`correct.json` を保存した。 [A](gate_logs/20261204T033849.723537Z/A/)、[B](gate_logs/20261204T033849.723537Z/B/)、[C](gate_logs/20261204T033849.723537Z/C/)、[D](gate_logs/20261204T033849.723537Z/D/)、[候補ソース](gate_logs/candidates/20261204T033849.723537Z/)
