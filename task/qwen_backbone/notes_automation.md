# T3 backbone の自動実機検証

T1 と T2 を取り込んだ `f05e8d2` から、作業ブランチ `swarm/f21d582a/T3` で 2026-12-09（JST）に実行した。

## 実行環境

`run_backbone.sh` は `BACKBONE_RESULTS_DIR` と `BACKBONE_EVAL_VENV` を指定できる。相対パスは呼び出し元ディレクトリを基準にする。未指定時は従来の `task/qwen_backbone/results/backbone` と `task/qwen/.venv/bin/python` を使う。出力先がすでにある場合は、その配下の `reruns/` に新しい実行を保存する。

作業コピーのルートで次を実行した。

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/shinka" \
  BACKBONE_RESULTS_DIR="$PWD/task/qwen_backbone/results/backbone_auto_test" \
  BACKBONE_EVAL_VENV="$PWD/task/qwen_backbone/.venv" \
  bash task/qwen_backbone/run_backbone.sh 3
```

`results/backbone_auto_test.setup.log` に、RTX 4090、PyTorch 2.7.1+cu118、`Path(sys.prefix).resolve().parent` が作業コピーの `task/qwen_backbone` になること、評価が参照する `initial.py` と `prompts_holdout.json` の実パスを保存した。独立した `.venv` からメイン側の `task/qwen/.venv` の Python、ライブラリ、オフラインのモデルキャッシュを参照した。作業コピーの `artifacts/lm_head_basis` からメイン側にある既存の基底を参照した。既存の起動用 venv では `PYTHONPATH="$PWD/shinka"` で作業コピーの `shinka`、`shinka.core.async_runner`、`shinka.cli.run` が読み込まれることを確認した。

実機の証跡と当時のテストログは、T3 作業コピー `/home/smorce/agent-manager-local/swarm-worktrees/f21d582a6fc1/T3` の `task/qwen_backbone/results/backbone_auto_test/` にある。以下の `results/backbone_auto_test/` は T3 作業コピーの `task/qwen_backbone/` を基準とする。結果、専用 venv、参照リンクを除外するため、作業コピー内だけに適用するローカルの `.gitignore` を置いた。

## 3 世代の実機結果

`EXIT` と `SHINKA_EXIT` はともに 0。`shinka/programs.sqlite` は `PRAGMA quick_check` が `ok` で、世代 0・1・2 の結果が各 1 行、いずれも `correct=1` で保存されていた。ログの各フル評価コマンドにある `--program_path` を、先行する precheck ログの候補パスと照合した。

| 世代 | 候補パス | precheck 秒 | フル評価秒 | ランナーログの行（precheck → フル評価） | フル評価起動 JST | スコア（tok/s） |
| --- | --- | ---: | ---: | --- | --- | ---: |
| 0 | `shinka/gen_0/main.py` | 7.154 | 24.523 | 34 → 37 | 09:17:54 | 139.802 |
| 1 | `shinka/gen_1/main.py` | 6.742 | 21.536 | 109 → 111 | 09:20:26 | 136.068 |
| 2 | `shinka/gen_2/main.py` | 6.181 | 22.259 | 196 → 198 | 09:22:45 | 139.054 |

候補 3 件、precheck 3 件、拒否 0 件、フル評価 3 件、パッチ適用失敗 2 件、フル評価で不正解と判定された候補 0 件。パッチ適用失敗は LLM 応答のあった世代 1・2 の各初回試行で、どちらも `SEARCH text not found in editable regions`。precheck 時間は `shinka/evolution_run.log` の `Precheck gen` が出す経過時間、フル評価時間は各 `job_log.out` の `Evaluation wall time`。評価コマンドが出力先に指定した世代 0 の元ログは `shinka/.seed-results-attempts/attempt-87bb8ca94b234199a078059aab9d7f23/job_log.out` にあり、`shinka/gen_0/results/job_log.out` にも保存されている。候補パス、レコード ID、証跡ファイルの照合結果は `audit_run.log`。

## 失敗理由を含む保存リクエスト

世代 2 の `shinka/gen_2/attempts/novelty_1/resample_1/patch_{1,2}/headless_prompt.md` 2 件を確認した。それぞれの原本を `shinka/headless_prompts/` から SHA-256 で照合し、原本の書き込み時刻をリクエスト保存時刻として使った。同じディレクトリの `metadata.json` と `llm_response.txt` を突き合わせ、SQLite の行 3 が適用に成功した `patch_2` の `batched_eos_shared_graph` と一致することを確認した。

- 世代 1 の `attempts/novelty_1/resample_1/patch_1/metadata.json` は 09:19:31.213385 JST に保存された。世代 2 の初回リクエスト（09:20:50.185741 JST）と再試行（09:21:44.586953 JST）には、どちらも `## Recent failures to avoid` と、実際のエラーを空白正規化した先頭 200 文字が入っていた。理由に含まれる検索対象は `def _decode_static(state, input_ids, steps, eos_token_id):`。世代をまたぐ引き継ぎを実機で観測した。
- 世代 2 初回の適用失敗は 09:21:44.585402 JST に保存された。同じ世代の再試行では、この適用失敗の全文が `# User Request` に入り、`## Recent failures to avoid` の箇条書きは世代 1 の理由を保持していた。

原本と複製のパス、ファイルの時刻とハッシュ、応答のサイズ、失敗理由の照合結果は `audit_run.log` に保存した。

## 全テスト

作業コピー専用の `.venv/tests` を使用した。Python は 3.12.3、pytest は 9.2.0、wandb SDK は 0.31.3。初回はリポジトリルートから `python -m pytest shinka/tests -q` を実行した。終了コードは 1 で、3340 成功、42 失敗、10 スキップだった。失敗のうち 3 件が作業ディレクトリに相対の `tests/file.py` または `tests/circle.py` を参照していたため、`shinka/` に移動して全件を再実行した。初回ログは `results/backbone_auto_test/full-pytest.repo-root.log`。

```bash
root="$PWD"
cd "$root/shinka"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$root/shinka" \
  "$root/task/qwen_backbone/.venv/tests/bin/python" -m pytest "$root/shinka/tests" -q
```

指定基準は 3090 成功と既知の wandb 認証失敗 1 件。今回の収集 3392 件と指定基準の合計 3091 件との差は 301 件。同じ専用環境で T1・T2 取り込み前の `171d65a` を収集すると 3370 件で、そこから T1 の 14 件と T2 の 8 件が増えた。基準との差の残り 279 件は T1・T2 取り込み前から存在する。収集記録は `pytest-collection.log` と `pytest-baseline-collection.log`。

追加失敗の一例は `shinka/tests/test_billed_proposal_cancellation.py::test_proposal_stops_fresh_requests_at_cost_limit[False-False]`。T2 が追加した `_with_recent_failures()` は `results_dir` のないテスト用 runner で属性エラーとなり、テストが期待するプロバイダ呼び出しに到達しなかった。現行の単独再現は `pytest-first-failure.log`、同じノードが `171d65a` で成功した記録は `pytest-baseline-first-failure.log`。

再実行は終了コード 1。3343 成功（指定基準から +253）、39 失敗、10 スキップ。失敗ノードの完全な一覧は `pytest-failed-nodes.txt`、実行ログは `full-pytest.log`。

| テストファイル | 失敗数 |
| --- | ---: |
| `test_billed_proposal_cancellation.py` | 23 |
| `test_billed_runner_failures.py` | 8 |
| `test_endpoint_failure_stop.py` | 7 |
| `test_wandb_logging.py::test_wandb_online_logging_with_authenticated_sdk` | 1 |

差し戻し後、T1 取り込み済みで T2 取り込み直前の `1794f42` の `shinka/` を `git archive` で `results/backbone_auto_test/baseline-1794f42.XtQGIk/` に展開した。同じ専用 Python を使用し、展開先の `shinka/` で `PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1` を設定して、`python -m pytest -q` に `pytest-failed-nodes.txt` のうち wandb 以外の 38 ノードを渡した。38 件すべて成功し、終了コードは 0 だった。全件実行で発生した追加失敗は T2 取り込み前には再現しなかった。比較ログは `results/backbone_auto_test/pytest-before-T2-failed-nodes.ZN8c2z.log`。

## T3 の差し戻し経緯

実機 3 世代と証跡の検査は完了した。全テストに既知の wandb 認証失敗以外の失敗が 38 件残ったため、差し戻しとする。

指定の verify を実行し、`grep -Fxq 'STATUS=PASS'` で終了コード 1 となった。ランナーの終了マーカー 2 件と必須ファイル 2 件は別途すべて確認した。記録は `verify.log`。シェル構文、無効な引数、相対パスの指定と既存出力の保持は `runner-checks.log` に記録した。

差し戻し時点の `main` は旧 T2 を取り込み済みの `f05e8d2` で、その回帰修正は含まれていなかった。保存済み実機証跡の再照合は終了コード 0（`results/backbone_auto_test/audit_run.recheck.ALsAf1.log`）。指定の verify は引き続き終了コード 1（`results/backbone_auto_test/verify.recheck.IIO4Do.log`）。合格には T2 担当のランナー側で追加失敗を解消したうえで、全テストを再実行する必要がある。

2 回目の差し戻し時点でも `main` は取り込み済みの `f05e8d2`。保存済みの実機証跡を再照合し、終了コード 0 を確認した（`results/backbone_auto_test/audit_run.recheck.JLskWp.log`）。指定の verify は合格状態を確認する `grep` で終了コード 1。終了マーカー 2 件と必須ファイル 2 件は個別に確認した（`results/backbone_auto_test/verify.recheck.16ZMU2.log`）。

同じ専用環境と引数で、T2 取り込み前には成功した 38 ノードを現行ブランチで再実行した。38 件すべてで失敗が再現した（終了コード 1、`results/backbone_auto_test/pytest-current-failed-nodes.Pgltep.log`）。例として `_with_recent_failures()` は `results_dir` を持たないテスト用 runner で失敗する。修正対象は T2 担当の `shinka/shinka/core/async_runner.py` または該当テストのセットアップであるため、T3 は証跡を保存して差し戻しとする。

## 回帰修正と取り込み時の確認

T3 の `audit_run.py` を保存済みの証跡に対して再実行し、終了コード 0 を確認した。`shinka/evolution_run.log` の候補パスをフル評価の `--program_path` と照合し、各 `job_log.out` の評価時間を確認した。3 候補の precheck は 6.181〜7.154 秒（約 6.2〜7.2 秒）、フル評価は 21.536〜24.523 秒（約 22〜25 秒）。世代 2 の初回と再試行の保存プロンプトには、いずれも `## Recent failures to avoid` と、世代 1 の `metadata.json` の `error_msg` を空白正規化した先頭 200 文字が含まれていた。失敗理由は `_decode_static` から始まる検索ブロックに対する `SEARCH text not found in editable regions` だった。

旧 T2（失敗理由の引き継ぎ）の取り込み前 `1794f42` では対象の 38 ノードがすべて成功し、取り込み後 `f05e8d2` を基点とする T3 では同じ 38 ノードがすべて失敗した。内訳は `test_billed_proposal_cancellation.py` の 23 件、`test_billed_runner_failures.py` の 8 件、`test_endpoint_failure_stop.py` の 7 件。各ノードの識別子は `pytest-failed-nodes.txt` と `pytest-current-failed-nodes.Pgltep.log` にある。`results_dir` 属性を持たない runner で `_with_recent_failures()` が `Path(self.results_dir)` を評価した際に `AttributeError: 'ShinkaEvolveRunner' object has no attribute 'results_dir'` が発生し、ファイル上の履歴を読み込む前にプロンプト生成が中断された。

回帰修正の T1 コミット `92894d4` は、`results_dir` が未設定または `None` の場合にファイル上の試行履歴を空として扱い、DB の履歴処理を続ける。T1 は承認され、`e8a8d5e` で `main` に取り込まれた。T1 担当の全件実行は 3381 件成功、1 件失敗、10 件スキップ、8 件警告、収集・実行エラー 0 件。アプリの T1 verify は 3374 件成功、1 件失敗、17 件スキップ、8 件警告で、終了コード 0 だった。いずれも許容された失敗は `tests/test_wandb_logging.py::test_wandb_online_logging_with_authenticated_sdk` の `No API key configured.` で、既存の引き継ぎテスト `tests/test_recent_failure_prompt.py` の 8 件はすべて成功した。T1 担当の全件実行では回帰の 38 件もすべて成功した。

取り込み後の `e8a8d5e` で回帰の 38 件と既存の引き継ぎテスト 8 件を再実行し、46 件すべて成功した（終了コード 0）。全件の初回実行は 3380 件成功、2 件失敗、10 件スキップ、8 件警告。既知の wandb 認証失敗に加え、`tests/test_signalled_process.py::test_twin_signal_handled_after_a_busy_cleanup_step_is_the_same_request` が後処理完了ファイル `cleaned` の存在確認で失敗した。全件を再実行するとこの失敗は再現せず、3381 件成功、既知の wandb 認証失敗 1 件、10 件スキップ、8 件警告、収集・実行エラー 0 件だった。既存の引き継ぎテスト 8 件の成功を含め、T1 の合格条件を満たした。

T1 の合格結果と T3 の実機証跡を確認したため、取り込みを合格とする。

STATUS=PASS
