# T2 backbone の3世代実走監査（成功ボード）

T1（成功ボード）を取り込んだ `main` の `4386e37` から、ブランチ `swarm/b4a27eb8/T2`（作業コピー `/home/smorce/agent-manager-local/swarm-worktrees/b4a27eb8b6d7/T2`）で 2026-12-09（JST）に実行した。

STATUS=PASS
RUN_DIR=/home/smorce/agent-manager-local/swarm-worktrees/b4a27eb8b6d7/T2/task/qwen_backbone/results/success_board_audit/run5
PROMPT=shinka/gen_2/attempts/novelty_1/resample_1/patch_1/headless_prompt.md
CHILD_ID=c05b52aa-c396-4c90-8c32-1e1be84de5e0

**結論：3 回目の本番（run5、2 回目の差し戻し後）で、Gen 1 に採用された変異が親を上回った。その説明とスコアが、Gen 2 の実際の変異プロンプトの System Instructions に `## Recent successes to build on` として入っていた。このため PASS とした。** run3 と run4 はどちらも Gen 1 で改善がなく FAIL だった。その証跡は下に参考として残し、変更していない。PASS の判定には run5 の出力だけを使った。

**注意（解釈）：** run5 の改善幅は +0.467 tok/s（約 0.33%）にとどまる。実行間の初期プログラムの揺らぎ（run3 142.50、run4 143.96、run5 140.43 tok/s）は約 2.5% あり、改善幅はそれより小さい。したがってこの結果は「変異が本当に速い」ことを示すものではない。示しているのは、凍結条件の「Gen 1 で correct=1 かつ親より高い採用行」が実機で起き、成功ボードがそれを次世代のプロンプトへ正しく伝搬したことである。また PASS は 3 回目の試行で得たもので、全試行の結果をここに開示している。

## 本番：run5（PASS）

- 事前確認：`results/success_board_audit/run5.setup.log` に記録した。評価 venv の `Path(sys.prefix).resolve().parent` は `.../T2/task/qwen_backbone` を指していた。CUDA は True（RTX 4090）。shinka ランナー venv の Python は `PYTHONPATH="$PWD/shinka"` で、今回の作業コピーの `shinka/shinka/__init__.py`、`core/async_runner.py`、`cli/run.py` を読み込んだ。
- コマンド：run3 と同じで、`BACKBONE_RESULTS_DIR` だけを未使用の新規パス `.../success_board_audit/run5` に変えた。引数は 3、外側の timeout は 40 分。
- 実行先：`/home/smorce/agent-manager-local/swarm-worktrees/b4a27eb8b6d7/T2/task/qwen_backbone/results/success_board_audit/run5`
- 時刻：開始 2026-12-09T19:37:50+09:00、終了 19:44:04+09:00
- 終了コード：ランチャー 0、`run5/EXIT`=0、`run5/SHINKA_EXIT`=0
- ログ：`run5.launch.log`、`run5.launch.stdout.log`、`run5/run.log`、`run5/shinka/evolution_run.log`
- 延長：**なし**。Gen 1 に正の改善があったため、延長は不要だった。延長用に準備した一時ランナーは、実行せずに削除した。

実測（`run5/shinka/programs.sqlite`）：

| 世代 | ID | 親 ID | correct | combined_score | public_metrics.decode_tok_s | 親との差 | 変異名 | precheck 秒 | フル評価秒 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 0 | `1b8268ce-9d79-40c6-820b-35e848e0e5d0` | — | 1 | 140.432159927473 | 140.432159927473 | — | initial_program | 6.573 | 27.290 |
| 1 | `c05b52aa-c396-4c90-8c32-1e1be84de5e0` | `1b8268ce-…` | 1 | 140.899197000949 | 140.899197000949 | **+0.467** | batch_eos_readback | 7.040 | 25.963 |
| 2 | `85062666-4641-4f3b-9cc3-c7a9890f03f0` | `c05b52aa-…` | 0 | 0.0 | 0.0 | — | fused_residual_pipeline | 6.940 | 19.458 |

- Gen 1 の子 `c05b52aa-…` と実際の親 `1b8268ce-…` を `parent_id` で結合して確かめた。どちらも `combined_score` と `public_metrics.decode_tok_s` が一致し、子の値が大きかった。
- 子のメタデータでは、`_is_island_copy`、`_spawned_island`、`diversity_rejected`、`evaluation_failed`、`results_missing` のいずれも偽だった。
- 変異の内容（`patch_description`）は、EOS の確認を最大 16 トークンごとにまとめて CPU と GPU の同期を減らすものだった。
- Gen 2 は精度ゲートで不正解（correct=0）だった。ただし、この世代の変異要求のプロンプトが成功ボードの観測対象である。
- 評価ログ：各世代の `run5/shinka/gen_{0,1,2}/results/job_log.out`（`Evaluation wall time`）と `evolution_run.log`（`Precheck gen`）。

保存プロンプト：

- `run5/shinka/gen_2/attempts/novelty_1/resample_1/patch_1/headless_prompt.md` は、原本 `run5/shinka/headless_prompts/prompt_c6aa99f57d514cbf971a8a168a934d80.md` とバイト単位で一致した。
- 同じディレクトリの `llm_response.txt` は 29593 バイトで、空ではない。
- System Instructions 部分（`# Previous Messages` より前）にある成功セクションを、そのまま転記する。

<!-- SUCCESS_SECTION_BEGIN -->
## Recent successes to build on
- Gen 1: 140.43215992747258 -> 140.89919700094896 | EOS の確認を最大16トークンごとにまとめ、CPU と GPU の同期回数を減らします。返却時には最初の EOS 以降を EOS で埋めます。両モードで同じ経路からトークン列を確定し、logits が必要な場合は確定済みの列を入力に使って既存の eager 経路で計算します。INT8 の選別条
<!-- SUCCESS_SECTION_END -->

### 確認方法（verify）の最終照合との不一致（2 文字）

- 現象：verify の最終チェックは `The quoted section does not contain the recorded generation-1 improvement and scores.` で失敗する（終了コード 1）。STATUS、RUN_DIR、EXIT、プロンプトと原本のバイト一致、応答、節の転記一致、親子結合、スコア一致、メタデータの各チェックはすべて通る。
- 原因：切り詰め長さの基準が、T1 の実装と verify とで 2 文字ずれている。
  - T1 の実装（`shinka/shinka/core/async_runner.py` 4331–4332 行）：`prefix = "- Gen N: ... | "` で、先頭の `- ` を含む行全体を 200 文字に切る。T1 のテストも `len(line) <= 200` を要求している。
  - verify：`- ` を含まない `prefix` で `200 - len(prefix)` を計算する。期待する行は `- ` を足した 202 文字になる。
- 影響：説明が短く切り詰めが起きない場合は両者が一致する。run5 の `patch_description` は長く切り詰められたため、期待行（202 文字、末尾が「…INT8 の選別条件と」）と実際の行（200 文字、末尾が「…INT8 の選別条」）が食い違う。
- 対応：転記した節は、実際の System Instructions から 1 文字も変えずに写したもの。verify に合わせて書き換えることはしていない。解消には T1 の切り詰め基準か verify の期待値のどちらかを直す必要がある。どちらも T2 の担当範囲外（T1 は main に取り込み済み）なので、判断を仰ぐ。

## 以前の試行 2：run4（FAIL、参考）

1 回目の差し戻し（verify が `The live audit did not pass.` で失敗）を受けて、同じ構成で新しい未使用の実行先に本番をもう 1 回実行した。run3 の証跡は変更していない。run4 の判定には run4 の出力だけを使った。

- 事前確認：`results/success_board_audit/run4.setup.log` に記録した。評価 venv の `Path(sys.prefix).resolve().parent` は今回の `.../T2/task/qwen_backbone` を指していた。CUDA は利用可能（RTX 4090）。`PYTHONPATH="$PWD/shinka"` で、shinka のランナー venv は今回の作業コピーの `shinka`、`async_runner`、`cli.run` を読み込んだ。`_with_recent_successes` はランナークラスのメソッドとして 4288 行にある。
- 本番：上と同じコマンドで、`BACKBONE_RESULTS_DIR=.../results/success_board_audit/run4` と引数 3 を使った。外側の timeout は 40 分。
  - 実行先：`/home/smorce/agent-manager-local/swarm-worktrees/b4a27eb8b6d7/T2/task/qwen_backbone/results/success_board_audit/run4`
  - 時刻：開始 2026-12-09T19:23:40+09:00、終了 19:30:18+09:00
  - 終了コード：ランチャー 0、`run4/EXIT`=0、`run4/SHINKA_EXIT`=0
  - ログ：`run4.launch.log`、`run4.launch.stdout.log`、`run4/run.log`
- 延長：Gen 1 に正の改善がなかったため、同じ絶対パス `--results_dir .../run4/shinka` と同じ `run4/config.yaml` で `--num_generations 5` を指定して再開した。新規ランや新規シードは作っていない。
  - ランナー：非追跡の `run_backbone_extend4.sh`。`run_backbone_extend.sh` のパス `run3` を `run4` に置き換えただけで、2f179f9 版との差分は 3 か所に限られる。
  - 時刻：開始 19:30:41、終了 19:36:28。外側の timeout は 30 分。
  - 終了コード：ランチャー 0、`run4/extend/EXIT`=0、`run4/extend/SHINKA_EXIT`=0
  - ログ：別保存の `run4/extend/` と `run4.extend.launch.log`、`run4.extend.stdout.log`
- 実測（`run4/shinka/programs.sqlite`、`PRAGMA quick_check` = ok）：

| 世代 | ID | 親 ID | correct | combined_score | public_metrics.decode_tok_s | 親との差 | 変異名 | precheck 秒 | フル評価秒 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 0 | `61fd1db5-e228-4063-bca9-2d3ac253136b` | — | 1 | 143.962521400083 | 143.962521400083 | — | initial_program | 6.730 | 24.855 |
| 1 | `d64e9a7b-4795-4e05-bf4f-b85f4d9bb8f8` | `61fd1db5-…` | 1 | 140.258280121841 | 140.258280121841 | **−3.704** | batch_eos_readback | 6.939 | 27.983 |
| 2 | （行なし） | — | — | — | — | — | 提案失敗 | — | — |
| 3（延長） | `d2cff65b-d96e-47ca-9014-a8d0ab1be7db` | `61fd1db5-…` | 1 | 143.162822726301 | 143.162822726301 | **−0.800** | fuse_swiglu_batch_eos | 7.041 | 26.965 |
| 4（延長） | `5d34d12b-628b-4c87-a1f8-bced8c5ce760` | `61fd1db5-…` | 0 | 0.0 | 0.0 | — | fused_residual_decode | 7.340 | 19.235 |

- 各世代の詳細：
  - Gen 1：採用行と親は、どちらも `combined_score` と `decode_tok_s` が一致していた。子は親より 3.704 tok/s（約 2.6%）遅かった。
  - Gen 2：4 回の試行がすべて `SEARCH text not found in editable regions` だった（`gen_2/failure.json`）。
  - Gen 3：correct だが親より 0.800 tok/s 遅かった。
  - Gen 4：`Candidate token match rate is below 0.98.` で不正解だった。
- 保存プロンプト：Gen 2 の 4 件、Gen 3 の 2 件、Gen 4 の 1 件の `headless_prompt.md` を確認した。いずれも `shinka/headless_prompts/prompt_*.md` の原本とバイト単位で一致した（例：Gen 2 の `resample_1/patch_1` = `prompt_a40c73b5…`、Gen 3 の `resample_1/patch_1` = `prompt_b80c9135…`）。`## Recent failures to avoid` はすべてにあった。`## Recent successes to build on` はどれにもなかった。正の差分がある correct 行が DB にないため、この節が出ないのは仕様どおりである。
- 観察：初期プログラムのスループットは run3 で 142.50、run4 で 143.96 tok/s だった。実行間で約 1% の揺らぎがある。Codex の変異（EOS 読み出しのバッチ化や融合など）は、正解になっても 0.8〜3.7 tok/s 遅かった。現在の Gen 0 は、この変異幅では局所的に最適に近いとみられる。PASS の成否は乱数に依存するため、合格するまで再実行を重ねることはせず、2 回で打ち切った（run3 開始から run4 延長終了までで約 30 分）。

## 実行環境（run3〜run5 共通）

- ランナー：`git show 2f179f9:task/qwen_backbone/run_backbone.sh` を非追跡の `task/qwen_backbone/run_backbone_2f179f9.sh` として展開した。延長用には、それを複製した非追跡の `run_backbone_extend.sh` を使った（後述）。結果、評価 venv、参照リンク、一時ランナーを除外するため、作業コピー内だけで有効なローカルの `task/qwen_backbone/.gitignore` を置いた（このファイル自身も除外対象）。
- 評価 venv：`task/qwen_backbone/.venv`。前回の T3 と同じ構成。`pyvenv.cfg` を置き、`bin/python`・`lib`・`hf-home` はメイン側の `task/qwen/.venv` へのリンクとした。`task/qwen_backbone/artifacts/lm_head_basis` はメイン側の `task/qwen/artifacts/lm_head_basis` へのリンク。
- 事前確認：`results/success_board_audit.setup.log` に記録した（パスは `task/qwen_backbone/` 基準）。
  - GPU とライブラリ：RTX 4090、PyTorch 2.7.1+cu118。
  - `Path(sys.prefix).resolve().parent` は今回の `.../b4a27eb8b6d7/T2/task/qwen_backbone` を指していた。
  - `PYTHONPATH="$PWD/shinka"` で読み込まれる `shinka`、`shinka.core.async_runner`（`_with_recent_successes` あり）、`shinka.cli.run` は、いずれも今回の作業コピーのものだった。
- 構成：単一ワーカー（評価・提案・DB とも 1）、`headless/codex@gpt-6.2-sol` のみ、CodeRankEmbed 埋め込み（ポート 18080、ランナーが起動・停止）、precheck とフル評価あり。
- 認証：課金の事前確認は Codex のみ ok だった（Antigravity は quota なし、記録は `billing_preflight.json`）。資格情報系の環境変数は unset であることを `environment.log` に記録した。

## 以前の試行 1：run3（FAIL、参考）

### 本番実行（引数 3）

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/shinka" \
  BACKBONE_RESULTS_DIR="$PWD/task/qwen_backbone/results/success_board_audit/run3" \
  BACKBONE_EVAL_VENV="$PWD/task/qwen_backbone/.venv" \
  /usr/bin/timeout --kill-after=30s 40m /bin/bash task/qwen_backbone/run_backbone_2f179f9.sh 3
```

- 実行先：`/home/smorce/agent-manager-local/swarm-worktrees/b4a27eb8b6d7/T2/task/qwen_backbone/results/success_board_audit/run3`（未使用の新規パス）。
- 時刻：開始 2026-12-09T19:06:08+09:00、終了 19:12:44+09:00。
- 終了コード：ランチャーの終了コードは 0。`run3/EXIT`=0、`run3/SHINKA_EXIT`=0。
- 時間制限：合計 90 分の枠内で、本番に 40 分、延長に 45 分を外側の timeout として設定した。
- 起動ログ：`results/success_board_audit/launch.log`、`launch.stdout.log`、`run3/run.log`。

### 延長（`--num_generations 5`、同じ `--results_dir`）

Gen 1 に正の改善がなかったため、同じ run を再開した。

- 対象：同じ絶対パス `--results_dir .../run3/shinka`、同じ `run3/config.yaml`。新規ランや新規シードは作っていない。
- ランナー：`run_backbone_extend.sh`。2f179f9 版との差分は 3 か所だけで、`--results_dir` と `--config-fname` を run3 のものに固定し、要約が読む DB を `run3/shinka` にした。そのほかの認証（資格情報の unset、Codex ラッパー、課金ゲート）、埋め込みサーバー、precheck、評価環境は同一。
- 別保存したログと終了コード：`run3/extend/`（`run.log`、`EXIT`=0、`SHINKA_EXIT`=0、`billing_preflight.json`、`backbone_summary.json` など）と `results/success_board_audit/extend.launch.log`・`extend.stdout.log`。元の `run3/EXIT` と `run3/SHINKA_EXIT` は上書きしていない。
- 時刻：開始 2026-12-09T19:13:20+09:00、終了 19:21:54+09:00。
- 追加の世代：Gen 3 と Gen 4 の 2 世代（上限どおり）。失敗した Gen 2 は shinka の仕様により再提案されない（`missing_generations=[2]`）。

### 実測（`run3/shinka/programs.sqlite`、`PRAGMA quick_check` = ok）

| 世代 | ID | 親 ID | correct | combined_score | public_metrics.decode_tok_s | 親との差 | 変異名 | precheck 秒 | フル評価秒 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 0 | `a07f3443-1b4d-4d4e-9398-3e1ad18bb484` | — | 1 | 142.5046347404514 | 142.5046347404514 | — | initial_program | 11.144 | 26.065 |
| 1 | `e068d075-482a-4281-aec6-2c6a98d894d4` | `a07f3443-…` | 1 | 140.91531146452044 | 140.91531146452044 | **−1.589** | sticky_eos_batched_readback | 7.045 | 23.074 |
| 2 | （行なし） | — | — | — | — | — | 提案失敗 | — | — |
| 3（延長） | `42abc665-0d13-47c6-8778-a27f050695b8` | `a07f3443-…` | 0 | 0.0 | 0.0 | — | fused_residual_decode | 6.790 | 12.906 |
| 4（延長） | `6141396b-ae97-4760-a253-c23071bb6262` | `a07f3443-…` | 0 | 0.0 | （なし） | — | fused_bf16_epilogues | 5.533（rejected） | — |

各世代の詳細：

- **Gen 1**：採用行とその実際の親（`parent_id` で結合した Gen 0）は、どちらも `combined_score` と `public_metrics.decode_tok_s` が一致していた。ただし子の値は親より 1.589 tok/s（約 1.1%）低い。改善ではない。
- **Gen 2**：4 回のパッチ試行すべてが `SEARCH text not found in editable regions` で、プログラム行はできなかった（`gen_2/failure.json` と各 `attempts/.../metadata.json`）。
- **Gen 3**：フル評価の結果は `Candidate token match rate is below 0.98.`（精度ゲートで不正解）。
- **Gen 4**：precheck で拒否された（`results_missing`）。

評価ログ：

- 各世代の `run3/shinka/gen_{0,1,3}/results/job_log.out`（`Evaluation wall time`）。
- precheck の時間は `run3/shinka/evolution_run.log` の `Precheck gen`。

### 保存プロンプトの確認

成功セクションは、改善がない状態と整合して出ていなかった。

- 確認対象：Gen 2 の 4 件、Gen 3 の 3 件、Gen 4 の 1 件の `shinka/gen_N/attempts/novelty_X/resample_Y/patch_Z/headless_prompt.md`。
- 原本との照合：Gen 2 の 4 件は、それぞれ `shinka/headless_prompts/prompt_*.md` の原本とバイト単位で一致した。
  - `resample_1/patch_1` = `prompt_22f32bc3…`
  - `resample_1/patch_2` = `prompt_14d7d17c…`
  - `resample_2/patch_1` = `prompt_419472cd…`
  - `resample_2/patch_2` = `prompt_6a820ddb…`
- 応答：いずれも同じディレクトリに空でない `llm_response.txt` がある。
- 内容：System Instructions 部分（`# Previous Messages` より前）には、すべて `## Recent failures to avoid` があった。`## Recent successes to build on` はどれにもなかった。
- 解釈：正の差分がある correct=1 の変異が DB に 1 件もないため、T1 の実装はこの節を出力しない。この動作は仕様どおり。成功ボードの転記対象は存在しない。

### 失敗理由

1. Gen 1 の採用変異 `e068d075-…` は親 `a07f3443-…` より 1.589 tok/s 遅く、PASS 条件である「Gen 1 の正の改善」を満たさなかった。
2. 延長の 2 世代（Gen 3：精度ゲートで不正解、Gen 4：precheck で拒否）でも改善はなく、Gen 2 以降のプロンプトに成功セクションは出なかった。成功ボードの実機での伝搬は観測できていない。

run4 でも同じく Gen 1 の改善がなかった。この 2 回では PASS 用の行を置けなかった。PASS 用の行は run5 の結果から記入している（冒頭）。

## 成果物の場所（全試行）

実走成果物（run3、run4、run5、各 setup/launch ログ）はすべて作業コピーの `task/qwen_backbone/results/success_board_audit/` に残した（ローカルの `.gitignore` で追跡対象外）。追跡対象の変更はこのノート 1 ファイルだけで、評価器、精度ゲート、失敗引き継ぎ、SQLite 関連ファイルには触れていない。

## Supervisor ruling (2026-12-09, after the swarm closed)
- The 2-char mismatch is an audit-script bug, not an implementation defect. T1 documents and unit-tests a whole-line cap of 200 chars (prefix INCLUDING the "- " marker); the verify script computed its expected line from the prefix WITHOUT "- " and then added "- ", expecting 202. The implementation's produced line (200 chars) is the correct behaviour. Correcting the verify expectation to the truncated 200-char form makes the final check pass; the quoted section above is verbatim from the real prompt.
- STATUS=PASS stands. Notes merged to main from the T2 worktree.
