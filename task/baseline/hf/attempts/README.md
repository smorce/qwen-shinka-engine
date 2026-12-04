# hf/ 試行の記録（失敗試行を含め削除しない）

| ディレクトリ | 内容 | 終了コード |
|---|---|---|
| `20261204-122223-initial-load-failure/` | 初回のモデルロード失敗（Hub カーネル `kernels-community/fla` をオフラインで解決できず ValueError）。生ログは末尾 30 行のみ回収、終了コードは欠落（README.md 参照） | 欠落 |
| `20261204-122850-initial-load-failure-repro/` | 上記失敗の再現（完全ログ・終了コード付き） | EXIT=1 |
| `20261204-122942-1029357-0/` | 初回の実測（12:24 実行、Hub リビジョン未固定・main→2fc0636 に解決）。退避後の raw.log / results.json | EXIT=0 |
| `20261204-122955-1030013-0/` | リビジョン固定後の初回。`config._commit_hash` が transformers 5 で None のため確認の assert で失敗（raw.log のみ） | EXIT=1 |
| `20261204-123143-1035015-0/` | リビジョン固定・線形アテンション実装の追跡・計測中の compute-apps 要約を入れた実測（EXIT=0）。自プロセスの行が nvidia-smi に出たため、自 pid と他プロセスを分ける要約に直して再計測 | EXIT=0 |
| `20261204-123620-1048018-0/` | 12:31 実行の実測（EXIT=0）。EOS 無視を `min_new_tokens=128` で行っていたため差し戻し: これは EOS のロジットを −∞ にして greedy の選択を変える。EOS 停止だけを外す方式に直して再計測 | EXIT=0 |
| `20261204-151021-1208742-0/` | 12:36 実行の実測（EXIT=0、`generation_config.eos_token_id=None` で EOS 停止のみ外す方式）。T1 修正前の版: `reset_peak_memory_stats` がウォームアップ前、計測中の nvidia-smi 生出力はメモリ（results.json）のみ。修正後の再計測（15:10）の開始時に bench_hf.py が退避 | EXIT=0 |
| `20261204-122422-setup/` | 12:24 の setup_hf.sh ログ（旧 `../setup_hf.log`） | EXIT 記録なし（成功） |
| `20261204-145541-setup-download-stall/` | 別作業コピーで .venv-hf を新規構築した際の setup_hf.sh。モデル重み（約 1.6GB）の取得が 1.07GB で約 7 分停滞したため手動で停止（Terminated, EXIT=143）。`HF_HUB_DOWNLOAD_TIMEOUT=60` を付けて再実行し成功（現行 `../setup_hf.log`、EXIT=0） | EXIT=143 |
| （現行 `../raw.log`, `../results.json`, `../nvidia_smi.log`） | 最新の実測（15:10 実行）。修正 2 点: (a) `torch.cuda.synchronize()` と `torch.cuda.reset_peak_memory_stats()` をウォームアップ完了後・計測ループ直前に移動（VRAM ピークは計測試行のみが対象、results.json `vram_peak_scope`）。(b) 計測中の `nvidia-smi --query-compute-apps` 生出力を `../nvidia_smi.log` へ照会ごとに追記・flush・fsync（事前・事後の照会も記録） | EXIT=0 |

注: 修正後も VRAM ピーク値は修正前と同値（512: 1526.3, 4096: 1961.6, 32768: 5453.0 MiB）。ウォームアップと計測が同じ入力・同じ生成長のため、ピークを取る範囲を変えても最大値が変わらないのは想定どおり。
## 他 GPU プロセスの記録（nvidia-smi --query-compute-apps）

- 初回の実測（`20261204-122942-1029357-0`）: 事前照会では他の計算プロセスは表示されなかった（0 件）。計測中の照会では
  512 トークンで 1 回（12:24:49）、32768 トークンで 1 回（12:25:52）`1, /llama-server, [N/A]` が検出され、
  GPU メモリ使用量は `[N/A]`（WSL では取得できない）だった。4096 トークンでは検出なし。
- 12:31 実行の実測（`20261204-123620-1048018-0`）: 事前照会 0 件。計測中は 32768 トークンで 1 回（12:33:05）`1, /llama-server, [N/A]`
  を検出、512・4096 では検出なし。詳細は results.json の各文脈長の `nvidia_smi_compute_apps_during_summary`。
- WSL の nvidia-smi は計算プロセスの列挙が不安定で（自プロセスが表示される回とされない回がある）、メモリ使用量は常に `[N/A]`。
  そのため「検出されなかった」は「存在しなかった」ことを保証しない。
- 最新の実測（現行 `../results.json`、12:36 実行）: 事前照会 0 件。計測中は 3 文脈長とも他プロセスの検出なし（自プロセスは毎回表示）。
- 最新の実測（15:10 実行、現行 `../results.json`・`../nvidia_smi.log`）: 事前照会 0 件。計測中は 3 文脈長とも他プロセスの検出なし（自プロセスは全照会で表示）。生出力は `../nvidia_smi.log`。
