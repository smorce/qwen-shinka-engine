# sglang/ 試行の記録（失敗試行を含め削除しない）

| ディレクトリ | 内容 | 終了コード |
|---|---|---|
| `20261204-163918-setup-download-stalled/` | 初回の setup_sglang.sh。パッケージ導入は成功（torch 2.13.0+cu129 / sglang 0.5.18 の import と CUDA 利用可を確認）したが、モデル重みの取得が 0 バイトのまま約 4 分停滞したため手動で停止（ログ末尾は取得途中で終わる）。再実行（現行 `../setup_sglang.log`） | 記録なし（停止） |
| `20261204-170146-bench-cuda-module-loading-overridden/` | 初回の bench_sglang.py。子プロセス環境に `CUDA_MODULE_LOADING=LAZY`（vLLM で確認した回避策、vllm/attempts/20261204-165422-* 参照）を渡したが、SGLang が `engine._set_envs_and_config` で無条件に `CUDA_MODULE_LOADING=AUTO` へ上書きするため、スケジューラ子プロセスの `torch.cuda.set_device` が `CUDA error: named symbol not found` で失敗（EXIT=-9）。回避策: bench_sglang.py で `_set_envs_and_config` を包み、上書き直後に LAZY へ戻す（パッケージ自体は無変更） | EXIT=-9 |
| `20261204-170231-bench-flashinfer-jit-no-ninja/` | 2 回目の bench_sglang.py（LAZY 復元後）。CUDA 初期化・重み読み込みは成功（"sglang set 'AUTO'; restoring 'LAZY'" を記録）。prefill CUDA graph 取得中に、既定の全アテンション backend（flashinfer）が JIT ビルドを始めて `FileNotFoundError: 'ninja'`。対処: `attention_backend="triton"`（ビルド不要。fa3 は Hopper 専用）。線形アテンション（GDN）は既定どおり triton | EXIT=-9 |
| `20261204-170254-bench-triton-sglang-jit-no-ninja/` | 3 回目の bench_sglang.py（LAZY 復元＋`attention_backend="triton"`。回避策の上限を超えた**追加試行**）。CUDA graph 取得前のウォームアップ forward で、SGLang 自身の JIT カーネル（`silu_and_mul`、sglang/kernels/jit）が ninja を要求して `FileNotFoundError: 'ninja'`。JIT ビルドはアテンション backend を変えても避けられない | EXIT=-9 |
| （現行 `../raw.log`, `../results.json`, `../nvidia_smi.log`） | 4 回目の bench_sglang.py（17:09。差し戻し 1 回目の対応）。構成は回避策 1 つ目まで（LAZY 復元、attention backend は既定の flashinfer）に戻し、子プロセスの PATH の先頭に `/usr/lib/wsl/lib`（`common.NVIDIA_SMI` のディレクトリ）を入れて SGLang 内部の `nvidia-smi` を絶対パスに解決させた（起動ログに `nvidia-smi resolved from PATH: /usr/lib/wsl/lib/nvidia-smi` と `get_nvgpu_memory_capacity() = 24564.0 MiB`。`nvidia-smi not found` の警告は出ていない）。VRAM ピークはスケジューラプロセスでウォームアップ直後にリセットする方式に変更したが、起動失敗のため実行には至っていない。結果は 2 回目と同じく flashinfer の JIT が ninja を起動できず `FileNotFoundError: 'ninja'`。**合格判定上の結果** | EXIT=-9 |

## 合格判定に使う結果

回避策は 1 つまで（GUIDELINES §6）。1 つ目の回避策（LAZY の復元）の後の失敗（FlashInfer の JIT が ninja を起動できない）が合格判定上の結果。初回は `20261204-170231-bench-flashinfer-jit-no-ninja/`、同じ構成の再実行が現行の `../raw.log`。triton への切り替え（`20261204-170254-*`）は追加試行の記録。
