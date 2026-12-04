# sglang/ 試行の記録（失敗試行を含め削除しない）

| ディレクトリ | 内容 | 終了コード |
|---|---|---|
| `20261204-163918-setup-download-stalled/` | 初回の setup_sglang.sh。パッケージ導入は成功（torch 2.13.0+cu129 / sglang 0.5.18 の import と CUDA 利用可を確認）したが、モデル重みの取得が 0 バイトのまま約 4 分停滞したため手動で停止（ログ末尾は取得途中で終わる）。再実行（現行 `../setup_sglang.log`） | 記録なし（停止） |
| `20261204-170146-bench-cuda-module-loading-overridden/` | 初回の bench_sglang.py。子プロセス環境に `CUDA_MODULE_LOADING=LAZY`（vLLM で確認した回避策、vllm/attempts/20261204-165422-* 参照）を渡したが、SGLang が `engine._set_envs_and_config` で無条件に `CUDA_MODULE_LOADING=AUTO` へ上書きするため、スケジューラ子プロセスの `torch.cuda.set_device` が `CUDA error: named symbol not found` で失敗（EXIT=-9）。回避策: bench_sglang.py で `_set_envs_and_config` を包み、上書き直後に LAZY へ戻す（パッケージ自体は無変更） | EXIT=-9 |
| `20261204-170231-bench-flashinfer-jit-no-ninja/` | 2 回目の bench_sglang.py（LAZY 復元後）。CUDA 初期化・重み読み込みは成功（"sglang set 'AUTO'; restoring 'LAZY'" を記録）。prefill CUDA graph 取得中に、既定の全アテンション backend（flashinfer）が JIT ビルドを始めて `FileNotFoundError: 'ninja'`。対処: `attention_backend="triton"`（ビルド不要。fa3 は Hopper 専用）。線形アテンション（GDN）は既定どおり triton | EXIT=-9 |
| （現行 `../raw.log`, `../results.json`, `../nvidia_smi.log`） | 3 回目の bench_sglang.py（LAZY 復元＋`attention_backend="triton"`）。CUDA graph 取得前のウォームアップ forward で、SGLang 自身の JIT カーネル（`silu_and_mul`、sglang/kernels/jit）が ninja を要求して `FileNotFoundError: 'ninja'`。JIT ビルドはアテンション backend を変えても避けられない。回避策の上限を超えたためここで打ち切り、results.json を status=failed（理由・試した回避策・試していない次の手を追記）とした | EXIT=-9 |
