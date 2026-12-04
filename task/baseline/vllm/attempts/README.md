# vllm/ 試行の記録（失敗試行を含め削除しない）

| ディレクトリ | 内容 | 終了コード |
|---|---|---|
| `20261204-160918-setup-network-timeout/` | 初回の setup_vllm.sh。`nvidia-cusolver-cu12` のホイール取得が uv 既定の HTTP タイムアウト（30s）で失敗。対処: setup_*.sh に `UV_HTTP_TIMEOUT=300` を追加 | EXIT=1 |
| `20261204-161131-setup-interrupted/` | 2 回目の setup_vllm.sh。作業者の操作ミス（誤って同時実行中の SGLang 導入と一緒にプロセスを停止）で中断。ログは途中まで | 記録なし（中断） |
| `20261204-163918-setup-download-stalled/` | 3 回目の setup_vllm.sh。パッケージ導入は成功（torch 2.13.0+cu129 / vllm 0.32.0 の import と CUDA 利用可を確認）したが、モデル重みの取得が 335MB で約 2 分以上停滞したため手動で停止（ログ末尾は取得途中で終わる）。再実行（現行 `../setup_vllm.log`） | 記録なし（停止） |
| `20261204-164928-bench-torchcodec-cuda13/` | 初回の bench_vllm.py。`import vllm` の途中で torchcodec 1.0.0（PyPI 既定、CUDA 13 向け）が `libnvrtc.so.13` を読めず OSError（vLLM は ImportError/RuntimeError しか捕捉しない）。results.json は親が書いた status=failed。同梱の setup_vllm.log はその時点の導入ログ（EXIT=0）。回避策: requirements-vllm.txt の torchcodec を `0.15.0+cu129`（SGLang 側と同じ）に固定して setup_vllm.sh を再実行 | EXIT=1 |
| `20261204-165422-bench-cuda-symbol-not-found/` | 2 回目の bench_vllm.py（torchcodec 修正後）。EngineCore の初期化で `torch.accelerator.get_memory_info` が `CUDA error: named symbol not found` で失敗。切り分け: 同じ venv で `torch.ones(4,device="cuda")` も同じエラー。`CUDA_MODULE_LOADING=EAGER` で再現、`CUDA_MODULE_LOADING=LAZY` では演算・`mem_get_info` とも成功（ドライバ 528.24 = CUDA 12.0 は遅延読み込みが既定でないため、CUDA 12.9 でビルドされた全カーネルを起動時に読もうとして失敗すると判断）。回避策: bench_*.py の子プロセス環境に `CUDA_MODULE_LOADING=LAZY` を明示 | EXIT=1 |
| `20261204-165751-bench-flashinfer-jit-no-ninja/` | 3 回目の bench_vllm.py（`CUDA_MODULE_LOADING=LAZY` 適用後）。CUDA は動作し、モデル読み込み・torch.compile・CUDA graph 取得・KV キャッシュ確保（16.96 GiB）まで成功。その後の起動時サンプラーウォームアップで FlashInfer の `top_k_top_p` を JIT ビルドしようとして `FileNotFoundError: 'ninja'`（venv の bin が PATH に無い）。対処: 子プロセス環境に `VLLM_USE_FLASHINFER_SAMPLER=0`（PyTorch 実装のサンプラーを使う。計測は greedy で fused サンプラーの対象外） | EXIT=1 |
| `20261204-170001-bench-no-generation-config/` | 4 回目の bench_vllm.py（`VLLM_USE_FLASHINFER_SAMPLER=0` 適用後）。エンジン起動に成功（`engine ready in 87.2s`）。その直後、ベンチ側の不具合（スナップショットに無い generation_config.json を読もうとした）で FileNotFoundError。修正: EOS 集合を config.json（本体と text_config）∪ tokenizer.eos_token_id から取り、hf/results.json の eos_token_ids と一致することを assert | EXIT=1 |
| （現行 `../raw.log`, `../results.json`, `../nvidia_smi.log`） | 5 回目の bench_vllm.py（17:00 実行）。成功。512/4096/32768 各 5 試行（ウォームアップ 2 回の後）。注: 実行開始後、bench_vllm.py から古いコメント 1 行（EOS 集合の説明の重複）だけを削除した。コードの動作は変えていない | EXIT=0 |
