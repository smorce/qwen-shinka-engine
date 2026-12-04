# Qwen3.5-0.8B 推論ベースライン（HF Transformers / vLLM / SGLang）

作成: 2026-12-04（差し戻し 1 回目を反映して改訂）。数値はすべて `results.json` からの転記（小数第 2 位で丸め。prefill は第 1 位）。

回避策は 1 つまで（GUIDELINES §6）。合格判定に使うのは `hf/results.json`（実測）と、1 つ目の回避策の後の結果（起動失敗）を記した `vllm/results.json`・`sglang/results.json`。
vLLM の実測値は上限を超えた追加の回避策で得たもので、**参考記録**（`vllm/reference/results.json`）として別に載せる。

## 結果の要約

| エンジン | 状態 | results.json |
|---|---|---|
| HF Transformers | 実測済み（512/4096/32768 各 5 試行） | `hf/results.json` |
| vLLM | **未達（起動失敗）**。参考: 追加の回避策で 512/4096/32768 各 5 試行を実測 | `vllm/results.json`（`status: failed`、理由と試行を記載）。参考記録は `vllm/reference/results.json`（`status: ok`） |
| SGLang | **未達（起動失敗）** | `sglang/results.json`（`status: failed`、理由と試行を記載） |

## 共通の計測条件（3 エンジンで同一）

- モデル: `Qwen/Qwen3.5-0.8B`、リビジョン `2fc06364715b967f1860aea9cf38778875588b17`（`common.MODEL_REVISION`）。テキストのみ
- bfloat16、バッチ 1、greedy、新規 128 トークン固定。EOS では止めないが EOS のロジットは変えない（HF: `generation_config.eos_token_id=None`、vLLM: `ignore_eos=True`）。EOS 集合は `[248044, 248046]`（bench_vllm.py / bench_sglang.py は hf/results.json と一致することを assert）
- 入力: `common.build_prompt` が作る、ちょうど 512 / 4096 / 32768 トークンのプロンプト（`prompts.json`。chat template なし）。vLLM にはトークン ID 列をそのまま渡す
- 各入力長でウォームアップ 2 回のあと計測 5 試行。TTFT とデコード tok/s は中央値と IQR（`common.summarize`、quantiles inclusive）
- TTFT = 開始から 1 トークン目を受け取るまで。デコード tok/s = 127 / (total − TTFT)（`common.trial_metrics`）
- ピーク VRAM は推論を行う GPU プロセスの torch アロケータで、ウォームアップ直後に `synchronize()` → `reset_peak_memory_stats()`、計測後に `max_memory_allocated()` / `max_memory_reserved()` を取る。HF は自プロセス、vLLM は GPU ワーカー（`vllm/bench_vllm_worker_ext.py` を `worker_extension_cls` で混ぜ込み `collective_rpc` で呼ぶ）、SGLang はスケジューラプロセス（`Engine.collective_rpc` で呼ぶ。起動失敗のため未実行）
- 計測中は `nvidia-smi --query-compute-apps` を 1 秒ごとに照会し、生出力を各 `nvidia_smi.log` へ逐次追記・flush している
- HF Hub は認証なしで取得した（`HF_TOKEN` などを unset、`HF_HUB_DISABLE_IMPLICIT_TOKEN=1`、トークンファイルの無い専用 `HF_HOME`）。計測は `HF_HUB_OFFLINE=1` で行った

## 実測値

vLLM 列は**参考記録**（`vllm/reference/results.json`。合格判定上は未達）。SGLang は未達。

### TTFT [ms]（中央値 / IQR / 試行数）

| 入力長 | HF | vLLM（参考） | SGLang |
|---|---|---|---|
| 512 | 54.29 / 1.88 / 5 | 29.43 / 0.16 / 5 | 未達 |
| 4096 | 205.47 / 14.37 / 5 | 57.63 / 1.00 / 5 | 未達 |
| 32768 | 1959.17 / 110.25 / 5 | 596.26 / 3.65 / 5 | 未達 |

### デコード [tok/s]（中央値 / IQR / 試行数）

| 入力長 | HF | vLLM（参考） | SGLang |
|---|---|---|---|
| 512 | 39.36 / 1.17 / 5 | 408.39 / 2.98 / 5 | 未達 |
| 4096 | 38.89 / 0.65 / 5 | 392.45 / 3.53 / 5 | 未達 |
| 32768 | 38.26 / 1.65 / 5 | 342.92 / 1.00 / 5 | 未達 |

### Prefill [tok/s]（参考、中央値）と VRAM ピーク（torch allocated / reserved MiB、計測区間のみ）

| 入力長 | HF prefill | vLLM prefill（参考） | HF VRAM | vLLM VRAM（参考） |
|---|---|---|---|---|
| 512 | 9431.2 | 17399.4 | 1526.27 / 1548.00 | 19345.36 / 19406.00 |
| 4096 | 19934.8 | 71068.7 | 1961.58 / 2058.00 | 19453.73 / 19618.00 |
| 32768 | 16725.4 | 54955.8 | 5452.96 / 6072.00 | 19453.73 / 19618.00 |

ピークの取り方（リセットの時点と統計の種類）はそろえたが、vLLM の値には起動時に先に確保する KV キャッシュ（`gpu_memory_utilization=0.8`、Available KV cache memory 17.4 GiB。`vllm/reference/raw.log`）と CUDA graph のメモリが含まれる。そのため入力長にほとんど依存せず、HF の値（必要な分だけ確保）とは意味が違う。

### 出力の一致

- HF・vLLM（参考）とも、5 試行の出力トークン列は試行間で同一（`outputs_identical_across_trials: true`）
- vLLM（参考）の 1 試行目の出力文字列と HF の比較（`output_text_trial0_equals_hf`）: 4096 は一致、512 と 32768 は不一致。bf16 のカーネル差による greedy の分岐とみられ、出力は破綻していない
- 計測中に他の compute プロセスが検出された照会は HF・vLLM（参考）の全入力長で 0 回（`polls_with_other_compute_apps`）。vLLM（参考）と SGLang の実行前の `nvidia-smi` のプロセス欄にあったのは `/Xwayland`（種別 G）だけだった（`vllm/reference/raw.log`、`sglang/raw.log` の pre-run）。ただし WSL の `nvidia-smi` は compute プロセスを一覧に出さないことがあり（vLLM の自プロセスも `polls_listing_own_pid=0`）、**GPU 上の他プロセスによる干渉の有無は確認できなかった**。実行前の GPU 全体の使用量は約 1.9 GB だった（同 pre-run の Memory-Usage）

## エンジン固有の設定

- HF: transformers 5.26.0、`AutoModelForCausalLM`、`use_kernels=False`、`USE_HUB_KERNELS=NO`。詳細は `hf/results.json` の `config`
- vLLM 0.32.0（`LLMEngine`、V1）: `max_model_len=32896`、`max_num_seqs=1`、`enable_prefix_caching=False`（同じプロンプトを繰り返すため。有効だと 2 回目以降の prefill が省略される）、`gpu_memory_utilization=0.8`、マルチモーダル入力は 0。参考記録ではアテンションは FLASH_ATTN（自動選択）、torch.compile と CUDA graph は既定どおり
- SGLang 0.5.18（`sglang.Engine`）: `context_length=32896`、`max_running_requests=1`、`disable_radix_cache=True`、アテンション backend は既定。子プロセスの PATH の先頭に `/usr/lib/wsl/lib` を入れ、SGLang 内部の `nvidia-smi` 呼び出しを絶対パス `/usr/lib/wsl/lib/nvidia-smi` に解決させた（`sglang/raw.log` の `nvidia-smi resolved from PATH: /usr/lib/wsl/lib/nvidia-smi` と `sglang get_nvgpu_memory_capacity() = 24564.0 MiB`。以前の試行で出ていた `nvidia-smi not found ... Falling back to torch.cuda.mem_get_info()` は出ていない）

## vLLM 未達の理由（`vllm/results.json` の `reason` と `workarounds_tried`）

1. 1 回目（`vllm/attempts/20261204-164928-bench-torchcodec-cuda13/`）: `import vllm` の途中で torchcodec 1.0.0（PyPI 既定、CUDA 13 向け）が `libnvrtc.so.13` を読めず OSError。回避策（1 つ目）: torchcodec を `0.15.0+cu129` に固定して venv を作り直した。
2. 2 回目（`vllm/attempts/20261204-165422-bench-cuda-symbol-not-found/`、`vllm/raw.log` はそのコピー）: EngineCore の初期化で `torch.accelerator.get_memory_info` が `CUDA error: named symbol not found` で失敗。同じ venv で `torch.ones(4, device="cuda")` も同じエラー。ドライバ 528.24（CUDA 12.0）上で CUDA 12.9 ビルドの torch を既定のモジュール読み込みで使うと CUDA 演算が全て失敗する。**回避策の上限に達したため、ここが合格判定上の結果**。
3. 以降は上限を超えた追加試行（参考記録）: `CUDA_MODULE_LOADING=LAZY` → 起動時サンプラーで FlashInfer の JIT が ninja を起動できず失敗 → `VLLM_USE_FLASHINFER_SAMPLER=0`（計測は greedy なので fused サンプラーはもともと使われない）→ ベンチ側の不具合を修正 → 計測成功。VRAM ピークの取り方を HF にそろえて再実測したものが `vllm/reference/`。

## SGLang 未達の理由（`sglang/results.json` の `reason` と `workarounds_tried`）

1. 1 回目（`sglang/attempts/20261204-170146-bench-cuda-module-loading-overridden/`）: スケジューラの `torch.cuda.set_device` が `CUDA error: named symbol not found` で失敗（vLLM の 2 回目と同じ原因）。子プロセス環境に `CUDA_MODULE_LOADING=LAZY` を渡しても、SGLang が起動時に `AUTO` へ無条件に上書きする。回避策（1 つ目）: ベンチ側で上書き直後に LAZY へ戻す → CUDA の初期化は成功した。
2. 2 回目（`sglang/attempts/20261204-170231-bench-flashinfer-jit-no-ninja/`）と、同じ構成の再実行（`sglang/raw.log`）: 重み読み込み・KV キャッシュ確保の後、prefill CUDA graph 取得中に既定の全アテンション backend（flashinfer）が JIT ビルドを始め、`FileNotFoundError: [Errno 2] No such file or directory: 'ninja'` でスケジューラが停止。venv の bin が PATH に無く、システムの nvcc は `/usr/bin/nvcc` = CUDA 12.0 で torch の CUDA 12.9 と版が合わない。**回避策の上限に達したため、ここが合格判定上の結果**。
3. 追加試行（`sglang/attempts/20261204-170254-bench-triton-sglang-jit-no-ninja/`）: `attention_backend="triton"` に切り替えたが、SGLang 自身のカーネル（`silu_and_mul` など、sglang/kernels/jit）も初回実行時に JIT ビルドするため、同じく `'ninja'` 不在で停止した。
   - 試していない次の手: JIT ツールチェーンの用意（venv の `bin/ninja` を PATH に入れ、CUDA 12.9 の nvcc とヘッダを `CUDA_HOME` に設定する）。

## 環境の版数

| 項目 | HF | vLLM | SGLang |
|---|---|---|---|
| GPU | NVIDIA GeForce RTX 4090（24564 MiB） | 同左 | 同左 |
| ドライバ / CUDA（nvidia-smi） | 528.24 / 12.0（WSL2、更新していない） | 同左 | 同左 |
| OS | Linux 6.18.58.1-microsoft-standard-WSL2、glibc 2.39 | 同左 | 同左 |
| Python | 3.12.3 | 3.12.3 | 3.12.3 |
| torch（CUDA ランタイム） | 2.7.1+cu118（11.8） | 2.13.0+cu129（12.9） | 2.13.0+cu129（12.9） |
| transformers | 5.26.0 | 5.19.0 | 5.12.1 |
| エンジン本体 | — | vllm 0.32.0+cu129（GitHub リリースのホイール） | sglang 0.5.18、sglang-kernel 0.4.6.post1+cu129 |
| 主な関連パッケージ | — | flashinfer-python 0.7.0.post1、triton 3.7.1、torchcodec 0.15.0+cu129 | flashinfer-python 0.6.17、torchcodec 0.15.0+cu129 |
| 依存の固定 | `requirements-hf.txt` | `vllm/requirements-vllm.txt` | `sglang/requirements-sglang.txt`、`sglang/overrides-sglang.txt` |
| venv の構築 | `setup_hf.sh`（uv venv） | `vllm/setup_vllm.sh`（uv venv） | `sglang/setup_sglang.sh`（uv venv） |

出典: `hf/results.json` と `vllm/reference/results.json` の `env`（同じ venv）、`vllm/results.json`・`sglang/results.json` の `env`（手書き。出典は各 `setup_*.log` と requirements）と各 `setup_*.log`。

vLLM と SGLang は CUDA 13 向けの既定ビルドを使わず、CUDA 12.9 ビルドを CUDA のマイナーバージョン互換で動かしている。torchcodec は PyPI の 1.0.0 が CUDA 13 向け（`libnvrtc.so.13`）で import できなかったため、cu129 ビルドに固定した（vLLM 側。`vllm/attempts/README.md`）。

## 生ログの一覧

### HF（`hf/`。今回は変更していない）
- `hf/raw.log`、`hf/nvidia_smi.log`、`hf/results.json`、`hf/setup_hf.log`
- 過去の試行: `hf/attempts/`（一覧は `hf/attempts/README.md`）

### vLLM（`vllm/`）
- 合格判定: `vllm/results.json`（status=failed）、`vllm/raw.log`・`vllm/nvidia_smi.log`（`vllm/attempts/20261204-165422-bench-cuda-symbol-not-found/` の同名ファイルのバイト同一コピー）、`vllm/setup_vllm.log`（導入は EXIT=0）
- 参考記録: `vllm/reference/raw.log`、`vllm/reference/nvidia_smi.log`、`vllm/reference/results.json`（EXIT=0）
- 試行（一覧と内容は `vllm/attempts/README.md`）
  - `vllm/attempts/20261204-160918-setup-network-timeout/setup_vllm.log`
  - `vllm/attempts/20261204-161131-setup-interrupted/setup_vllm.log`
  - `vllm/attempts/20261204-163918-setup-download-stalled/setup_vllm.log`
  - `vllm/attempts/20261204-164928-bench-torchcodec-cuda13/`（`raw.log`、`results.json`、`nvidia_smi.log`、`setup_vllm.log`）
  - `vllm/attempts/20261204-165422-bench-cuda-symbol-not-found/`（`raw.log`、`results.json`、`nvidia_smi.log`）
  - `vllm/attempts/20261204-165751-bench-flashinfer-jit-no-ninja/`（`raw.log`、`results.json`、`nvidia_smi.log`）
  - `vllm/attempts/20261204-170001-bench-no-generation-config/`（`raw.log`、`results.json`、`nvidia_smi.log`）
  - `vllm/attempts/20261204-170026-bench-ok-gpu-wide-vram/`（`raw.log`、`results.json`、`nvidia_smi.log`。VRAM の取り方が HF と違うため取り下げた計測）

### SGLang（`sglang/`）
- 合格判定: `sglang/raw.log`、`sglang/nvidia_smi.log`、`sglang/results.json`（status=failed）、`sglang/setup_sglang.log`（導入は EXIT=0）
- 試行（一覧と内容は `sglang/attempts/README.md`）
  - `sglang/attempts/20261204-163918-setup-download-stalled/setup_sglang.log`
  - `sglang/attempts/20261204-170146-bench-cuda-module-loading-overridden/`（`raw.log`、`results.json`、`nvidia_smi.log`）
  - `sglang/attempts/20261204-170231-bench-flashinfer-jit-no-ninja/`（`raw.log`、`results.json`、`nvidia_smi.log`）
  - `sglang/attempts/20261204-170254-bench-triton-sglang-jit-no-ninja/`（`raw.log`、`results.json`、`nvidia_smi.log`。追加試行）

## 再現手順

```bash
cd task/baseline
./vllm/setup_vllm.sh > vllm/setup_vllm.log 2>&1
"$PWD/vllm/.venv-vllm/bin/python" vllm/bench_vllm.py --out-dir vllm/reference   # 参考記録（追加の回避策を含む構成）
./sglang/setup_sglang.sh > sglang/setup_sglang.log 2>&1
"$PWD/sglang/.venv-sglang/bin/python" sglang/bench_sglang.py   # 現状は上記の理由で起動に失敗する
```
