# Qwen3.5-0.8B 推論ベースライン（HF Transformers / vLLM / SGLang）

作成: 2026-12-04。数値はすべて各エンジンの `results.json` からの転記（小数第 2 位で丸め。prefill は第 1 位）。

## 結果の要約

| エンジン | 状態 | results.json |
|---|---|---|
| HF Transformers | 実測済み（512/4096/32768 各 5 試行） | `hf/results.json` |
| vLLM | 実測済み（512/4096/32768 各 5 試行） | `vllm/results.json`（`status: ok`） |
| SGLang | **未達（起動失敗）** | `sglang/results.json`（`status: failed`、理由と試した回避策を記載） |

## 共通の計測条件（3 エンジンで同一）

- モデル: `Qwen/Qwen3.5-0.8B`、リビジョン `2fc06364715b967f1860aea9cf38778875588b17`（`common.MODEL_REVISION`）。テキストのみ
- bfloat16、バッチ 1、greedy、新規 128 トークン固定。EOS では止めないが EOS のロジットは変えない（HF: `generation_config.eos_token_id=None`、vLLM: `ignore_eos=True`）。EOS 集合は `[248044, 248046]`（bench_vllm.py / bench_sglang.py は hf/results.json と一致することを assert）
- 入力: `common.build_prompt` が作る、ちょうど 512 / 4096 / 32768 トークンのプロンプト（`prompts.json`。chat template なし）。vLLM にはトークン ID 列をそのまま渡す
- 各入力長でウォームアップ 2 回のあと計測 5 試行。TTFT とデコード tok/s は中央値と IQR（`common.summarize`、quantiles inclusive）
- TTFT = 開始から 1 トークン目を受け取るまで。デコード tok/s = 127 / (total − TTFT)（`common.trial_metrics`）
- ピーク VRAM はウォームアップ後から測る（HF: `reset_peak_memory_stats()`。vLLM: ウォームアップ後に nvidia-smi の照会を開始）
- 計測中は `nvidia-smi --query-compute-apps` を 1 秒ごとに照会し、生出力を各 `nvidia_smi.log` へ逐次追記・flush している
- HF Hub は認証なしで取得した（`HF_TOKEN` などを unset、`HF_HUB_DISABLE_IMPLICIT_TOKEN=1`、トークンファイルの無い専用 `HF_HOME`）。計測は `HF_HUB_OFFLINE=1` で行った

## 実測値

### TTFT [ms]（中央値 / IQR / 試行数）

| 入力長 | HF | vLLM | SGLang |
|---|---|---|---|
| 512 | 54.29 / 1.88 / 5 | 31.38 / 0.71 / 5 | 未達 |
| 4096 | 205.47 / 14.37 / 5 | 59.43 / 2.54 / 5 | 未達 |
| 32768 | 1959.17 / 110.25 / 5 | 594.16 / 8.20 / 5 | 未達 |

### デコード [tok/s]（中央値 / IQR / 試行数）

| 入力長 | HF | vLLM | SGLang |
|---|---|---|---|
| 512 | 39.36 / 1.17 / 5 | 412.59 / 4.70 / 5 | 未達 |
| 4096 | 38.89 / 0.65 / 5 | 394.79 / 1.14 / 5 | 未達 |
| 32768 | 38.26 / 1.65 / 5 | 348.18 / 4.73 / 5 | 未達 |

### Prefill [tok/s]（参考、中央値）と VRAM

| 入力長 | HF prefill | vLLM prefill | HF VRAM ピーク（torch allocated / reserved MiB） | vLLM GPU 使用量ピーク（nvidia-smi memory.used MiB） |
|---|---|---|---|---|
| 512 | 9431.2 | 16314.4 | 1526.27 / 1548.00 | 21844 |
| 4096 | 19934.8 | 68922.5 | 1961.58 / 2058.00 | 22057 |
| 32768 | 16725.4 | 55150.0 | 5452.96 / 6072.00 | 22073 |

VRAM の 2 列は測っているものが違うので、そのまま比べられない。HF は自プロセスの torch アロケータのピーク。vLLM は GPU 全体の使用量で、vLLM が先に確保する KV キャッシュ（`gpu_memory_utilization=0.8`、16.96 GiB）、他プロセス、画面表示の分を含む。

### 出力の一致

- HF・vLLM とも、5 試行の出力トークン列は試行間で同一（`outputs_identical_across_trials: true`）
- vLLM の 1 試行目の出力文字列と HF の比較（`output_text_trial0_equals_hf`）: 4096 は一致、512 と 32768 は不一致。不一致は途中の言い回しの分岐（512 は "The northern river station measures" と "The station measures"、32768 は 500 文字目以降）。bf16 のカーネル差による greedy の分岐とみられ、出力は破綻していない
- 計測中に他の compute プロセスが検出された照会は HF・vLLM の全入力長で 0 回（`polls_with_other_compute_apps`）。ただし WSL の nvidia-smi はプロセス一覧を出さないことがあり、画面全体の表示では `/llama-server`（埋め込みサーバ）が GPU 上で動いていた（vllm/raw.log の pre-run nvidia-smi）

## エンジン固有の設定

- HF: transformers 5.26.0、`AutoModelForCausalLM`、`use_kernels=False`、`USE_HUB_KERNELS=NO`。詳細は `hf/results.json` の `config`
- vLLM 0.32.0（`LLMEngine`、V1）: `max_model_len=32896`、`max_num_seqs=1`、`enable_prefix_caching=False`（同じプロンプトを繰り返すため。有効だと 2 回目以降の prefill が省略される）、`gpu_memory_utilization=0.8`、マルチモーダル入力は 0。アテンションは FLASH_ATTN（自動選択）、torch.compile と CUDA graph は既定どおり
  - このドライバで動かすために子プロセスの環境変数を 2 つ足した。
    - `CUDA_MODULE_LOADING=LAZY`: 下の「SGLang 未達の理由」「vLLM の試行」を参照
    - `VLLM_USE_FLASHINFER_SAMPLER=0`: 起動時のサンプラーのウォームアップが FlashInfer の JIT ビルドで失敗するのを避ける。計測は greedy なので fused サンプラーはもともと使われない
- SGLang 0.5.18: 起動できず、計測値なし（下記）

## SGLang 未達の理由（`sglang/results.json` の `reason` と `workarounds_tried`）

1. 1 回目: スケジューラの `torch.cuda.set_device` が `CUDA error: named symbol not found` で失敗した。原因はドライバ 528.24（CUDA 12.0）上の CUDA 12.9 ランタイム。モジュールの遅延読み込み（LAZY）が既定でないため、起動時に全カーネルを読もうとして失敗する。vLLM 側で `CUDA_MODULE_LOADING=EAGER` なら再現し、`LAZY` なら回避できることを確かめた。SGLang は起動時に `CUDA_MODULE_LOADING=AUTO` へ無条件に上書きするので、ベンチ側で上書き直後に LAZY へ戻した → CUDA の初期化は成功した。
2. 2 回目: 既定の全アテンション backend（flashinfer）の JIT ビルドで `FileNotFoundError: 'ninja'`。`attention_backend="triton"` に変えた。
3. 3 回目: SGLang 0.5.18 は自前のカーネル（`silu_and_mul` など。パッケージ内の sglang/kernels/jit）も初回実行時に JIT ビルドするので、backend を変えても `'ninja'` 不在で停止した。システムの nvcc は `/usr/bin/nvcc` = CUDA 12.0 で、torch の CUDA 12.9 と版が合わない。回避策の上限（1 つ）をすでに超えていたため、ここで打ち切った。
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

出典: 各 `results.json` の `env`（SGLang は手書きの `env`。出典は `sglang/setup_sglang.log` と requirements）と各 `setup_*.log`。

vLLM と SGLang は CUDA 13 向けの既定ビルドを使わず、CUDA 12.9 ビルドを CUDA のマイナーバージョン互換で動かしている。torchcodec は PyPI の 1.0.0 が CUDA 13 向け（`libnvrtc.so.13`）で import できなかったため、cu129 ビルドに固定した（vLLM 側。`vllm/attempts/README.md`）。

## 生ログの一覧

### HF（`hf/`。今回は変更していない）
- `hf/raw.log`、`hf/nvidia_smi.log`、`hf/results.json`、`hf/setup_hf.log`
- 過去の試行: `hf/attempts/`（一覧は `hf/attempts/README.md`）

### vLLM（`vllm/`）
- `vllm/raw.log`、`vllm/nvidia_smi.log`、`vllm/results.json`、`vllm/setup_vllm.log`（実測、EXIT=0）
- 失敗した試行（一覧と内容は `vllm/attempts/README.md`）
  - `vllm/attempts/20261204-160918-setup-network-timeout/setup_vllm.log`
  - `vllm/attempts/20261204-161131-setup-interrupted/setup_vllm.log`
  - `vllm/attempts/20261204-163918-setup-download-stalled/setup_vllm.log`
  - `vllm/attempts/20261204-164928-bench-torchcodec-cuda13/`（`raw.log`、`results.json`、`nvidia_smi.log`、`setup_vllm.log`）
  - `vllm/attempts/20261204-165422-bench-cuda-symbol-not-found/`（`raw.log`、`results.json`、`nvidia_smi.log`）
  - `vllm/attempts/20261204-165751-bench-flashinfer-jit-no-ninja/`（`raw.log`、`results.json`、`nvidia_smi.log`）
  - `vllm/attempts/20261204-170001-bench-no-generation-config/`（`raw.log`、`results.json`、`nvidia_smi.log`）

### SGLang（`sglang/`）
- `sglang/raw.log`、`sglang/nvidia_smi.log`、`sglang/results.json`（status=failed）、`sglang/setup_sglang.log`（導入は EXIT=0）
- 失敗した試行（一覧と内容は `sglang/attempts/README.md`）
  - `sglang/attempts/20261204-163918-setup-download-stalled/setup_sglang.log`
  - `sglang/attempts/20261204-170146-bench-cuda-module-loading-overridden/`（`raw.log`、`results.json`、`nvidia_smi.log`）
  - `sglang/attempts/20261204-170231-bench-flashinfer-jit-no-ninja/`（`raw.log`、`results.json`、`nvidia_smi.log`）

## 再現手順

```bash
cd task/baseline
./vllm/setup_vllm.sh > vllm/setup_vllm.log 2>&1
"$PWD/vllm/.venv-vllm/bin/python" vllm/bench_vllm.py
./sglang/setup_sglang.sh > sglang/setup_sglang.log 2>&1
"$PWD/sglang/.venv-sglang/bin/python" sglang/bench_sglang.py   # 現状は上記の理由で起動に失敗する
```
