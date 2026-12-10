# FINAL_BENCH: HF・土台・最終の比較（同日・同一GPU）

セッション `20261210-094227-0f0c66f8`／2026-12-10T09:42:27+09:00 〜 2026-12-10T10:28:01+09:00／GPU NVIDIA GeForce RTX 4090（GPU-b0424bf3-be16-c45e-9bfb-de8d6094b8ae, 24564 MiB）／ドライバ 528.24／CUDA（nvidia-smi）12.0

| 対象 | 入力トークン | 経路／未測定理由 | TTFT 中央値 ms／IQR | decode 中央値 tok/s／IQR | prefill 中央値 tok/s | VRAM allocated／reserved MiB | HF 一致率 |
|---|---:|---|---:|---:|---:|---:|---:|
| HF transformers | 512 | 未測定・失敗: not measured: external interference: other compute processes ['1, /llama-server, [N/A], GPU-b0424bf3-be16-c45e-9bfb-de8d6094b8ae'] on GPU-b0424bf3-be16-c45e-9bfb-de8d6094b8ae before launch; waited from 2026-12-10T09:42:32+09:00 until the se…（全文は JSON）（[生ログ](raw/hf.log)） | — | — | — | — | — |
| HF transformers | 4,096 | 未測定・失敗: not measured: external interference: other compute processes ['1, /llama-server, [N/A], GPU-b0424bf3-be16-c45e-9bfb-de8d6094b8ae'] on GPU-b0424bf3-be16-c45e-9bfb-de8d6094b8ae before launch; waited from 2026-12-10T09:42:32+09:00 until the se…（全文は JSON）（[生ログ](raw/hf.log)） | — | — | — | — | — |
| HF transformers | 32,768 | 未測定・失敗: not measured: external interference: other compute processes ['1, /llama-server, [N/A], GPU-b0424bf3-be16-c45e-9bfb-de8d6094b8ae'] on GPU-b0424bf3-be16-c45e-9bfb-de8d6094b8ae before launch; waited from 2026-12-10T09:42:32+09:00 until the se…（全文は JSON）（[生ログ](raw/hf.log)） | — | — | — | — | — |
| 土台 (backbone) | 512 | 未測定・失敗: not measured: external interference: other compute processes ['1, /llama-server, [N/A], GPU-b0424bf3-be16-c45e-9bfb-de8d6094b8ae'] on GPU-b0424bf3-be16-c45e-9bfb-de8d6094b8ae before launch; waited from 2026-12-10T10:28:00+09:00 until the se…（全文は JSON）（[生ログ](raw/backbone.log)） | — | — | — | — | — |
| 土台 (backbone) | 4,096 | 未測定・失敗: not measured: external interference: other compute processes ['1, /llama-server, [N/A], GPU-b0424bf3-be16-c45e-9bfb-de8d6094b8ae'] on GPU-b0424bf3-be16-c45e-9bfb-de8d6094b8ae before launch; waited from 2026-12-10T10:28:00+09:00 until the se…（全文は JSON）（[生ログ](raw/backbone.log)） | — | — | — | — | — |
| 土台 (backbone) | 32,768 | 未測定・失敗: not measured: external interference: other compute processes ['1, /llama-server, [N/A], GPU-b0424bf3-be16-c45e-9bfb-de8d6094b8ae'] on GPU-b0424bf3-be16-c45e-9bfb-de8d6094b8ae before launch; waited from 2026-12-10T10:28:00+09:00 until the se…（全文は JSON）（[生ログ](raw/backbone.log)） | — | — | — | — | — |
| 最終 (final) | 512 | 未測定・失敗: not measured: external interference: other compute processes ['1, /llama-server, [N/A], GPU-b0424bf3-be16-c45e-9bfb-de8d6094b8ae'] on GPU-b0424bf3-be16-c45e-9bfb-de8d6094b8ae before launch; waited from 2026-12-10T10:28:00+09:00 until the se…（全文は JSON）（[生ログ](raw/final.log)） | — | — | — | — | — |
| 最終 (final) | 4,096 | 未測定・失敗: not measured: external interference: other compute processes ['1, /llama-server, [N/A], GPU-b0424bf3-be16-c45e-9bfb-de8d6094b8ae'] on GPU-b0424bf3-be16-c45e-9bfb-de8d6094b8ae before launch; waited from 2026-12-10T10:28:00+09:00 until the se…（全文は JSON）（[生ログ](raw/final.log)） | — | — | — | — | — |
| 最終 (final) | 32,768 | 未測定・失敗: not measured: external interference: other compute processes ['1, /llama-server, [N/A], GPU-b0424bf3-be16-c45e-9bfb-de8d6094b8ae'] on GPU-b0424bf3-be16-c45e-9bfb-de8d6094b8ae before launch; waited from 2026-12-10T10:28:00+09:00 until the se…（全文は JSON）（[生ログ](raw/final.log)） | — | — | — | — | — |

注:
- vLLM は再実行していない。2026-12-04 の task/baseline/vllm/reference/results.json を参考記録として引用する（同日・同一セッションの計測ではない）。
- 値は丸めずに保存する（表でのみ丸める）。要約は common.summarize（inclusive 四分位）で全 5 試行から求める。
- decode tok/s = 127 / ((total_ms − ttft_ms) / 1000)、prefill tok/s = 入力長 / (ttft_ms / 1000)。
- VRAM は torch.cuda.max_memory_allocated / max_memory_reserved の計測区間ピーク（MiB）。
- HF 一致率は同一文脈・同一試行番号の 128 個の出力 ID を位置ごとに比較した値。HF 自身は 1.0。
- 32768 で eager 経路のセルは「eagerフォールバック時の実測」。
- 干渉（他 compute プロセス検出・対象の重複実行）のあるセルは失敗扱いとし、数値は evidence に残す。
- 未測定・失敗セルの数値は 0 で埋めず null とする。
- 参照: vLLM 参考記録 `task/baseline/vllm/reference/results.json`（2026-12-04）、全試行と要約値は `FINAL_BENCH.json`、原データは `raw/`。
- nvidia-smi 可視性: unknown（詳細は各セルの smi_visibility）。
