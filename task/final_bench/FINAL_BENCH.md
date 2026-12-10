# FINAL_BENCH: HF・土台・最終の比較（同日・同一GPU）

セッション `20261210-110449-bb662f69`／2026-12-10T11:04:49+09:00 〜 2026-12-10T11:08:30+09:00／GPU NVIDIA GeForce RTX 4090（GPU-b0424bf3-be16-c45e-9bfb-de8d6094b8ae, 24564 MiB）／ドライバ 528.24／CUDA（nvidia-smi）12.0

状態 `complete`

| 対象 | 入力トークン | 経路／未測定理由 | TTFT 中央値 ms／IQR | decode 中央値 tok/s／IQR | prefill 中央値 tok/s | VRAM allocated／reserved MiB | HF 一致率 |
|---|---:|---|---:|---:|---:|---:|---:|
| HF transformers | 512 | hf_transformers | 50.17／2.68 | 38.8／0.3 | 10,205 | 1,526.3／1,548.0 | 1.0000 |
| HF transformers | 4,096 | hf_transformers | 207.78／6.23 | 37.5／1.2 | 19,713 | 1,961.6／2,058.0 | 1.0000 |
| HF transformers | 32,768 | hf_transformers | 1,925.16／26.77 | 38.5／0.2 | 17,021 | 5,453.0／6,074.0 | 1.0000 |
| 土台 (backbone) | 512 | static_graph | 129.86／4.22 | 210.6／0.7 | 3,943 | 1,992.1／2,110.0 | 0.0859 |
| 土台 (backbone) | 4,096 | static_graph | 311.15／12.10 | 210.6／1.3 | 13,164 | 2,372.2／2,544.0 | 1.0000 |
| 土台 (backbone) | 32,768 | eagerフォールバック時の実測 (eager_context_limit) | 2,819.13／16.64 | 42.8／1.0 | 11,623 | 5,409.3／7,066.0 | 0.8672 |
| 最終 (final) | 512 | static_graph | 57.79／0.85 | 321.3／3.0 | 8,859 | 3,430.7／3,722.0 | 0.0547 |
| 最終 (final) | 4,096 | static_graph | 240.91／7.48 | 323.1／1.0 | 17,002 | 3,810.6／4,150.0 | 0.5078 |
| 最終 (final) | 32,768 | eagerフォールバック時の実測 (eager_context_limit) | 2,829.13／43.14 | 42.4／1.0 | 11,582 | 6,848.9／8,666.0 | 0.8672 |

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
- nvidia-smi 可視性: visible（詳細は各セルの smi_visibility）。
