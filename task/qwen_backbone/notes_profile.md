# decode 1ステップの時間内訳の解釈（PROFILE.json より）

**要約**：文脈512・生成256の decode では、1ステップの壁時間 step_wall_ms = 23.76 ms のうち、GPU が実際にカーネルを実行している時間 step_gpu_total_ms は 5.24 ms（22.04%）しかなく、残り python_overhead_ms = 18.52 ms（77.96%）は Python の処理とカーネル起動（CPU 側）の上乗せで GPU が遊んでいる時間である。1ステップあたり kernel_launches = 2012 回の起動があり、起動1回あたりに換算すると約 9.21 µs の CPU 時間を費やしている計算になる。つまり現状の decode は GPU 計算律速ではなく、明確に起動律速（launch-bound）である。数値はすべて task/qwen_backbone/PROFILE.json（T0 で生成）からの引用で、再計測はしていない。

## 計測条件

| 項目 | 値 |
|---|---|
| モデル | Qwen/Qwen3.5-0.8B |
| モデル revision | `2fc06364715b967f1860aea9cf38778875588b17` |
| GPU | NVIDIA GeForce RTX 4090 |
| torch | 2.7.1+cu118（CUDA 11.8） |
| Python | 3.12.3 |
| allow_tf32 | false |
| 文脈長 / 生成長 | 文脈 512 トークン（ctx）、生成 256 トークン（max_new_tokens、decode_steps_per_run = 255） |
| 長文脈 | 文脈 4096 トークン（ctx_long） |
| 層構成 | GDN（Gated DeltaNet）18 層、Gated Attention 6 層 |
| サンプル数 | step_wall: 762、ctx4096 step_wall: 762 |
| ウォームアップ | あり。CUDA グラフ再生による内訳は 30 回のウォームアップ再生の後、100 回再生の中央値 |
| 計測方式（meta.method の要点） | `cuda_graph_event`。torch.profiler は動いたが、WSL2 上で CUPTI が初期化できず（CUPTI_ERROR_NOT_INITIALIZED）、デバイス側イベントが 0 件だった。代わりに、位置 512+128=640（256トークン生成の平均位置）まで進めた使い捨てキャッシュ上で decode 1ステップ（model.model の seq_len 1 入力＋隠れ状態のコピー）を CUDA グラフにキャプチャし、hook 位置に外部タイミングイベント（cudaEventRecordExternal）を埋め込んで再生し、領域ごとの GPU 実行時間を測った。kernel_launches はイベント無しのグラフ A の KERNEL ノード数＋ head の cudaGraphLaunch 1 回 |
| lm_head_source | `cuda_event`（3 回の decode_greedy で、head の記録グラフ再生を torch.cuda.Event で挟んだ中央値） |

注意：グラフ再生は GPU が連続で回るため、カーネル間の隙間が無く、クロックも上がった状態の値になる。したがって backbone_ms などの GPU 内訳は **下限値** と読むべきである。また step_wall_ms は bb の pre-hook で synchronize しているため、本番の非同期実行より同期分だけ長く、CPU と GPU の重なりも無い（参考：hook 無しの e2e_tok_s_median = 41.45 tok/s、参照値 41.89 との相対差 -1.04%）。

## 1ステップの内訳

割合はすべて step_wall_ms（23.76 ms）に対する比率。

| キー | 値 | step_wall_ms に対する割合 | 備考 |
|---|---:|---:|---|
| step_wall_ms | 23.76 ms | 100.00% | 1ステップの壁時間（中央値） |
| step_wall_p95_ms | 32.95 ms | 138.66% | 壁時間の p95 |
| step_gpu_total_ms | 5.24 ms | 22.04% | backbone＋コピー＋lm_head の GPU 実行時間 |
| backbone_ms | 4.73 ms | 19.90% | model.model 全体の GPU 時間 |
| gdn_ms | 2.06 ms | 8.68% | GDN 18 層（backbone の 43.61%） |
| attn_ms | 0.76 ms | 3.21% | Gated Attention 6 層 |
| ffn_ms | 0.83 ms | 3.50% | MLP 24 層 |
| norm_ms | 0.75 ms | 3.14% | input/post_attention_layernorm と最終 norm |
| embed_ms | 0.01 ms | 0.05% | embed_tokens |
| other_backbone_ms | 0.32 ms | 1.33% | backbone のうち上記以外（残差加算・rotary など） |
| lm_head_ms | 0.50 ms | 2.12% | 出力ヘッド（cuda_event） |
| python_overhead_ms | 18.52 ms | 77.96% | step_wall_ms − step_gpu_total_ms（GPU が遊んでいる時間の近似） |
| kernel_launches | 2012 回 | —（回数） | KERNEL ノード 2011＋head のグラフ起動 1 |
| cpu_launch_calls | PROFILE.json に無し | — | CUPTI 不可のため CPU 側の起動 API 呼び出し数は記録されていない |

GPU 時間だけで見ると、GDN が最大（2.06 ms、backbone の 43.61%）で、FFN・Attention・norm はいずれも 0.75〜0.83 ms と同程度。ただし壁時間の 8 割近くは python_overhead_ms であり、GPU 側の内訳を削っても壁時間への効果は限定的である。

## 整合性チェック

PROFILE.json の `discrepancy` に `ok` というキーは存在しない（T0 の出力に含まれていない）。以下、記録されている各値と判定を示す。

| 項目 | 値 | 判定 |
|---|---:|---|
| other_backbone_raw_ms / other_backbone_negative | 0.32 ms / false | 負にならず整合 |
| e2e_vs_reference_tok_s（measured / reference / rel_diff） | 41.45 / 41.89 / -1.04% | 参照値と 1% 程度で一致 |
| gpu_total_minus_bb_minus_head_ms | 0.01 ms | step_gpu_total_ms ≈ backbone_ms＋lm_head_ms でほぼ整合（差はコピー分） |
| graph_event_bb_plus_copy_ms / graph_plain_replay_incl_launch_ms | 4.73 ms / 4.25 ms | 差 graph_event_minus_plain_replay_ms = 0.48 ms |
| profiled_run_wall_per_step_ms / profiled_vs_unhooked_wall_ratio | 33.62 ms / 1.39 | profiler＋Event の hook 付き実行は hook 無しより 39% 遅い |
| event_span_step_ms vs step_wall_ms | 27.78 ms vs 23.76 ms | span 側が 4.02 ms 長い |
| cupti_available / profiler_device_events | false / 0 | profiler からの GPU 内訳は取れていない |
| device_events_unlinked | 0 | — |
| graph_capture_error | null | グラフキャプチャは成功 |

ずれの原因の推定：

- **CUDA グラフ内のカーネルが見えない／CUPTI 不可**：WSL2 で CUPTI が初期化できず、profiler のデバイスイベントが 0 件。そのため GPU 内訳は全てグラフ再生＋外部イベントによる代替測定であり、eager 実行時のカーネル単体時間（GPU がアイドルからの立ち上がり、低クロック）より短めに出ている可能性がある。
- **タイミングイベントの上乗せ**：グラフ B には 99 個のタイミングイベントが入っており、イベント無しの再生（4.25 ms）よりイベント付き（4.73 ms）が 0.48 ms 長い。つまり backbone_ms は約 0.48 ms（約 11%）の計測上乗せを含む。
- **hook の上乗せ**：profiler の範囲＋Event を入れた hook 付き実行の 1 ステップは 33.62 ms で、hook 無しの実行（unhooked_walls_s 中央値 6.18 s ÷ 255 ステップ ≈ 24.22 ms）より 1.39 倍遅い。CUDA Event 区間（span）はこの hook 付き実行で測っているため、step_span_ms 27.78 ms が step_wall_ms 23.76 ms を上回るのは hook の Python 処理と同期の上乗せが主因と考えられる。
- **範囲外のコピー**：gpu_total_minus_bb_minus_head_ms = 0.01 ms は bb 区間外の隠れ状態コピー分で、無視できる大きさ。

## CUDA Event 区間との比較

span（hook 付き eager 実行で CUDA Event に挟んだ区間。起動待ちを含む）と GPU 実行時間（グラフ再生）の差 `span_minus_gpu_ms` から、起動律速の度合いを見る。

| 領域 | span (ms) | GPU 実行 (ms) | span − GPU (ms) | span / GPU |
|---|---:|---:|---:|---:|
| backbone | 27.83 | 4.73 | 23.10 | 5.88 倍 |
| gdn | 13.64 | 2.06 | 11.58 | 6.61 倍 |
| attn | 3.59 | 0.76 | 2.82 | 4.71 倍 |
| ffn | 2.28 | 0.83 | 1.45 | 2.74 倍 |
| norm | 5.73 | 0.75 | 4.98 | 7.69 倍 |
| embed | 0.01 | 0.01 | -0.01 | ≈1 倍 |
| lm_head | 0.57 | 0.50 | 0.06 | 1.12 倍 |

解釈：

- **backbone 全体が起動律速**：span 27.83 ms に対し GPU 実行は 4.73 ms で、差 23.10 ms が起動待ち（Python＋カーネル起動）。GPU は区間の約 17% しか働いていない。
- **GDN が最大の起動待ち**：差 11.58 ms は backbone の起動待ちの約半分。GDN の decode は 1 層あたり多数の小カーネル（conv1d、ゲート計算、delta rule の再帰更新、正規化など）に分かれており、18 層ぶんの起動が積み上がっている。
- **norm は比率で最悪（7.69 倍）**：GPU 時間 0.75 ms に対して span 5.73 ms。RMSNorm は計算が軽く、49 回（24 層×2＋最終）の呼び出しの起動コストがそのまま見えている。
- **attn も 4.71 倍**：6 層しかないが、rotary・KV キャッシュ更新・ゲートなどで小カーネルが多い。
- **FFN は比較的計算寄り（2.74 倍）**：GEMM が中心でカーネル数が少ないため。
- **lm_head はほぼ GPU 律速（1.12 倍）**：既に CUDA グラフ化されており（cudaGraphLaunch 1 回）、起動待ちがほとんど無い。これはグラフ化の効果を直接示す対照例になっている。

## 文脈4096

| 指標 | 文脈 512 | 文脈 4096 | 差 | 比 |
|---|---:|---:|---:|---:|
| step_wall_ms / ctx4096_step_wall_ms | 23.76 ms | 24.00 ms | +0.24 ms | 1.01 倍 |
| step_wall_p95_ms / ctx4096_step_wall_p95_ms | 32.95 ms | 29.49 ms | -3.46 ms | 0.90 倍 |

文脈を 8 倍にしても中央値は 0.24 ms（1.01%）しか増えない。文脈長に依存するのは主に Gated Attention 6 層の KV キャッシュ読み出しであり（GDN 18 層は固定サイズの再帰状態なので文脈長に依存しない）、文脈 512 時点の attn_ms が 0.76 ms と小さいうえ、ステップ時間の 77.96% を python_overhead_ms が占めるため、KV 読み出しの増分は起動待ちの陰にほぼ隠れている。p95 は 4096 の方がむしろ小さく、これは文脈長の影響ではなく計測時の揺らぎ（ホスト側のジッタ）と見るのが妥当。したがって現状では長文脈最適化（attention カーネルの改善など）の優先度は低く、起動律速を解消して GPU 時間が表に出てきた段階で再評価すべきである。

## 次フェーズへの示唆

効く順に並べる。

1. **backbone の CUDA グラフ化（最優先）**：python_overhead_ms = 18.52 ms（壁時間の 77.96%）が支配的で、kernel_launches = 2012 回/ステップ。グラフ化済みの lm_head は span/GPU が 1.12 倍と起動待ちがほぼ無く、グラフ再生では backbone も 4.25 ms（graph_plain_replay_incl_launch_ms）で回っている。理論上は step_wall_ms が 23.76 ms → 約 5.24 ms（step_gpu_total_ms）近くまで縮み、4 倍前後の tok/s 向上が見込める。PROFILE 自体が位置 640 でキャプチャに成功しており（graph_capture_error = null）、静的 KV キャッシュと位置引数の固定ができれば実現可能性は高い。
2. **torch.compile（mode="reduce-overhead" など）によるカーネル融合＋グラフ化**：1 と同じ起動待ちを狙いつつ、カーネル数自体も減らす。特に norm（span/GPU 7.69 倍、差 4.98 ms）と GDN の要素ごと演算（差 11.58 ms）は融合の効果が大きい。手動グラフ化が難しい場合の代替でもある。
3. **GDN の decode カーネル融合**：GPU 時間でも gdn_ms = 2.06 ms で backbone の 43.61% を占め、起動待ちも 11.58 ms と最大。conv1d 状態更新・ゲート・delta rule 再帰更新・出力正規化を 1〜数カーネルに融合すれば、グラフ化前でも起動数を大きく減らせ、グラフ化後は GPU 時間の最大項を直接削れる。
4. **RMSNorm と残差加算の融合**：norm_ms = 0.75 ms に対し span 5.73 ms。49 回の norm と other_backbone_ms = 0.32 ms（残差加算など）を fused add+RMSNorm にまとめると、起動数・メモリ往復の両方が減る。
5. **長文脈向け attention 最適化は後回し**：ctx4096_step_wall_ms = 24.00 ms は文脈 512 比で +0.24 ms（1.01 倍）に過ぎず、attn_ms = 0.76 ms も小さい。1〜3 の後で GPU 律速になってから再計測して判断する。

なお、GPU 内訳はグラフ再生による下限値で、イベントの上乗せ（0.48 ms）も含む。施策の効果確認は hook 無しの e2e tok/s（現状 41.45 tok/s）で行うのが確実である。
