# T5fix-B：統合側の上乗せを削ってベースライン以上に戻す

## 結果
| | run1 | run2 | run3 | 中央値 |
|---|---|---|---|---|
| ベースライン（BASELINE.json、task/qwen/initial.py） | 41.41 | 39.80 | 41.05 | **41.05** |
| 変更前シード（T5、HEAD e712c23） | 42.23 | 39.88 | 40.29 | 40.29 |
| **変更後シード（本タスク、logs/T5fix/run{1,2,3}）** | **41.38** | **42.28** | **40.57** | **41.38** |

- 3 回とも correct=true、token_match_rate=1.0、ppl_ratio=1.0。中央値 41.382 ≥ 閾値 41.0492520097647。
- 各回の内訳（evaluate.py の Timed run）：run1 41.39/40.94/41.38、run2 42.28/42.41/40.47、run3 40.57/40.42/41.70。
- 正式計測の前に試走として 2 回 evaluate を回した（変更前シード 41.95、変更後 41.90。どちらも 1 回のみ、/tmp に保存し正式記録には使っていない）。
- **注意：差は小さく、ばらつきの範囲内。** 変更による構造的な改善は 1 ステップあたり約 0.02 ms（約 0.08%）しかない（下表）。閾値を上回ったのは主に、計測時のマシンのばらつきが有利に働いたためと考えるのが正直な評価。
  1 回の evaluate の中でも ±2〜4% 動く（例：run2 の 42.41 と 40.47）。条件 6 を毎回確実に満たしたいなら、`model.model` 側の改善（Phase 3）が必要。

## プロファイル対照（profile_before.json → profile_after.json、どちらもフル設定 N=5）
| 項目 | before シード | after シード | after ベースライン（同じ計測内） |
|---|---|---|---|
| E2E tok/s 中央値 | 40.952 | 41.796 | 40.511 |
| 交互実行比 ratio（シード/ベース、中央値の比） | 0.985 | **1.032** | — |
| ratio_pairwise_median（回ごとの比の中央値） | 0.995 | **1.016** | — |
| in-situ step_total（ms/step） | 24.439 | 23.985 | 24.365 |
| └ model_model（ms/step） | 23.975 | 23.546 | 23.854 |
| └ gap（model.model の外、head + 帳簿。ms/step） | 0.085 | **0.067** | 0.133 |
| prologue（ms/decode） | 0.155 | **0.077** | 0.039 |
| epilogue（ms/decode、最後の head + maxcnt.item() の待ち） | 0.430 | 0.422 | 0.166 |
| tail_sync（ms/decode） | 0.051 | 0.044 | 0.459 |
| prologue + epilogue + tail_sync（ms/decode） | 0.635 | **0.543** | 0.664 |
| host_syncs_per_step | 0.0156（1 回/decode） | 0.0156（1 回/decode） | 0 |
| aten 演算数 / step | 8233.2 | 8227.2 | 8249.1 |
| head_seed 単体（cpu_enqueue / wall、ms/step） | 0.013 / 0.305 | 0.013 / 0.308 | — |

読み方：
- 変更で減ったのは gap −0.019 ms/step と prologue −0.078 ms/decode。合計でトークンあたり約 −0.02 ms（24 ms の約 0.08%）。
- model_model の before/after 差（−0.43 ms/step）は同じコード（model.model には手を入れていない）なので、計測時刻によるばらつき。
  E2E の比 0.985 → 1.032 の変化の大部分も同じばらつきで説明できる（after の計測では、ベースライン側に 36.28 の外れ値が出た。before では同じ外れ値がシード側に出ていた）。
- ホスト同期は before/after とも 1 decode に 1 回（CAP 超過の検出に必要な `maxcnt.item()`）。

## 変更点（task/qwen_bigmoves/initial.py、EVOLVE-BLOCK 内だけ）
1. **`_head_for`：decode ごとの `_get_head` の固定費を省く。**
   `LM_HEAD_ARTIFACTS_DIR` が未設定のときは、直前の `(device, weight.data_ptr())` が同じなら、キャッシュ済みの状態をそのまま返す。`_artifacts_dir()` のパス解決（約 0.018 ms）とキーの作成を省ける。
   環境変数が設定されているときは、従来どおり `_get_head`（成果物パスを含むキー）を通る。初回の `_get_head` の中身（INT8 量子化・上界・cublasLt 初期化・全幅一致チェック）は変えていない。
   効果：prologue 0.155 → 0.077 ms/decode。
2. **`_decode_fast`：速度を測る経路（B=1、eos なし、return_logits=False）専用のループ。**
   - `model.model` の出力の `past_key_values` をそのまま次に渡す。`h_static` / `g` / `ids_static` をループの前に 1 回だけ取り出し、ステップごとの処理を `h_static.copy_` → `g.replay()` → `cols[step].copy_(ids_static)` にした。
     これで `_screen_graph` の呼び出し、dict 参照、`generated_ids[:, step]` のスライス（`unbind(1)` で 1 回だけビューを作る）、`next_ids[:, None]` の作成（静的バッファの固定ビュー `cur` を使い回す）がなくなる。
   - 初回ステップ（prefill）は `_screen_graph` を通す。グラフが未捕捉ならそこで捕捉する。
   - GPU 上の演算列は従来と同じ：選別の 5 カーネル + `maxcnt` 更新はグラフの中にあり、ids の書き込み先が 1 回の copy_ になっただけ。
   効果：gap 0.085 → 0.067 ms/step、aten 演算 −6/step。
3. return_logits=True、B>1、eos あり、sync=True（やり直し）の経路は、従来の `_decode` のまま。
   evaluate.py は精度確認を return_logits=True（`_decode`）、速度を return_logits=False（`_decode_fast`）で行い、両者のトークン一致（modes_match）を確かめる。この確認は通っている。

## 試して採用しなかったもの・手を付けなかったもの
- **gc の一時停止**：採用しなかった。T5fix-A の計測で、E2E 中の GC は 1 decode あたり 0.2 回、時間は ≈0 ms。T5 の `diag_ab_gc.log` でも比は 1.001 で、効果が測れない。指示（A/B で効果が出たときだけ採用）に従い入れていない。
- **最後の `maxcnt.item()` の除去・前倒し**：やっていない。CAP 超過の検出は decode ごとに最低 1 回必要。待ち時間は、ベースラインが計測側の synchronize（tail_sync 0.46 ms）で払うものと同じなので、正味の差はない（epilogue + tail_sync は before/after とも ≈0.47 ms で、ベースラインの 0.62 ms より小さい）。
- **`generated_ids` への書き込みをグラフに入れる**：ステップごとに書き込み位置が変わるので、1 本のグラフには入らない（64 本のグラフにするか、位置テンソルで間接書き込みするかが必要）。copy_ 1 回（約 5 µs）を消すためにそれをやる価値はないと判断した。
- **`_Fast` のアラインメント判定**：速度を測る経路はグラフの replay だけで `_Fast` を通らないので、関係しない（グラフ捕捉時と非 B=1 経路でだけ使う）。
- **`maxcnt.zero_` の省略**：0.005 ms/decode。グラフ内で初回ステップに 0 化する方法もあるが、効果が測れないので触っていない。

## 厳密性の仕組みに手を入れていないこと
- 選別カーネル（`_coarse_kernel` / `_compact_kernel` / `_gather_kernel` / `_select_kernel`）、INT8 量子化、上界 b_i、余白係数（`hn_up`、γ）、`_CAP=64`、最終段の `_LtGemv`（参照 cuBLAS と同じアルゴリズム）、初期化時の全幅ビット一致チェック：**どれも変更なし**（diff は `decode_greedy` 以降と、新しく足した `_head_for` / `_decode_fast` だけ）。
- CAP 超過の検出：`_decode_fast` でも、グラフ内の `torch.maximum(maxcnt, cnt)` が毎ステップ走る。`decode_greedy` は decode ごとに必ず `maxcnt.item()` を 1 回確かめ、> CAP なら `_decode(..., sync=True)` で最初からやり直す（従来と同じ）。
- `model.model` の内部や、デコードステップ全体のグラフ捕捉には触れていない（Phase 3 の範囲）。
- evaluate.py、prompts、task/qwen 側、BASELINE.json は変更していない。

## 計測環境
- GPU：RTX 4090（WSL2、driver 528.24）。nvidia-smi は `/usr/lib/wsl/lib/nvidia-smi`（PATH にない）。各 run の直前の出力を `logs/T5fix/runN/nvidia_smi_before.log` に置いた。表示されるプロセスは `/Xwayland` だけ。memory.used は約 2.4 GiB（WSL2 では他プロセスが列挙されないことがある）。
- 同時に動いていたもの：別サービスの `python3 main.py`（PID 1360071、avatar-ui、CPU 約 75%）、Cursor の extension host（node、合計で数 %）、vite。どちらもこのタスクとは無関係で、止めていない。ほかの評価・ベンチ・profile は走っていないことを ps で確かめた（profile_after は正式計測の前に終わっている）。
- 正式計測の順序：profile_after（約 3 分）→ run1 → run2 → run3。いずれも同じ作業コピーから順に実行した。

## 再現
```
PY=/home/smorce/agent-manager-projects/qwen-shinka-engine/task/qwen/.venv/bin/python; unset LM_HEAD_ARTIFACTS_DIR
for i in 1 2 3; do $PY task/qwen_bigmoves/evaluate.py --program_path task/qwen_bigmoves/initial.py \
  --results_dir task/qwen/bigmoves/logs/T5fix/run$i | tee task/qwen/bigmoves/logs/T5fix/run$i/run.log; done
$PY task/qwen/bigmoves/logs/T5fix/profile_step.py --seed task/qwen_bigmoves/initial.py \
  --baseline task/qwen/initial.py --out task/qwen/bigmoves/logs/T5fix/profile_after.json
```

## 追記：確認方法（verify）の実行結果
正式計測のあと、指示書の確認方法をそのまま実行した（一時ディレクトリに出力）。終了コードは 0。
3 回の結果は 42.64 / 41.55 / 42.05、中央値は **42.05**。各回の Timed run は 42.64/37.53/43.64、41.90/41.55/41.52、42.60/42.05/42.05。
1 回の evaluate の中でも 37.5〜43.6 まで動いた。上で書いたとおり、合否はマシンのばらつきに大きく左右される。
