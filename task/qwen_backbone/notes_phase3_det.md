# Phase 3 最終結果

最終候補は T2 のコミット `a19cdfa1c94b595c13af7bdc70807cf2b2b1cc00` にある `task/qwen_backbone/candidate_phase3.py`。T2 の取り込みコミットは `ad8f48dc82d73e9d83a91ba482457be0a6665a72`。候補は残差加算と RMSNorm を融合し、元の dtype への丸めと PyTorch と同じ FP32 加算順序を保つ。DeltaNet の Q・K 正規化は一括で実行する。

コミット内の候補、作業コピーの候補、施策比較で採用した `fusion-delta-qk/initial.py` の SHA-256 はいずれも `1a7ab8ba447462872d79b1e402d72bc6209717af7f296aaf9ef8c83491c642b8`。アプリの取り込み判定に使われた `summary.json` の `candidate_sha256` と一致した。[検証の集計 JSON][official-summary]

## 公式ホールドアウト

RTX 4090（24,564 MiB、ドライバー 528.24）で Qwen/Qwen3.5-0.8B（`2fc06364715b967f1860aea9cf38778875588b17`、BF16、TF32 無効）を使用。無改変の `evaluate.py` がホールドアウト4件（入力187、187、197、198トークン）をそれぞれ64トークン生成した。速度区間は `torch.inference_mode()`、`eos_token_id=None`、`return_logits=False`。4件一巡をウォームアップし、各反復の前後で CUDA を同期して3反復を測る。各公式評価の `public.decode_tok_s` はその3反復の中央値で、最終判定には独立した公式評価3回の中央値を使った。

| 公式評価 | `public.decode_tok_s` | `public.token_match_rate` | `correct` | 終了コード | 証跡 |
| --- | ---: | ---: | --- | ---: | --- |
| 1 | 162.21338315614767 | 1.0 | true | 0 | [metrics.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/qwen-phase3-5ueutd4g/official-1/results/metrics.json)・[correct.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/qwen-phase3-5ueutd4g/official-1/results/correct.json)・[標準出力](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/qwen-phase3-5ueutd4g/official-1/stdout.log)・[標準エラー](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/qwen-phase3-5ueutd4g/official-1/stderr.log) |
| 2 | 161.3416660711756 | 1.0 | true | 0 | [metrics.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/qwen-phase3-5ueutd4g/official-2/results/metrics.json)・[correct.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/qwen-phase3-5ueutd4g/official-2/results/correct.json)・[標準出力](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/qwen-phase3-5ueutd4g/official-2/stdout.log)・[標準エラー](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/qwen-phase3-5ueutd4g/official-2/stderr.log) |
| 3 | 161.79597762380672 | 1.0 | true | 0 | [metrics.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/qwen-phase3-5ueutd4g/official-3/results/metrics.json)・[correct.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/qwen-phase3-5ueutd4g/official-3/results/correct.json)・[標準出力](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/qwen-phase3-5ueutd4g/official-3/stdout.log)・[標準エラー](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/qwen-phase3-5ueutd4g/official-3/stderr.log) |

**中央値は 161.79597762380672 tok/s。160 tok/s の基準を 1.795978 tok/s 上回り、合格。** 公式3回のトークン一致率はすべて100%、ppl 比はすべて 1.0。保護ファイル照合も合格し、検証全体の終了コードは0だった。[検証の集計 JSON][official-summary]

EOS・フォールバック検証も終了コード0。途中 EOS（ID 11）は2トークン生成・1再生、即時 EOS（ID 18632）は1トークン生成・0再生で、いずれも EOS で埋めた返却幅8。グラフの再利用、履歴容量8→32への拡張、既返却テンソルの保持を確認した。文脈と要求生成数の合計8193では eager 経路、head overflow では全語彙の eager 再実行を確認した。[EOS・フォールバック標準出力](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/qwen-phase3-5ueutd4g/eos-fallback/stdout.log)・[標準エラー](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/qwen-phase3-5ueutd4g/eos-fallback/stderr.log)

同じ SHA-256 の候補で T2 担当者が先に実施した厳格検証は 159.846518、160.637700、161.896953 tok/s。中央値 160.637700 tok/s で合格し、各回の一致率は 1.0 だった。[T2 担当者の集計 JSON](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/qwen-phase3-w7poqq5j/summary.json)

[official-summary]: /home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/qwen-phase3-5ueutd4g/summary.json

## 施策別の比較

T2 は同じ RTX 4090 と同じ公式ホールドアウト条件で各版を評価した。各行の速度は公式評価器1プロセス内の3反復の中央値。時間は `1000 / 速度` で、差は施策適用後から比較元を引いた値。原本の当日再計測は **145.707398 tok/s、6.863070 ms/token**。反復値、SHA-256、採否は集計にある。[施策の集計 JSON][ablation-summary]

| 施策 | 比較元 | 適用後 tok/s | 適用後 ms/token | 差 tok/s | 差 ms/token |
| --- | --- | ---: | ---: | ---: | ---: |
| 丸めと FP32 加算順序を保った残差・RMSNorm 融合（`fusion-exact`） | `baseline` | 160.395140 | 6.234603 | +14.687742 | -0.628467 |
| DeltaNet の Q・K 正規化を一括実行（`delta-qk`） | `baseline` | 148.041399 | 6.754867 | +2.334001 | -0.108202 |
| 融合カーネルを1ワープ化（`fusion-warp`） | `fusion-exact` | 157.721664 | 6.340283 | -2.673476 | +0.105680 |
| 先頭 RMSNorm も同じカーネルで実行（`fusion-entry`） | `fusion-exact` | 153.829218 | 6.500716 | -6.565923 | +0.266113 |
| 1ワープ版で先頭 RMSNorm も実行（`fusion-entry-warp`） | `fusion-warp` | 160.087363 | 6.246589 | +2.365698 | -0.093694 |
| 先頭 RMSNorm を含む版を1ワープ化（`fusion-entry-warp`） | `fusion-entry` | 160.087363 | 6.246589 | +6.258145 | -0.254126 |
| 融合済みの版に Q・K 一括正規化を追加（`fusion-delta-qk`） | `fusion-exact` | 161.996139 | 6.172987 | +1.600999 | -0.061616 |

**採用した組み合わせの総改善**は `baseline` と `fusion-delta-qk` の直接比較で **145.707398 → 161.996139 tok/s（+16.288741 tok/s）、6.863070 → 6.172987 ms/token（−0.690083 ms/token）**。融合単独の厳格検証は正しさと EOS・フォールバックに合格し、速度中央値 159.105942 tok/s で閾値に 0.894058 tok/s 届かなかった。[施策の集計 JSON][ablation-summary]・[融合単独の厳格検証](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/qwen-phase3-1wlgsrmx/summary.json)

既定の Triton 和による融合、KV 走査範囲の短縮、その2施策の組み合わせ、DeltaNet の4射影の連結とその組み合わせ2版は、`return_logits` の有無で生成列が一致せず、速度区間に進めなかった。いずれも速度と差分は未測定。公式の `token_match_rate` は logits 有り経路と参照の一致率なので、これらの版でも 1.0 が記録されている。eager prefill、状態転送、EOS・overflow の読み戻しを単独で変更した版の速度差は未測定。[施策の集計 JSON][ablation-summary]

| 比較版 | 生データ |
| --- | --- |
| `baseline` | [候補ソース](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/reference/initial.py)・[metrics.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/baseline/results/metrics.json)・[correct.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/baseline/results/correct.json)・[標準出力](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/baseline/stdout.log)・[標準エラー](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/baseline/stderr.log) |
| `fusion` | [候補ソース](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion/initial.py)・[metrics.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion/results/metrics.json)・[correct.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion/results/correct.json)・[標準出力](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion/stdout.log)・[標準エラー](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion/stderr.log) |
| `attention` | [候補ソース](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/attention/initial.py)・[metrics.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/attention/results/metrics.json)・[correct.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/attention/results/correct.json)・[標準出力](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/attention/stdout.log)・[標準エラー](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/attention/stderr.log) |
| `combined` | [候補ソース](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/combined/initial.py)・[metrics.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/combined/results/metrics.json)・[correct.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/combined/results/correct.json)・[標準出力](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/combined/stdout.log)・[標準エラー](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/combined/stderr.log) |
| `fusion-exact` | [候補ソース](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-exact/initial.py)・[metrics.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-exact/results/metrics.json)・[correct.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-exact/results/correct.json)・[標準出力](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-exact/stdout.log)・[標準エラー](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-exact/stderr.log) |
| `fusion-warp` | [候補ソース](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-warp/initial.py)・[metrics.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-warp/results/metrics.json)・[correct.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-warp/results/correct.json)・[標準出力](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-warp/stdout.log)・[標準エラー](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-warp/stderr.log) |
| `fusion-entry` | [候補ソース](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-entry/initial.py)・[metrics.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-entry/results/metrics.json)・[correct.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-entry/results/correct.json)・[標準出力](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-entry/stdout.log)・[標準エラー](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-entry/stderr.log) |
| `fusion-entry-warp` | [候補ソース](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-entry-warp/initial.py)・[metrics.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-entry-warp/results/metrics.json)・[correct.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-entry-warp/results/correct.json)・[標準出力](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-entry-warp/stdout.log)・[標準エラー](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-entry-warp/stderr.log) |
| `delta-qk` | [候補ソース](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/delta-qk/initial.py)・[metrics.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/delta-qk/results/metrics.json)・[correct.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/delta-qk/results/correct.json)・[標準出力](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/delta-qk/stdout.log)・[標準エラー](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/delta-qk/stderr.log) |
| `fusion-delta-qk` | [候補ソース](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-delta-qk/initial.py)・[metrics.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-delta-qk/results/metrics.json)・[correct.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-delta-qk/results/correct.json)・[標準出力](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-delta-qk/stdout.log)・[標準エラー](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-delta-qk/stderr.log) |
| `pack-projection` | [候補ソース](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/pack-projection/initial.py)・[metrics.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/pack-projection/results/metrics.json)・[correct.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/pack-projection/results/correct.json)・[標準出力](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/pack-projection/stdout.log)・[標準エラー](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/pack-projection/stderr.log) |
| `fusion-pack-projection` | [候補ソース](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-pack-projection/initial.py)・[metrics.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-pack-projection/results/metrics.json)・[correct.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-pack-projection/results/correct.json)・[標準出力](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-pack-projection/stdout.log)・[標準エラー](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-pack-projection/stderr.log) |
| `fusion-delta-pack` | [候補ソース](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-delta-pack/initial.py)・[metrics.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-delta-pack/results/metrics.json)・[correct.json](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-delta-pack/results/correct.json)・[標準出力](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-delta-pack/stdout.log)・[標準エラー](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/fusion-delta-pack/stderr.log) |

[ablation-summary]: /home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/ablation/T2.VNSgMF/summary.json

## 文脈512・生成256の診断とホールドアウトの時間内訳

T1 と同じ診断ドライバを、SHA-256 照合済みの最終候補に対して実行した。GPU、モデル、精度、TF32、Python 3.12.3、PyTorch 2.7.1+cu118、Transformers 5.9.0、Triton 3.3.1 は T1 と一致。文脈512は `spike_common.build_input(tokenizer, 512)` で作り、1件に対して256トークンを要求した。EOS 指定には自然生成列で最初に65番目に現れる ID 357 を使用。ホールドアウト診断は公式と同じ4入力・各64要求・EOS 未指定。すべて `inference_mode`、`return_logits=False`、各条件1巡のウォームアップ、グループ前後の CUDA 同期、各モード3反復。診断ではウォーム済みのモデルを条件間で再利用する。表の速度はフック無し（`plain`）の壁時計中央値を実生成数で割った値から求めた。[T1 の PROFILE2.json][profile2]・[最終候補の診断 JSON][diagnostic]

| 条件 | 実生成／返却幅／再生（各件） | 原本 ms/token | 最終候補 ms/件 | 最終候補 ms/token | 最終候補 tok/s |
| --- | --- | ---: | ---: | ---: | ---: |
| 文脈512、EOS 未指定 | 256／256／255 | 5.699668 | 1300.339921 | 5.079453 | 196.871599 |
| 文脈512、EOS 指定 | 65／256／64 | 7.060418 | 426.516730 | 6.561796 | 152.397305 |
| ホールドアウト速度経路、EOS 未指定 | 64／64／63 | 6.805660 | 397.657411 | 6.213397 | 160.942556 |

最終候補の `trace` の区間中央値を示す。文脈512の列は1件、ホールドアウト列は4件合計（256実生成・252再生）。CUDA Event は同一ストリームの区間を測り、ホストの投入間隔も含み得る。未配賦は反復ごとに壁時計から重複しない Event 区間を引いた残差。各列の区間中央値は独立に計算するため、合計と壁時計中央値には反復間のばらつきによる差がある。[最終候補の診断 JSON][diagnostic]

| 区間 | 文脈512 EOS 無 ms | 文脈512 EOS 有 ms | ホールドアウト4件 ms | ホールドアウト ms/token |
| --- | ---: | ---: | ---: | ---: |
| 段取り | 0.082 | 0.075 | 0.399 | 0.001559 |
| eager prefill | 117.125 | 116.462 | 430.790 | 1.682773 |
| KV・再帰状態転送から初回選別まで | 1.042 | 1.058 | 4.206 | 0.016428 |
| グラフ再生区間 | 1174.998 | 301.563 | 1160.595 | 4.533576 |
| 返却コピー | 0.206 | 0.161 | 0.730 | 0.002853 |
| 未配賦残差 | 0.263 | 0.258 | 0.937 | 0.003658 |
| トレース付き壁時計 | 1293.674 | 419.565 | 1597.475 | 6.240135 |

ホールドアウト診断の EOS 読み戻しは0回、overflow は各件末尾に1回。4件合計の overflow のホスト待ち中央値は通常の `.item()` で 206.742 ms、Event 完了を先に待つ方式で先行待ち 206.382 ms、完了後の `.item()` で 0.533 ms（0.002082 ms/token）だった。待ち時間は GPU 処理と重なるため、上の Event 区間に加算しない。文脈512の EOS 指定時は65回の EOS 読み戻しがあり、通常 282.020 ms、先行待ち 278.193 ms、完了後 2.913 ms だった。[最終候補の診断 JSON][diagnostic]

## 175 tok/s までの差と短縮の上限

公式中央値は `1000 / 161.79597762380672 = 6.180623 ms/token`。175 tok/s の時間予算は `1000 / 175 = 5.714286 ms/token` で、差は **0.466338 ms/token、公式4件で 119.382 ms**（速度差 13.204022 tok/s）。ホールドアウト診断で実測した再生は 4.533576 ms/token、prefill は 1.682773 ms/token。診断のトレース付き壁時計から目標までの差は 134.618 ms/4件で、公式中央値との差は計測条件が異なるため個別に扱う。[公式の集計 JSON][official-summary]・[最終候補の診断 JSON][diagnostic]

段取り・転送から初回選別・返却・残差の区間中央値は合計 6.272 ms/4件（0.024499 ms/token）。これらをすべて省けると仮定しても、診断の prefill と再生がそのままなら 256トークンを約 1591.385 ms で処理する計算となり、この条件での上限は約 **160.87 tok/s**。GPU 完了後の overflow 読み戻し単体を省く上限も観測上は 0.533 ms/4件で、これを別枠として区間合計に足すことはしない。公式の差 119.382 ms を再生だけで埋めるには 252再生あたり約 **0.474 ms/再生**（診断で実測した再生区間の約10.3%）、prefill だけなら約 **27.7%** の短縮が必要。いずれも実測した区間を基準とした必要量で、各区間の追加短縮を適用した候補や、その候補の到達速度は未測定。[最終候補の診断 JSON][diagnostic]

追加診断の再現に使ったドライバとログを証跡ディレクトリに保存した。[診断ドライバ](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/T3-diagnostic.1pwmYm/profile_driver.py)・[標準出力](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/T3-diagnostic.1pwmYm/stdout.log)・[標準エラー](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/T3-diagnostic.1pwmYm/stderr.log)・[終了コード](/home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/T3-diagnostic.1pwmYm/exit_code)

[profile2]: PROFILE2.json
[diagnostic]: /home/smorce/agent-manager-local/swarm-worktrees/c5a8e68ae4d2/phase3-evidence/T3-diagnostic.1pwmYm/diagnostic.json
