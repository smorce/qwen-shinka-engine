# notes_T4（停止報告：設計の前提が実測と合わない）

## 結論
BIGMOVES_DESIGN.md 2.2 節の上界（`p̂_i·g ± (rem_norm_k[i]·‖h − Q_k g‖ + proj_err_k[i]·‖g‖ + ε)`）では、
3基底・k=64/256 のどれでも **1 行も除外できない**（全幅採点率 100%）。
そのため合格条件 3（full_eval_rate.p95 ≤ 0.05）と 4（ratio_p50 ≤ 0.800）は、指示書のアルゴリズムでは原理的に満たせない。
指示書の「どうしても無理なら証拠を付けて止めて報告する（条件は緩めない）」に従い、Triton 化の前で止めた。総監督の判断が必要。

## 証拠（logs/T4/）
- `feasibility2.log`（10,000 ステップから 200 ステップを抽出し、FP32 で計算）
  - ‖h‖ は 124〜142（5%/50%/95% 分位）。首位 logit の中央値は 21.1。首位と 12,416 位（5% 境界）の差の中央値は **18.2**。
  - Q_hidden の残差率 r_k/‖h‖ の中央値は、k=64 で 0.70、k=256 で 0.53。rem_norm の中央値は約 0.54〜0.60。
  - 片側 slack（rem·r）の中央値は、k=64 で **55.5**、k=256 で **37.5**。logit の全範囲（首位と平均の差は約 22）より大きい。
    行 i を除外するには `U_i < max_m L_m` が要る。U と L の幅（2·slack）が 75〜110 あるため、成り立つ行はない。
  - 実際の誤差 |w·h − p̂·g| の中央値は 0.9〜1.2 で、slack の 1/50 程度。上界は正しい（実測の max(err/slack) は 0.31〜0.40）。
    しかし Cauchy-Schwarz は残差 1024−k 次元の内積の符号の打ち消しを見込めないので、最悪ケースとしては厳密でも実用にならない。
  - Q_weight と Q_rand はさらに悪い（k=256 で r/‖h‖ の中央値は 0.82 と 0.87）。
- `feasibility.log`：δ・ε を含めて見積もると、3基底とも第1段・第2段の生存率は p50 = p95 = 1.0。
- `bench_screening_torch.json` / `bench_screening_torch.log`（SCREENING_HEAD_IMPL=torch、本番の bench、exit 0）：
  3基底とも bound_violations=0、token_id_mismatches=0、top1_logit_bf16_mismatches=0。
  stage1_survivor_rate と full_eval_rate は p50 = p95 = max = 1.0。timing.ratio_p50 = 4.61（参照 0.548 ms、本 head 2.52 ms）。
  計測の前後とも /dev/dxg の利用者は bench プロセスだけだった（ログの "WSL GPU device clients"）。
- `verify_default_triton.log`：指定の確認方法を既定（triton）のまま実行した結果。NotImplementedError で exit=1。
- `verify_torch.log`：SCREENING_HEAD_IMPL=torch で確認方法を実行した結果。full_eval_rate の assert で失敗する。

## 何が要るか（見積もり。設計変更は総監督が判断する）
5% 境界の差は約 18 なので、除外が効くには片側 slack を ≲ 9 にする必要がある。rem≈0.5 とすると r ≲ 18 ≈ 0.13‖h‖ で、
これは各ステップで h のエネルギーの約 98% を部分空間が捉えることに当たる。256 次元で捉えるのは平均約 72〜80% にとどまる。
k を 1024 近くまで上げると、帯域の節約（W64 対 W）がなくなる。候補は次の3つ（どれも凍結した設計の範囲外）：
(a) 確率的・統計的な上界（厳密一致の規約に反する）。
(b) 行をクラスタに分け、クラスタごとの中心からの残差で上界を作る（ツリー型 MIPS）。ただし、W の行ノルム約 0.63 に対して残差が十分に小さくなるかは未検証。
(c) 量子化した W 全幅（例：INT8 や FP8）で誤差上界つきの粗い採点をし、残った行を BF16 で採点する。量子化誤差は ‖Δw_i‖·‖h‖ で上から抑えられ、
    CS の対象が「残差全体」ではなく「量子化誤差」になるので、幅は桁違いに小さくなり得る。帯域の削減は 2 倍（INT8）〜4 倍（INT4）。

## 別の所見：集めた行の F.linear はビット一致しない（logs/T4/bitexact.log）
`F.linear(h, W[idx])` と `F.linear(h, W)[idx]` を比べると、n ≤ 64 では不一致 0、n=500 で 4/50,000 行、n=12,416 で 777/1,241,600 行が
BF16 で異なった（cuBLAS のカーネル選択が変わり、FP32 蓄積の順序が変わるため）。
除外が効く設計に変えた場合でも、最終段には参照の cuBLAS カーネルと同じ蓄積順の自作カーネルを探す作業が別途必要になる。
今回は全行が残るので、最終段は参照と同じ `F.linear(h, W)` を呼んでいて、一致は自明に成り立つ。

## 3基底の比較
選別効率は3基底とも 0%（除外 0 行）で差がつかない。残差率 r/‖h‖ の小さい順は Q_hidden < Q_weight < Q_rand で、
設計の予想どおり Q_hidden が最良。ただし、上界を実用にする水準には遠い。

## 実装の状態（task/qwen/scripts/screening_head.py）
- PyTorch 版（SCREENING_HEAD_IMPL=torch）：契約どおり。ε の内訳（γ_n による FP32 誤差、g の誤差項 ‖p_i‖·‖g − Q_kᵀh‖、参照側の蓄積誤差、BF16 丸め余白 δ）はコード内のコメントに書いた。
  TF32 が有効なら assert で止める。full_eval_idx はバッチの最後の行の値（bench は B=1）。
- Triton 版：作っていない。既定（triton）で呼ぶと NotImplementedError にした（黙って torch 版に切り替えて通すことはしない）。
- 範囲外の気づき：nvidia-smi のプロセス欄に `/llama-server`（PID 1、メモリ N/A）が表示された。使用メモリは 2,351 MiB で、T1 が記録したデスクトップ分の値と同じ。
