# notes_T2（範囲外の気づき・判断の記録）

1. **proj_err に正規直交誤差の項を追加した（指示書の式からの追加）**
   保存した FP32 基底 Q は厳密な正規直交ではない（max|QᵀQ−I| ≈ 1e-8〜4e-8）。
   g = Q_kᵀh のとき w·h − p·g = (w − Q_k p)·(h − Q_k g) + p·((I − Q_kᵀQ_k) g) なので、
   不等式を数学的に厳密にするため proj_err_k[i] に ‖p_i‖·‖I − Q_kᵀQ_k‖₂ を加えている
   （各基底・各 k の値は manifest の bound_stats.ortho_spectral_norm にある。寄与は ~1e-7 程度）。
   rem_norm と proj_err は保存した FP32 基底を FP64 にしたものから計算している。
2. **キャリブレーションのステップ 0**：ステップ 0 の h には prefill 出力の最終位置
   （decode_greedy が1つ目のトークンを argmax で選ぶ位置）を使った。プロンプト途中の位置は使っていない。
   48件 × 256 = 12,288 件。
3. **verify_prompts.json**：ビルドした時点でこの worktree には存在しなかったため、manifest の
   excluded_prompt_files は evolve/holdout の2件だけになっている。T3 の worktree にある現行の
   verify_prompts.json とも照合し、重複がゼロであることを確認した（logs/T2/t3_verify_prompts_crosscheck.log）。
   check_lm_head_artifacts.py は実行するたびに、その時点で存在するファイルを照合する。
4. **上界の緩さ（T4 向けの参考）**：rem_norm の平均は 0.44〜0.61（‖w_i‖ に対して大きい）。
   隠れ状態の二次モーメントの上位256固有値が占める割合は約 0.80。64次元/256次元のふるいで除外できる行の割合は、
   T4 の実測で確かめる必要がある。
5. FP64 の線形代数はすべて CPU で実行した（ビルド全体で約6.6分。大半は生成ループ）。
6. 経験的なサニティチェック：自作プロンプトの実隠れ状態 8 ステップで、全語彙について
   max(lhs/rhs) は 0.19〜0.35 で ≤1（logs/T2/bound_sanity.log）。
