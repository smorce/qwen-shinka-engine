# 総監督受け入れ記録とフォローアップ（2026-12-04）

## 受け入れ判定（スウォーム第2回ラン 4c4c0bab）
以下2タスクは検証役の差し戻し上限で「失敗」扱いになったが、総監督が作業ブランチの実物を検証し、当初の合格条件を満たすことを確認したため受け入れて main に取り込んだ。

- T3 headless煙試験（ブランチ swarm/4c4c0bab/T2 → 449db7d）
  - headless/codex・headless/claude 両系統で有効変異（correct=true）を確認。gen_1 スコア codex 0.9999999999999989 / claude 0.9999999999999303、shinka_run EXIT=0、APIキー unset の証跡ログあり、Shinkaコア無変更。
  - 留意：codex 側の実モデルは ~/.codex/config.toml 既定の gpt-6.1-sol だった（サブスク経路であることは満たす）。本番進化ではモデル指定を明示すること。
- T4 headless/antigravity（ブランチ swarm/4c4c0bab/T3 → dcba276）
  - ACP経由で sine の有効変異1件（correct=true、combined_score 0.1045→0.9999999999999996）、経路記録あり。headless関連テスト30件成功。
  - 総監督の全テスト実行：3090 passed / 1 failed。失敗は test_wandb_logging（wandb オンライン認証が必要な上流テスト）で antigravity とは無関係。

## フォローアップ（合格の妨げではない。次回ランか別タスクで対応）
1. 煙試験の認証証明の厳密化：CLAUDE_CODE_USE_BEDROCK / VERTEX / FOUNDRY、AWS_PROFILE、ANTHROPIC_CUSTOM_HEADERS 等も unset＋確認対象に含めること。実行時認証方式の証明は --check の oauth 表示だけに頼らない方法を検討。
2. antigravity.py の競合ケース2件（検証役の最終指摘）：(a) 権限要求への返信中に stdin が切断されても、到着済み stdout メッセージを処理してから切替判定すること。(b) 別プロセスグループの子がパイプを保持する場合も、本体の終了コード・stderr をタイムアウトで上書きしないこと。作業役は修正と回帰テスト追加を報告しているが、検証役の再現と一致するか未確定のため、次回に再現テストで確定させる。
3. 運用ルール：検証役の指摘が当初の合格条件を超える場合は、差し戻しではなくフォローアップとして記録し、タスクは合格条件で判定する（今回の教訓）。

## 追記（2026-12-04 12:05）：T5 埋め込み連携の受け入れ
- スウォーム第2回ランは60分上限＋進行処理の内部エラーで終了し、T5 は検証・取り込み未了のままブランチ（ee8e6e0）に残った。総監督が実物を検証し合格条件を満たすため受け入れて取り込んだ。
  - CodeRankEmbed を `local/nomic-ai/CodeRankEmbed@http://localhost:18080/v1` で接続し、埋め込み取得・類似度計算・最小 sine 連携（DB登録と埋め込み再計算の成功ログ）を確認。閾値は二段階判定で 0.7880 に確定（task/EMBEDDING.md）。
  - HFトークン401の件：保存済みトークンの暗黙送信を止め（HF_TOKEN等のunset＋暗黙トークン無効化）、認証なしで公開モデルを取得する形に修正済み。ユーザーの再ログイン作業は不要。
- 第1便はこれで全タスク着地（T1R・T1-5a はスウォーム取り込み、T3・T4・T5 は総監督受け入れ）。

## 2026-12-04 15:2x -- 第2便フォローアップ再実行ラン (run 3f83db07, thread 39) 総監督裁定
- 結果：swarm status done、T1/T2/T3 すべて failed 扱い、main へのマージ 0 件。
- T1（HFベースライン修正・再実測）：総監督が実物確認のうえ main へ取り込み済み（merge 4ad67ed）。bench_hf.py:176 でウォームアップ後に torch.cuda.reset_peak_memory_stats() を呼ぶこと、nvidia_smi 生出力を hf/nvidia_smi.log へ逐次追記・flush することを確認。results.json は実測値（512: TTFT 54.3ms・decode 39.36 tok/s、4096: 205.5ms・38.89、32768: 1959.2ms・38.26、各5サンプル・中央値/IQRつき）。検証役の失敗は Codex 枠切れによるもので、成果物は凍結条件を満たす。
- 原因の訂正：失敗理由に表示された Reading additional input from stdin... は誤解を招く表示。実行記録 exec 167〜170 を確認すると、Codex の実行は枠上限（try again at 3:40 PM）で死んでおり、アプリが stderr の最終行（Codex が非TTY時に出す案内行）をエラーとして拾っているだけ。stdin 閉鎖のバグではない。再発時はまず実行記録の出力全文の turn.failed を見ること。
- 未了：T2（vLLM・SGLang）は T1 依存で未着手、T3（5世代煙試験）は Codex 枠切れで失敗。両方とも Codex 枠リセット（15:40）後の 15:45 予約ジョブで再実行する。

## 2026-12-04 17:2x -- 第2便フォローアップ（まとめ役 Claude、run 3d058ade、thread 39）総監督裁定
- 結果：60分上限＋進行処理の内部エラーで swarm status failed。T1・T2 とも failed 扱い。
- T1（vLLM・SGLang実測）：**総監督が実物確認のうえ main へ取り込み済み（merge 05c60fa）**。BASELINE.md は正直で完成度が高い：HF 実測（512: 39.36、4096: 38.89、32768: 38.26 tok/s）、vLLM は合格判定上「未達」（torchcodec CUDA13 問題→CUDA 12.9 torch の named symbol not found、回避策上限に達したところで記録）、SGLang も「未達」（同原因→FlashInfer JIT の ninja 不在）。理由・試行・生ログが attempts/ に残っている。追加試行で得た vLLM 参考値（512: 408.39、4096: 392.45、32768: 342.92 tok/s）は reference/ として明確に分離され、合格判定に使っていない。検証役の5点の差し戻しにも対応済み（参考記録の分離、VRAM の意味の違いの注記、WSL nvidia-smi の一覧漏れの注記など）。
- Flight-2 の MVP 判定 (1)「3ベースラインの実測」は、飛行第2便のゴールで認めた「動かない場合は理由＋生ログを正直に記録」で満たす。HF 実測＋vLLM 参考値＋SGLang 未達理由あり。倒すべき目標は vLLM 参考値の約 400 tok/s（HF の約10倍）。
- T2（5世代煙試験）：Antigravity 週次枠 0%（回復 12/8 15:19 JST）のため通し実行できず、差し戻し上限で失敗扱い。ただし作業コピーには通し実行の記録があり、Codex の有効変異 2件（38.28 / 39.98 tok/s）と初期プログラム 40.05 tok/s が確認済み。12/8 15:21 に自動再実行する systemd ユーザータイマー（qwen-smoke-3d058ade-t2.timer）を確認済み。再実行後は作業コピーを確認し、条件を満たせば main へ取り込む。
- 未了の follow-up：SGLang の次の一手は文書に記録済み（venv の bin/ninja を PATH に入れ、CUDA 12.9 の nvcc とヘッダを CUDA_HOME に設定）。MVP の判定には不要だが、ベースライン完成度を上げるなら別タスクで。

## 2026-12-05 — 設計書「Qwen3.5-0.8B を Tesla T4 で速くする設計案」の取り込み（ユーザー共有、総監督評価）
- 案1（LM head の二段選別、exact-lm-head 着想）：**本番進化の候補島として採用**。上界で除外するため greedy の argmax が厳密に一致し、精度の門と喧嘩しない。4090 では LM head 読み込みは約509MB/ステップ≈0.5ms で、最適化が進んだ段階（vLLM 参考値 約400 tok/s 級）では全体の約2割になる見込み。基底（64/256次元）は実隠れ状態から事前計算する。
- 案3（投機デコード×案1の連携、Strata 着想）：**採用し、既存の MTP 候補と統合**。順序は prompt lookup（追加モデル不要）→ MTP 自己投機。予測トークンを元の重みで先採点し、その得点を案1の暫定首位にして候補除外を強める連携を明記する。
- 案2（DeltaNet 状態反映の位相分散、DeltaLog 着想）：**保留**。4090 では恩恵が p95 平滑化に限られる見込みで、演算の再結合による FP32 丸め順の変化が精度の門に触れるリスクがある。やる場合は token 一致率を監視する別枠実験として。
- 会話チェックポイント再利用（KV＋再帰状態）：**保留**。decode 速度ではなく TTFT・対話用途の機能のため別テーマ扱い。
- 計測作法として引き継ぐ：LM head と GDN の部品別プロファイル、トークン間隔の p50/p95 記録、A/B 交互測定。T4 固有の数値と FP16 経路は引き継がない（4090 は BF16 ネイティブ、参照も BF16）。
- 原文と評価の写し：Muse 側 `~/workspace/goals/qwen3-5-0-8b-dedicated-inference-engine-evolution/hidden_files/ref-qwen35-t4-design-2026-12-05.md`。

## 2026-12-06夜 — 煙試験の前倒し再実行×2、いずれも未達（総監督の直接実行）
- Antigravity の週次クォータは見込み（12/8 15:19）より早く 12/6 23:17 JST に 100% へ復帰（実機で確認、次回リセット 12/13 23:18 JST）。ユーザーが GPU を空けたため、同夜に再実行を2回実施（作業コピー T2、reruns/20261206T142113Z と 143251Z）。
- 結果は2回とも同型：gen0 初期プログラム correct（42.1 / 41.2 tok/s）、Codex は correct な変異2件ずつ、しかし条件未達。
  - **Antigravity は2回とも全パッチ試行が「LLM response content was None」で失敗**（クォータ不足ではない）。12/4 の小さな課題では ACP 経路で変異が取れた実績があり、今回の長い課題・長い応答で応答が空になる仕組み側の問題とみる。切り分け未実施（次アクション）。
  - **Claude は2回とも torch.compile（fullgraph）案を出し、2回とも評価で落ちた**。パッチ適用自体は成功するようになった（短い SEARCH 指定の効果）。モデルが「最も効くはずの案」に固執する形で、タスク説明へ既知の行き止まり（torch.compile fullgraph はこのモデルで成立しない）を明記すれば回避できる見込み。
- 12/8 15:21 のタイマーは残置するが、このままでは Antigravity が同じ落ち方をする可能性が高い。12/7 に (a) Antigravity の空応答の切り分け（必要なら空応答も ACP 基盤失敗として `agy -p` フォールバック対象に広げる）、(b) タスク説明への行き止まり明記、の2点を先に直すのが本筋。

## 2026-12-06深夜 — Antigravity 空応答の切り分け結果（総監督）
- ACP の会話記録（`~/.gemini/antigravity-cli/brain/*/…/transcript.jsonl`）を確認：1件は明示の API エラー「HTTP 503: No capacity available for model gemini-4-hydrogen-high」、他も応答が生成されず数秒で打ち切られていた。
- 公式 CLI の素の経路（`agy -p`、一言だけ返す trivial な依頼）でも約70秒応答なく `interrupted` で終了。つまり今夜は **Antigravity 側のサーバ容量・調子の問題**であり、こちらの実装・クォータ・課題の長さは無関係。前項の「長い課題で取りこぼす仕組み側の問題」という見立ては訂正する。
- したがって今夜の再々実行は見送り。復旧待ちが正解で、12/8 15:21 のタイマーに委ねる。
- Claude 対策は実施済み：作業コピー T2 の `run_smoke.sh` の課題文に「torch.compile（fullgraph 含む）はこのモデルで評価落ちする既知の行き止まり」と明記し、ブランチ `swarm/3d058ade/T2` にコミット（acc8bbe）。12/8 のタイマーは同じスクリプトを使うため自動で効く。

## 2026-12-07 — VPOの多様性の考え方だけを本番進化で試す（ユーザー決定）
- 発端：Sakana AI Labsのポストで知った VPO（arXiv:2605.22817、NeurIPS 2026）の「多様な解の集合を保つ」という考え方を、自分のプロジェクトに活かせないかという話。あわせて提案した Freehand 案（自作のエージェント管理ツールの軽量ハーネス実験）は見送り、VPO 案だけ試すとユーザーが決めた。
- VPO 自体はモデルの学習手法で、凍結したフロンティアモデルを変異子に使う ShinkaEvolve には直接は使えない。借りるのは考え方だけ：(1) 変異子にトレードオフの異なる変異（速さ重視／メモリ重視／単純さ重視）を集合として一度に出させる、(2) 選択時に CodeRankEmbed（閾値 0.7880）でアーカイブ内の既存候補と近すぎる変異を落とす（精度ゲート通過が前提）。
- 時期と範囲：Flight 2 のスモーク条件（3系統すべてから有効な変異1件以上）が満たされた後、本番進化の1つの島だけ。12/8 の再実行とそのスクリプトには触れない。
- 狙い：12/6 の再実行で Claude が2回とも同じ torch.compile 案を出して落ちた「多様性の崩壊」への対策。
- 合格条件：試験島で、世代ごとに受理された変異の中にペアワイズ類似度が閾値未満の組み合わせが2件以上あり、かつ精度ゲート（token-match ≥98%、perplexity劣化 ≤1%）を満たすこと。通常の島と多様性を比較して記録する。
- 詳細：Muse 側 ~/workspace/goals/qwen3-5-0-8b-dedicated-inference-engine-evolution/hidden_files/plan-vpo-diversity-trial-2026-12-07.md

## 2026-12-08 — 煙試験クリア、Flight 2 の MVP 条件が全部そろった（総監督確認）
- 12:01 開始の再実行（rerun 20261208T030956Z）で検証 EXIT=0。5世代完走し、初期プログラム 40.5 tok/s、Codex 2件（41.07 / 41.21）、Claude 1件（41.26）、Antigravity 1件（39.79）、すべて correct=true。凍結条件 (3) を満たした。
- 効いた手当て2件（いずれも T2 の run_smoke.sh の課題文への明記）：(1) torch.compile は行き止まり（Claude が2回連続で同案を出して評価落ち → 次回から別案になり合格）、(2) 道具を使うな・文章だけで返せ（Antigravity がファイル探索の道具呼び出し→権限拒否で空応答になっていた → 素直にパッチを返して合格）。
- Antigravity の 12/6 夜の空応答はサーバ側 503（容量不足）で、12/8 昼には復旧していたことも確認済み。途中の失敗した再実行（12/6 ×2、12/8 1回目）も含め、全記録をブランチ経由で main に取り込み済み。
- 残るのは本番進化の判断（世代数、文脈長の優先順位、島の割り当て、精度ゲートの最終値）と、VPO 多様性トライアル（ユーザー決定済み、Flight 2 通過後・本番の1島のみ）。

## 2026-12-08 — 本番進化 第1弾（通常／T4テーマ 各20世代）結果
- 両ランとも正常終了（EXIT=0）。通常テーマ：評価19件中18件が正しい変異（Codex 5/5、Claude 8/8、Antigravity 5/6）、最速は Antigravity の gen18 で **42.07 tok/s**（初期 40.97 から +2.7%）。T4テーマ：評価16件中9件が正しい変異（Codex 3/6、Claude 6/10、Antigravity は選択されず試行0件）、最速は Claude の gen8 で **41.83 tok/s**（初期 41.69 から +0.3%）。
- 所見：進化の仕組みは本番規模でも回るが、伸びは小さい。現在の編集形式（EVOLVE-BLOCK 内の1〜4行パッチ、CUDA Graph 禁止、アルゴリズム変更禁止）では小さな手直ししかできず、T4 の本命（LM head 二段選別など）はこの形式では書けない。vLLM 参考値（約400 tok/s）との差を詰めるには、編集範囲を広げた「大きな手」フェーズ（ブロック単位の書き換え、新規カーネル追加、場合により CUDA Graph 解禁）が要る — ユーザー判断待ち。
- VPO 多様性トライアルはこの2テーマの結果と比較する形で次に実施する（ユーザー決定 2026-12-07）。

## 2026-12-08 — 大きな手フェーズの設計を凍結（ユーザー選択 B）
- Neon の原案を総監督が照合して採用。設計は `task/qwen/BIGMOVES_DESIGN.md` に凍結（合格条件9項目）。
- 要点：合格条件は「部品（LM head 二段選別）で設計目安を満たし、全体では悪化させない＋統合されていること」。全体5%短縮は Amdahl（head は現状の約2%）のため次フェーズへ先送り。1島・最大12世代・総評価24個体・進化ラン上限2.5時間。精度ゲート不変、`evaluate.py` 無改変。
- 前提照合：土台モデル経由の logits が通常経路と完全一致（差 0.0）を確認済み。
- 次は Phase 0（ベースライン確定）→ Phase 1（基底の事前計算＋計測ハーネス）から実装に入る。

## 2026-12-08 — 大きな手 Phase 0〜2 結果（T5 まとめ）
- **BASELINE**（`task/qwen/bigmoves/BASELINE.json`、T1）：無改変の initial.py で 41.41 / 39.80 / 41.05 tok/s、中央値 **41.049**、VRAM ピーク 1505 MiB。1 回あたりのばらつきは約 4%。
- **bench_screening**（`task/qwen/bigmoves/bench_screening.json`、T4）：10,000 ステップで上界違反 0、token_id 不一致 0、首位 logit の BF16 不一致 0。
  全幅採点率は p50 4e-6、p95 2.8e-5（生存行は最大 37 行）。head 単体は参照 0.548 ms に対して 0.382 ms（**ratio 0.697**）。
  ただし 2.2 節の Q 基底 + Cauchy-Schwarz 上界では 1 行も除外できなかった（`bench_screening_torch.json`、ratio 4.61）。そのため T4 は **INT8 粗採点の厳密上界**に切り替え、
  最終段は cublasLt を ctypes で直接呼んで参照とビット一致させた。**凍結設計 2.2 節からの逸脱で、総監督の事後承認が要る**（notes_T4.md）。
- **SEED_EVAL**（`task/qwen/bigmoves/SEED_EVAL.json`、T5）：シード `task/qwen_bigmoves/initial.py`（T4 の Triton 版をブロック内へ移植。B=1 では head を CUDA グラフで再生し、ステップごとのホスト同期をしない）。
  精度は毎回完全一致（一致率 1.0、ppl_ratio 1.0）。正式の 3 回の中央値は **41.008 tok/s（0.999 倍）**、確認方法を 1 回実行したときは **42.239（1.029 倍）**。同じプロセスでの A/B は 1.013 倍。
  **E2E はベースラインとノイズの範囲で同じ**で、「中央値 ≥ ベースライン」は実行ごとに通ったり通らなかったりする。
  理由：1 ステップ約 23 ms の大半は `model.model` の CPU 起動コスト（約 2,000 演算/ステップ）で、head の GPU 短縮は CPU の陰に隠れる（notes_T5.md）。VRAM ピークは 1750 MiB（1.16 倍）。
- 各タスクの記録：`task/qwen/bigmoves/notes_T1.md`〜`notes_T5.md`。
- **未実施**：
  - ステップレイテンシ p95 の計測ラッパー（総監督注記 2：evaluate.py は無改変のまま `decode_greedy` を薄く包んで測る）。T1 は中央値と VRAM だけを凍結しており、合格条件 6（p95 ≤ 102%）は未計測。
  - Phase 3 の進化ラン設定（1 島、`patch_types=["full","diff"]`、最大 12 世代・24 個体・2.5 時間、変異子モデル固定、シード `task/qwen_bigmoves/initial.py`）。
    E2E を伸ばす余地は head ではなく `model.model` の CPU 起動コスト（DeltaNet のカーネル化、デコードステップの CUDA グラフ化）にある。課題文でここへ誘導することを推奨する。
  - INT8 方式（2.2 節からの逸脱）の承認。cublasLt の内部アルゴリズム（algoId 13 / customOption 11）への依存は、初期化時の全幅一致チェックで検出する。

## Supervisor ruling 2026-12-08 (big-moves Phase 1-2, swarm thread 40)

### Design amendment: screening bound method changed (CS projection -> INT8 quantization-error bound)
- The frozen design section 2.2 (Cauchy-Schwarz residual bound over 64/256-dim projections) was implemented faithfully in T4 and PROVEN infeasible with measurements: one-sided slack median 55.5 (k=64) / 37.5 (k=256) vs the rank-1 to rank-12416 logit gap median 18.2; zero rows pruned for all 3 bases and both dims (bench_screening_torch.json: full_eval_rate 1.0, head ratio 4.61). The bound is valid (0 violations) but 30-50x looser than the true error. Evidence: task/qwen/bigmoves/notes_T4.md + logs/T4/feasibility*.log. The worker stopped and escalated twice instead of faking a pass - correct conduct per GUIDELINES.
- Adopted instead: per-row symmetric INT8 coarse scoring with bound |s_i - c_i| <= b_i*||h|| from the quantization error ||w_i - wq_i|| (plus FP32 accumulation margins), survivors rescored with the reference cuBLAS algorithm so top-1 id and BF16 logit are bitwise identical to full-width F.linear+argmax. This is the fallback the original T4 design doc itself specified ("if the two-stage does not reach the INT8 one-stage, keep the simple one-stage").
- Frozen numeric conditions are UNCHANGED and now MET: cond.2 exactness 0 violations / 0 token mismatches / 0 top1 BF16 mismatches over 10,000 steps; cond.3 full-eval rate p95 = 2.8e-05 (<= 0.050); cond.4 head-only p50 ratio 0.697 (<= 0.800; 0.382 ms vs 0.548 ms). Cond.5 (basis comparison) is superseded by this amendment: the INT8 route uses no basis; the torch comparison is preserved in notes_T4.md (residual rate Q_hidden < Q_weight < Q_rand, all prune 0).
- T4 implementation note: final-stage rescore depends on matching the reference cublasLt algorithm choice; the head self-checks full-width agreement at init and raises on mismatch (documented in notes_T4.md).

### Phase 0 baseline (T1, landed/pass)
- BASELINE.json: initial.py x3 = 41.41 / 39.80 / 41.05 tok/s, median 41.05, VRAM peak 1505 MiB, revision 2fc0636...

### T5 seed integration: gate PASS, condition 6 OPEN
- Seed (task/qwen_bigmoves/, supervisor-merged 5bae8e7): evaluate.py + prompts byte-identical to task/qwen (cmp verified in the task verify run); accuracy gate passed; speeds x3 = 42.23 / 39.88 / 40.29, median 40.29 = 98.1% of baseline median 41.05. Condition 6 (>=100%) NOT met - recorded as open, not relabelled.
- Suspected cause: per-step integration overhead (kernel launches + a per-step .item() sync in _screen_argmax) exceeding the 0.166 ms/step head saving. One bounded fix round (thread 41) targets this; if the median still falls short, escalate to the user before Phase 3.

## Supervisor note 2026-12-08: condition 6 CLOSED (thread 41, T5fix-A/B)
- Profiling (T5fix-A) isolated the integration overhead; fix (T5fix-B) graph-replays the screening-head kernels per step (_decode_fast). Exactness machinery untouched (kernels, bounds, margins, CAP=64, final-stage cublasLt match, init full-width check all unchanged; diff limited to decode_greedy onward). Backbone / whole-step graph capture NOT touched (Phase 3+ scope per design).
- Official measurement: evaluate.py x3 medians 42.64 / 41.55 / 42.05 -> median 42.05 >= baseline 41.05. Condition 6 (>=100%) MET. Caveat kept on record: within-run variance is large (37.5-43.6 tok/s across timed runs), so the margin is thin; Phase 4 will re-confirm with the frozen protocol.
- Phase 0-2 pass conditions now: 1,2,3,4,6,8,9 met; 5 superseded by the INT8 amendment; 7 belongs to Phase 3.

## Big-moves phase COMPLETE 2026-12-08 (supervisor-verified, Phase 3+4)
- Phase 3 production run (results/bigmoves, EXIT=0): 8 individuals evaluated (gens 0,1,3-8; UCB skipped 2 and 9, Antigravity never selected). Full-patch individuals scoring >0: gen1 Codex 42.06, gen3 Claude 41.59, gen5 Claude 41.54, gen7 Codex 42.62 (best). 2 incorrect (score 0). Condition 7 MET.
- Phase 4 reproduction (user-approved re-run of the stored best program): gen7 program x3 via unmodified evaluate.py = 41.89 / 41.55 / 42.45 tok/s, median 41.89, all correct=true, token_match_rate 1.0. Consistent with the in-run 42.62 within known variance; above Phase-0 baseline median 41.05.
- Frozen conditions final: 1,2,3,4,6,7,8,9 MET; 5 superseded by the INT8 amendment (see ruling above). The structural-rewrite pipeline (full patches + Triton) and the exact INT8-screened head are established; whole-program gain over the original baseline is ~+2 to +4% (LM head was ~2% of step time, as the design predicted). The remaining speed frontier is the backbone (DeltaNet) and whole-step capture, deferred by design to the next phase.

## Backbone phase: Phase 1+2 PASSED 2026-12-08 (supervisor-verified)
- Phase 1 (threads 43+44; Claude hit its weekly limit mid-run, resets 02:00 JST; Codex finished): single CUDA graph of the full decode step on static buffers; token-perfect vs eager at ctx512 and ctx4096; pure step median 5.225 ms (SPIKE.json).
- Phase 2 (thread 45, Codex): integrated into task/qwen_backbone/initial.py. Unmodified evaluate.py: correct, token match 100%, ppl ratio 1.0, decode median 146.59 / 146.31 tok/s (two runs) >= MVP line 145. EOS cases token-exact vs eager; memory flat across repeated calls (2,026,773,504 B at all 9 points); graph capture occurs once during correctness calls and never inside timed runs. Conditions 5-8 MET (condition 6 margin is thin: ~1%).
- Remaining overhead vs the 5.23 ms pure step: prefill, head-overflow .item() readbacks (~0.68 ms/step in the Phase 2 harness), per-call glue. Phase 3 targets >=175 tok/s via in-graph kernel fusion (GDN first at 2.06 ms), batched EOS readback (K), workspace reuse.

## Backbone Phase 3 run 1 STOPPED by supervisor 2026-12-08
- Seed scored 147.28, then 5 consecutive Codex full-rewrite mutations all failed correctness (e.g. gen1: tokens differ between return_logits modes). Full rewrites of the 638-line graphed program are systematically too error-prone; results preserved in results/backbone_run1_full/.
- Run 2 switches patch mix to diff-dominant (full 0.25 / diff 0.75) and adds the return_logits consistency + small-local-changes guidance to the task message.

## Backbone Phase 3 evolution run (run 4) 2026-12-08: best 146.13, target 175 not reached
- Seed 145.01; gen1 Codex diff = 146.13 (correct); gen2 incorrect; gens 3-5 all failed at PROPOSAL stage (patch application: num_applied=0, SEARCH mismatch against the 638-line program; ideas themselves were sound, e.g. fused residual+RMSNorm). Shinka then wound down (EXIT=0, 3 individuals evaluated). Codex quota was NOT the cause (checked after: 5h window 61%, weekly 93%).
- Supervisor decision: stop blind-patching this large program via Shinka for now. One deterministic optimization round (thread 46) attacks the measured overheads instead (K-step readback batching, residual+RMSNorm fusion, prefill path), verify-gated at >=160 tok/s with token match 100%.

## Backbone phase COMPLETE 2026-12-08 (supervisor-verified)
- Phase 1 spike: single CUDA graph over the whole step, token-exact at ctx512/4096, pure step 5.225 ms. Phase 2 integration: 146.59/146.31 tok/s (line 145 passed).
- Phase 3: Shinka evolution ineffective on the 638-line graphed program (run 1: 5/5 full rewrites incorrect; run 4: best 146.13, then proposal-stage patch failures). Deterministic swarm round (thread 46) instead: exact residual+RMSNorm fusion + batched DeltaNet Q/K norm -> candidate_phase3.py.
- Phase 4: official evaluate.py x3 = 162.21/161.34/161.80 (median 161.80, all >=145, token match 1.0, ppl 1.0); boundary matrix 12/13 cells exact, one cell (prompt16/gen64) 98.44% >= 98% gate; evaluate.py diff empty. Frozen conditions 10-12 pass. Target line 175 NOT reached (-13.2); gap analysis in notes_phase3_det.md (needs replay -10.3% or prefill -27.7%; structural ceiling ~161 at holdout-diagnostic setting).
- Scoreboard: HF 39.4 -> big-moves 42.6 -> backbone graph 146.6 -> +fusion 161.8 tok/s (4.1x vs HF). vLLM reference ~408 remains the next-phase target (full kernel optimization / speculative decoding).

## Automation upgrades resume attempt 2026-12-09 (swarm thread 47, run abf189a91533) — FAILED on Codex weekly quota
- Resume scheduled 00:20 JST after the 5h-window reset (00:18 JST). Preflight at 00:21: Codex ok=true (5h window 0% used, weekly window 99% used).
- Goal re-posted (same automation goal: T1 precheck hook + backbone precheck, T2 failure-reason handover, T3 live 3-generation verification). Coordinator planned the 3 tasks; T1 worker died immediately on "You have hit your usage limit ... try again at Dec 10th, 2026 11:41 PM". The app retry died the same way, and the coordinator final report also failed on the same limit. T2/T3 never started (dependency on T1). Swarm finished 00:29:37 JST, all tasks failed / verdict unchecked, nothing merged.
- Billing re-check right after the run: Codex ok=false; 5h window 7% used (resets 2026-12-09 05:21 JST); weekly window 100% used, resets 2026-12-10 23:41 JST. The binding constraint is the weekly window, not the 5h window — the 00:18 reset was only the 5h window, and this run consumed the last ~1% of the weekly window (coordinator planning + T1 attempts).
- Nothing produced: no task/qwen_backbone/precheck.py, no task/qwen_backbone/notes_automation.md; repo HEAD unchanged (4627c68). Leftover worktree/branch swarm/abf189a9/T1 kept by the app (same as the previous run swarm/8dc289ef/T1).
- Lesson: the preflight checker reported Codex ok=true at 99% weekly usage, but 99% weekly means effectively no usable quota for a multi-call swarm run. Before the next resume, require visible weekly headroom (not just ok=true) — and check the weekly usedPercent explicitly.
- Next: retry only after the weekly reset (2026-12-10 23:41 JST); re-run the billing check first and confirm weekly headroom before re-posting the goal.

## Automation batch COMPLETE 2026-12-09 (supervisor-verified)
- Thread 47: T1 precheck hook + task/qwen_backbone/precheck.py merged; T2 failure handover merged. T3 live audit: 3-gen run EXIT=0, precheck ran for every candidate (6.2-7.2 s vs 21.5-24.5 s full eval), gen-2 prompts contained "## Recent failures to avoid" with gen-1 actual patch failure text (handover observed live).
- T3 gate caught a real regression: T2s _with_recent_failures() assumed results_dir and broke 38 suite tests (AttributeError on test runners). Thread 48 fixed it (suite back to baseline: only the known wandb failure), notes_automation.md closed with STATUS=PASS.

## VPO calibration STOP

- 本番の gen_1〜gen_19 から、適用済みの diff パッチを各世代につき1件、計19件採取した。gen_15 はパッチ適用に成功し、評価の正解ゲートで不合格だったため、適用済み変異として校正に含めた。
- CodeRankEmbed（リビジョン `3c4b60807d71f79b43f3c4363786d9493691f8b1`）で全171組を計測した。コサイン類似度は `0.9802286171348794`〜`1.0`。全組が厳密に `0.7880` を超えたため、判定を `STOP` とし、フィルタ実装と T2 の比較実験は開始しない。 [校正結果（task/qwen/vpo_calibration.json）](task/qwen/vpo_calibration.json)

## エージェント編成の知見の取り込み（2026-12-09）

- 出典: Wang et al. "Test-Time Compute Scales Better with Parallel Agent Teams" (arXiv:2611.09798)。10体×10チーム（掲示板共有）が100体個別に12課題中10課題で勝利、ただしデコード課題では約8%劣った。
- 取り込み決定: (1) 変異指示文に「成功した改善＋実測値」の自動差し込み（成功ボード）を、失敗引き継ぎと対で追加する。VPOラン完了後の自動化次便で実装。(2) 投機的デコードフェーズは独立系統の並行＋系統内の所見共有＋系統間の最良選択で設計する。(3) decode微最適化は独立系統＋最良選択を維持する。
- 詳細メモ: Muse側 hidden_files/ref-agent-teams-note-2026-12-09.md

## VPO diversity trial round 2 — comparison runs COMPLETE 2026-12-09 (supervisor-verified)

- Recalibration (Jaccard on diff tokens): same-type >= 0.70, different-type <= 0.0714, threshold 0.3857142857142857, decision PROCEED (task/qwen/vpo_calibration2.json). Filter + run_vpo.sh merged as e561c1c.
- Resume: quota checked 13:52 JST — Codex ok=true, 5h window 0% used, weekly window 16% used (resets 2026-12-16 08:48 JST). Claude ok=true. Antigravity weekly 0% remaining (not used by these runs: llm_models are codex + claude only).
- Launch gap fixed: task/qwen/.venv/shinka was missing in the main checkout (it only existed inside swarm worktrees); recreated with uv venv + uv pip install -e shinka before launching. Control and VPO runs launched 13:56-13:57 JST via run_vpo.sh, sequential, seed 12, 10 generations each (seed + 9 mutations).
- Results: both EXIT=0. Control: 9/9 mutations accepted, best 40.22 tok/s (gen 9, claude). VPO: 5 accepted / 4 diversity-rejected (similarities 0.50-1.00, incl. one exact repeat at 1.00); accepted pairwise Jaccard all < 0.3857 (max 0.200, mean 0.086) vs control mean 0.174 with 4/36 pairs >= threshold (max 1.00). All accepted passed the accuracy gate (token match 1.0, ppl ratio 1.0). Best VPO accepted 38.20 (gen 9, claude); seed 40.34. No new speed record.
- Verification: recorded diversity_max_similarity / nearest / prior_count match an independent recomputation from gen_N/edit.diff exactly (accepted gen 2/6/7/9; rejected gen 3/4/5/8). Frozen conditions (i)-(iii) all PASS. Control seed measured 21.49 once; re-measurement of the same program gave 40.55 — transient outlier, mutations unaffected (all measured on a warm GPU).
- Concurrency: a second resume mechanism dispatched runs-only swarm thread 52 at ~13:55; this job held the run_vpo.sh lock, so no duplicate ran; thread 52 finished with T1 failed. Results: task/qwen/results/vpo2_control, vpo2_trial.

## 投機的デコード Phase 0 開始と MTP 実測

- 固定リビジョンの Qwen3.5-0.8B を CUDA BF16 で測定した。ホールドアウト4件・各64生成トークンで、深さ1は 215/252（85.32%）、深さ2は第2単独 172/248、連続受理 166/248（66.94%）。深さ1の非有限行・一定行は各0、異なる top-1 は155。 [実測結果](task/qwen_spec/SPEC_SPIKE.json)
- 初回は深さ1の MTP と eager 検証を採用する。幅2の BF16 forward には逐次 greedy と異なる argmax が実測されたため、確定には逐次照合を使う。固定アドレスでの検証、受理長に応じた状態の復元と再生は後続の CUDA Graph 統合で扱う。 [設計と復元手順](task/qwen_spec/SPEC_DESIGN.md)

## 2026-12-09 — qwen_spec T1（MTP 深さ1 投機デコード Phase 1）のフォローアップ
- 結果は task/qwen_spec/SPEC_IMPL.json。13セル全一致、公式評価 correct=true（QWEN_SPEC_ENABLE=1）。(512,256) は受理 126/129、tokens/cycle 1.977（入力が疑似乱数 ID 列のため自然文スパイク値とは比較不可）。
- 速度は投機 16.7 tok/s、非投機 207.4 tok/s（同一プロセス・交互計測の中央値）。Phase 1 は eager の幅2試行と MTP 層を、変更のない幅1確定ステップに上乗せするため遅い。高速化には後続フェーズの幅2 CUDA Graph 化と、逐次照合を省ける同値性の確立が必要。
- 設計上の注意：既存の非投機静的デコーダは eager `model.model` と数値的に一致しない（初回実測で (1,64) の 52 トークン目で相違）。そのため幅1の受理判定・コミットは非投機と同じ固定側1ステップ graph で行い、eager `model.model` は固定側から隔離した幅2の暫定試行にだけ使った。試行失敗時の継続も固定側の幅1ステップで行う（指示書の「eager で継続」からの意図的な逸脱。eager で継続すると非投機経路との厳密一致が崩れるため）。

## 2026-12-09 — qwen_spec T1（MTP 深さ1 投機デコード Phase 2: 固定バックボーンの幅2検証）
- 結果は task/qwen_spec/SPEC_IMPL2.json（計測・検査は task/qwen_spec/verify_phase2.py の --measure / --check-evidence）。**Phase 2 は不合格（phase_passed=false）**。正しさは満たしたが速度が非投機を下回った。
- 実装: `_StaticDecoder.step2` が固定 [1,2] 入力 [p,d] を1回のグラフ再生・1回のレイヤー走査で処理する。各層で行0→行1を幅1 step と同じ `_layer_row`（同一 [1,1] 形状・カーネル・型変換）で処理し、行1は行0が書き戻した BF16 conv/recurrent と位置 L の KV を読む。head も行ごとの既存1行採点。この構造条件（`width2_rowwise_equivalent`）と「行0 argmax == d かつ d が EOS でない」が揃う全受理では試行の終状態を直接コミットし、幅1 graph の再生はゼロ。拒否は復元 graph の後 p だけを幅1 graph で再生する。
- 正しさ: 境界13セルすべて一致率 1.0、公式 evaluate.py は無効・有効とも correct=true（token match 1.0, ppl ratio 1.0）。照合モードで行別 argmax・受理後の全状態（18層 conv/recurrent、6層有効 KV、hidden、pending、history、overflow）・復元後状態がビット単位で一致。注入 argmax 不一致の逐次救済、試行失敗、overflow、EOS（受理候補が EOS を含む）、8192 上限、残枠1、再呼び出し、return_logits の従来経路も合格。
- 速度（同一セッション、公式 public.decode_tok_s）: 非投機 149.99、投機 116.65 tok/s。受理率 117/134 = 87.31%、tokens/cycle 1.867（ホールドアウト4件）。
- 区間（自然文ホールドアウト、402 試行）: draft 2.85 ms/試行（MTP eager 1層 + 全語彙 GEMV）、verify 9.20 ms/試行（退避 + 幅2グラフ）、rollback 5.22 ms/復元サイクル（51件、復元 0.05 ms + 幅1再生1回）、判定待ち 0.20 ms。単体再生は幅1 step 4.78 ms、幅2 9.09 ms（1.90倍）。
- 推定ボトルネック: **行別の幅2検証そのもの**。逐次と同値にするため各行が同じ形状の GEMV 等を再実行し重みを2回読むので、draft がゼロでも 9.09/(1+0.873) = 4.86 ms/token で幅1の 4.78 ms/token を超える。次点は eager MTP の draft（2.85 ms）。高速化には行をまとめた GEMM（M=2）で同値性を別途保証する方式か検証付きの別方式が必要だが、本タスクでは第三の方式に着手していない。
- 計測時、同じ GPU 上で llama-server プロセスが常駐していた（nvidia-smi で確認）。非投機の速度は過去の 146〜162 tok/s 帯と整合。

## 2026-12-09 — qwen_spec Phase 3（2行バッチの幅2検証＋MTP ドラフトの CUDA Graph 化）：phase_passed=false
- 証跡：task/qwen_spec/SPEC_IMPL3.json（候補 SHA-256 b85ad0ca…、同一セッション 71a89690…、RTX 4090 / CUDA 11.8 / torch 2.7.1）。
- 結果
  - 公式 evaluate.py：QWEN_SPEC_ENABLE=0 は exit 0・correct=true・decode 152.93 tok/s。QWEN_SPEC_ENABLE=1 は exit 0 だが **correct=false**（"Generated tokens differ between the two return_logits modes."）で、計測前に中断するため decode_tok_s=0.0。
  - 境界13セル：全セルで形状・全トークン一致（1.0）。
  - ホールドアウト4件（64トークン、EOS 無効）：受理率 116/135=0.859、tokens/cycle 252/136=1.853。field-notes だけ位置31から非投機と分岐（一致率 0.484）、他3件は 1.0。
  - 単体グラフ（位置64、50再生平均）：幅1 4.84 ms、幅2 5.76 ms（**目標 6.5 ms 以下を達成**、Phase 2 は 9.09 ms）、復元 0.05 ms、MTP ドラフトグラフ 0.94/0.95 ms（1/2ペア）。
  - ホールドアウト区間（1周ウォームアップ＋3周）：draft 平均 1.075 ms（405試行、**目標 1.0 ms は未達**。Phase 2 は 2.85 ms）、verify 5.79 ms（405）、rollback 5.23 ms（57復元サイクル）。
  - 参考（非公式・判定に不使用）：同一プロセスで evaluate と同じ手順の速度は OFF 150.8 / ON 166.5 tok/s。速度面では ON が上回るが、正しさの門で不合格。
- 不合格の原因（正しさ）：2行行列積（cuBLAS M=2）は幅1 GEMV（M=1）とビット一致しない（モデルの投影9形状中8形状で不一致。N=1 用 cuBLASLt アルゴリズムは N=2 で NOT_SUPPORTED）。全受理で幅2の終状態をそのままコミットするため BF16 丸め差が蓄積し（監査モード：行別 argmax 不一致 0、状態ビット不一致 116/135 試行、状態最大絶対差 0.75）、field-notes の位置31で 1 ulp 差（19.25 対 19.375）の argmax が反転した。evaluate.py は return_logits=True（幅1経路）と False（投機経路）の完全一致を要求するので不合格になる。
- 補助検査：field-notes 起点の注入不一致・EOS・反復呼び出し・注入失敗は上記の分岐のため不合格。同じ検査を warehouse-sql で行うと全て合格で、復元・逐次再確認・EOS・上限・overflow の仕組み自体は動いている。
- 残存ボトルネック（速度）：verify（GDN の再帰・conv・正規化などの小カーネルが層ごとに残り、幅1の 1.19 倍）、draft（全語彙 BF16 LM head GEMV 約0.58 ms＋ステージ時のホスト起動待ち）、拒否時の幅1再生。
- 次の判断材料（方式変更は本タスクでは行っていない）：投機 ON を公式の門に通すには、幅2の結果を幅1とビット一致させる（幅1側も同じ自作2行対応 GEMV に揃える等）か、全受理でも幅1の状態で確定する設計が必要。後者は Phase 2 と同じく速度で負ける見込み。

## Speculative decoding CLOSED (2026-12-09, user decision)
- Phases 3-6 (fast width-2 commit line) all failed the accuracy requirements: P3 strict
  bitwise (mode divergence), P4 project gate (match 0.871, ppl 2.97), P5 sequential
  recurrent updates (identical output - recurrent form exonerated), P6 near-tie guard
  (worse: 205/256, first divergence moved earlier; committed-state drift cannot be
  undone by local exact redo). Records: SPEC_IMPL3/4/5/6.json.
- Phase 2 (exact, width-1 commit) remains the correct speculative implementation of
  record at 116.65 tok/s - slower than the non-speculative path, so QWEN_SPEC_ENABLE
  stays OFF by default. Engine of record: task/qwen_backbone at 161.8 tok/s.
- Structural conclusion: at ~5 ms/step of weight-streaming-bound GPU work, a width-2
  verify pass cannot pay for itself exactly, and inexact commits diverge chaotically
  on natural text. Do not reopen without a new structural idea.
