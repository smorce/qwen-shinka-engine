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
