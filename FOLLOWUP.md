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
