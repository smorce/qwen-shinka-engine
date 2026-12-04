# 初回モデルロード失敗（2026-12-04T12:22:23+09:00）

- 実行コマンド: `command.sh`（前回セッションの記録から逐語で回収）。
- 生ログ: `output_recovered.log`。**欠落あり**: 元コマンドは `2>&1 | grep -v Warning | tail -30` を通しており、
  Warning を含む行と末尾 30 行より前の出力（トレースバック先頭・transformers の警告）は当時から保存されていない。
  回収できたのはこの末尾 30 行（`grep -v Warning` 後）のみ。
- 終了コード: **欠落**。パイプ末尾の `tail` の終了コード（0）しか得られず、python 自体の終了コードは記録されていない。
- 原因: `use_kernels` 未指定・`USE_HUB_KERNELS` 未設定のため transformers 5.26.0 + kernels 0.19.1 が
  Hub カーネル `kernels-community/fla`（version 3）を解決しようとし、`HF_HUB_OFFLINE=1` かつローカルキャッシュ無しで
  `ValueError: Version 3 of 'kernels-community/fla' is not available in the local cache ...` で失敗。
- 対処: bench_hf.py は `use_kernels=False` と `USE_HUB_KERNELS=NO` で読み込む（Hub からリモートカーネルを取得・実行しない）。
- 再現試行: 同じコマンドをパイプ無しで再実行した完全ログと終了コードは `../20261204-122850-initial-load-failure-repro/`（EXIT=1、同じ ValueError を再現） を参照。
