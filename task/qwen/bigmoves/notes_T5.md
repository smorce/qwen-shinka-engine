# notes_T5（Phase 2 シード統合 task/qwen_bigmoves）

## 結論
- `task/qwen_bigmoves/initial.py`：外側は `task/qwen/initial.py` とバイト一致（evaluate.py の `_outside_block` で確認）。ブロック内に T4 の Triton 版
  （INT8 粗採点の厳密上界 → 生存行の圧縮 → 64 行を集める → 参照と同じ cublasLt アルゴリズムで採点 → 最大値・最小 ID）を自己完結で移植した。
- 精度ゲートは毎回完全一致（token_match_rate = 1.0、ppl_ratio = 1.0）。これまで評価 8 回（trial1、trial2、run1〜3、確認方法の 3 回）のすべてで correct=true。
- 速度は**ベースラインとほぼ同じで、差はノイズの範囲内**：
  - 正式の 3 回（`logs/T5/run{1,2,3}`、SEED_EVAL.json の runs）：41.008 / 40.684 / 41.878、中央値 **41.008**（BASELINE 41.049 の **0.999 倍**。合格条件にわずかに届かない）。
  - 確認方法を 1 回実行（`logs/T5/verify1.log`、exit=0）：42.239 / 42.410 / 41.244、中央値 **42.239**（1.029 倍。合格）。
  - 同じプロセスで交互に A/B（`logs/T5/diag_ab_graph.log`）：seed/base = 1.013。GC を止めた変種（`diag_ab_gc.log`、不採用）では 1.001。
  - 合格判定（中央値 ≥ 41.049）は実行ごとに通ったり通らなかったりする。数値は偽らず両方を SEED_EVAL.json に残した（`runs` と `verify_run`）。

## なぜ E2E が伸びないか（考察、`logs/T5/diag_step.log`・`diag_sync.log`）
- 1 ステップ約 23 ms のほぼすべては `model.model` の **CPU 側の起動コスト**（1 ステップあたり約 2,000 個の aten 演算。素の PyTorch の DeltaNet フォールバック）。
  ホスト同期はない（sync debug の警告 0 件）。GPU は CPU を待っているので、head の GPU 時間（参照 0.59 ms → 選別 0.31 ms）は大半が CPU の陰に隠れる。
- そのため E2E に効くのは head の **CPU 起動コスト**のほう。T4 の実装をそのまま移すと CPU 時間は 0.38 ms/step（`cnt.item()` の同期で CPU の先行が止まる）で、
  参照（linear + argmax、0.02 ms）より重い。trial1（同期版）は 40.32 tok/s、同じ時刻のベースライン（`diag_baseline1`）は 41.24 だった。
- 対策（ブロック内で実施）：
  1. ステップごとのホスト同期をなくした：生存行数の最大値を GPU 上に記録し、decode の最後に 1 回だけ確かめる。64 を超えたステップがあれば、
     同期版（超えたら参照と同一の全幅 `F.linear`）で**最初からやり直す**（後続トークンが変わり得るため）。T4 の 10,000 ステップでは最大 37 行で、やり直しは起きない見込み。trial2 は 40.91 tok/s。
  2. B=1 では選別 head の 5 本（Triton 4 本 + cublasLt）を CUDA グラフに捕捉して再生する（ステップあたり copy 1 回 + replay 1 回）。捕捉はモデル全体ではなく head だけ。
- 上限：E2E を確実に上げるには `model.model` の CPU 起動コストを減らす必要がある（DeltaNet のカーネル化、デコードステップ全体の CUDA グラフ化）。
  これは設計 (1) の先送り事項で、Phase 3 の進化か次のフェーズの仕事。head 単体の改善だけでは、E2E は ±1% 程度しか動かない。ばらつき（1 回あたり 36〜42 tok/s）より小さい。

## 設計との差分・判断
- 成果物ディレクトリ：指示どおり `LM_HEAD_ARTIFACTS_DIR` か `Path(sys.prefix).resolve().parent/artifacts/lm_head_basis/MODEL_REVISION` を解決し、キャッシュキーに含めた。
  ただし T4 の Triton 版は基底の射影成果物を使わない（2.2 節の Q 基底上界では除外 0 行。notes_T4.md。総監督の事後承認待ち）。そのため Q_hidden のテンソルは読み込まず、
  `manifest.json` があれば `model_revision` だけ照合する（不要な VRAM 約 131 MB を避けた）。進化で Q 基底を使う変異を書く場合はここから読める。
- `return_logits=True` のとき：`step_logits[:, step, :] = F.linear(h, W)`（全幅、model.dtype）。トークンは選別 head の出力。両モードでトークンが一致することは evaluate.py が検査している（全回通過）。
- 同期版（`sync=True`）は B>1 にも使う。B>1 は行ごとのループで、最適化していない。
- VRAM ピーク：1750 MiB（BASELINE 1505 MiB の 1.16 倍。INT8 W 約 243 MiB と作業バッファ）。

## ログ（logs/T5/）
- `run{1,2,3}/`：正式の 3 回（run.log、metrics.json、correct.json、計測直前の nvidia-smi）。
  `nvidia_smi_before.log` のプロセス欄は、grep が自分（claude/bash）のコマンド行に一致していたので、python 実行ファイルの行だけに後から絞った（ログ中に注記あり）。3 回とも他の評価やベンチは走っていない。
  別ユーザーのサービス（avatar-ui、CPU 約 74%）は常時動いていた。CPU が律速の計測なので、ばらつきの一因の可能性がある。
- `trial1/`（同期版。T4 そのまま）と `trial2/`（同期なし、グラフなし）：途中版の評価。両方とも correct。ソースは残っていない（構成は上の対策 1・2 の差分）。
- `diag_baseline1/`：同じ時刻に無改変の task/qwen/initial.py を評価した結果（41.24）。
- `diag_step.py/.log`、`diag_sync.py/.log`、`diag_ab.py`、`diag_ab_graph.log`、`diag_ab_gc.log`、`variant_gc_initial.py.txt`（不採用の GC 停止版）。
- `verify.sh` / `verify1.log`：指定の確認方法の原文と、その出力。
- `make_seed_eval.py/.log`：SEED_EVAL.json を生成したスクリプト（転記のみ）。
