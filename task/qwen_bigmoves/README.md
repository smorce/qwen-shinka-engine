# task/qwen_bigmoves — 「大きな手」シード（Phase 2、T5）

## 目的
`task/qwen` と同じ評価（無改変の `evaluate.py`、精度ゲート：一致率 ≥ 0.98・PPL 比 ≤ 1.01、スコア＝ホールドアウト全件 tok/s の中央値）の下で、
`EVOLVE-BLOCK` の全書き換え（`full` パッチ）と Triton カーネルの追加を前提にした進化ランの**シード**を置く場所。
シードの `decode_greedy` は、各ステップで `model.model(...)` から最終隠れ状態 `h` を取り、次トークンを
**二段選別 LM head**（T4 の `task/qwen/scripts/screening_head.py` の Triton 版をブロック内に自己完結で移植したもの）で決める。
設計の正本は `task/qwen/BIGMOVES_DESIGN.md` 2.1 節。

## ファイル
| ファイル | 内容 |
|---|---|
| `evaluate.py` / `prompts_evolve.json` / `prompts_holdout.json` | `task/qwen` からの無改変コピー（`cmp` で一致） |
| `initial.py` | `task/qwen/initial.py` のコピーで、`# EVOLVE-BLOCK-START`〜`# EVOLVE-BLOCK-END` の間だけを書き換えたシード |

## 実行方法（共有 venv のみ。pip install しない）
```bash
PY=/home/smorce/agent-manager-projects/qwen-shinka-engine/task/qwen/.venv/bin/python
$PY task/qwen_bigmoves/evaluate.py --program_path task/qwen_bigmoves/initial.py --results_dir <結果ディレクトリ>
```
`evaluate.py` は `TASK_DIR = Path(sys.prefix).resolve().parent`（= 共有 venv の親 = メイン側の `task/qwen`）を基準にする。
そのため、ホールドアウトは `task/qwen/prompts_holdout.json` を読み、外側一致の検査も `task/qwen/initial.py` と比べる
（このディレクトリのコピーは参照用で、評価には使われない）。

## 外側一致の制約
`evaluate.py` は候補の `EVOLVE-BLOCK` の**外側**が `task/qwen/initial.py` と**バイト単位で一致**することを検査する。
追加の import（`triton`、`triton.language`、`torch.nn.functional`、`ctypes`、`gc`、`json` など）、Triton カーネル、補助関数、
モジュールレベルのキャッシュ変数は、すべてブロックの**内側**に置くこと。`os`・`sys`・`Path`・`torch`・`MODEL_REVISION` は外側で定義済みのものを使う。
`decode_greedy(model, input_ids, max_new_tokens, eos_token_id=None, return_logits=False)` のシグネチャと戻り値の契約は変えない。

## シードの構成（initial.py のブロック内）
- 初回呼び出しで `model.lm_head.weight` から行ごと対称 INT8 量子化と行ごとの厳密な誤差上界係数を GPU 上で作り、
  `(成果物パス, device, weight.data_ptr())` をキーにモジュールレベル `_HEAD_CACHE` にキャッシュする。
- 選別：(1) INT8 粗採点 + 上界・下界（融合 Triton）→ (2) τ − δ で生存行を圧縮 → (3) 生存行（≤ 64）を集める →
  (4) 参照 `F.linear` が全幅で使う cublasLt アルゴリズムで採点（ビット一致）→ (5) 最大値・同点は最小 ID。
- B=1 では (1)〜(5) を CUDA グラフに捕捉して再生し、ステップごとのホスト同期をしない。生存行の最大数を GPU に記録し、
  decode の最後に 1 回だけ確かめ、64 を超えたステップがあれば同期版（全幅 `F.linear` に落とす）で最初からやり直す。
- `return_logits=True` のときだけ `step_logits[:, step, :] = F.linear(h, model.lm_head.weight)`（全幅、model.dtype）を書く。トークンは選別 head の出力。
- 詳細と注意点は `task/qwen/bigmoves/notes_T4.md`（上界の導出・cublasLt 依存）と `notes_T5.md`（統合と計測）。

## LM_HEAD_ARTIFACTS_DIR（成果物ディレクトリ）
- 設定されていればそのパス、なければ `Path(sys.prefix).resolve().parent / "artifacts" / "lm_head_basis" / MODEL_REVISION`
  （= `task/qwen/artifacts/lm_head_basis/<model_rev>/`）。基底は `Q_hidden` 固定。
- 現在のシード（INT8 粗採点版）は基底の射影成果物を**使わない**（2.2 節の Q 基底上界では 1 行も除外できないため。notes_T4.md）。
  ディレクトリに `manifest.json` があれば `model_revision` だけ照合し、違えば `ValueError` にする。進化で Q 基底を使う変異を書く場合はここから読む。
- 成果物の生成（T2 のスクリプト、セットアップ時に 1 回）：
  ```bash
  $PY task/qwen/scripts/build_lm_head_artifacts.py [--out-dir DIR]        # 生成（既定は上の既定パス）
  $PY task/qwen/scripts/check_lm_head_artifacts.py [--artifacts-dir DIR]  # sha256・形状・プロンプト非重複の検査
  ```

## 計測結果
`task/qwen/bigmoves/SEED_EVAL.json`（3 回の評価、BASELINE.json との比率）と生ログ `task/qwen/bigmoves/logs/T5/`。
