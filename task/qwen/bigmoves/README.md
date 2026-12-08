# task/qwen/bigmoves

大きな手フェーズ（設計の正本は `task/qwen/BIGMOVES_DESIGN.md`）の証跡置き場。各タスクの成果 JSON（`BASELINE.json` など）、生ログ（`logs/T*/`）、範囲外の気づき（`notes_T*.md`）を置く。失敗した試行のログも消さずに残す。

## 共有 venv

```
PY=/home/smorce/agent-manager-projects/qwen-shinka-engine/task/qwen/.venv/bin/python
```

- メイン側で `bash task/qwen/setup_venv.sh` を実行して作る（gitignore 済み。依存は `task/qwen/requirements.txt` に固定。pip install はしない）。
- モデルキャッシュは同じ venv の `hf-home`。
- `evaluate.py` は venv の親（メイン側 `task/qwen`）を TASK_DIR とみなし、そこの `initial.py` と `prompts_holdout.json` を参照する。

## BASELINE.json の取り方（Phase 0）

作業コピーのルートで、他の GPU 作業が走っていないことを確かめてから実行する。

```bash
for i in 1 2 3; do bash task/qwen/bigmoves/logs/T1/run_one.sh task/qwen/bigmoves/logs/T1/run$i; done
$PY task/qwen/bigmoves/logs/T1/make_baseline.py
```

- `run_one.sh` は無改変の `evaluate.py` を無改変の `initial.py` に対して1回実行する。出力を `runN/run.log` に tee し、前後の `nvidia-smi` を `runN/nvidia_smi_{before,after}.log` に保存する。
- `make_baseline.py` は各回の `correct.json` と `metrics.json` から数値をプログラムで転記する。`median_tok_per_sec` は3回の `decode_tok_s` の中央値、`vram_peak_mib` は3回の最大値。
- GPU 確認スニペット（SETUP.md）の出力は `logs/T1/gpu_smoke.log`、venv 構築ログは `logs/T1/setup_venv.log` に置いた。
