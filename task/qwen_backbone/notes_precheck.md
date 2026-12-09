# Qwen backbone の事前検査

## CUDA 実機計測

作業コピーのルートで実行した。Python はメイン側の専用 venv にある Python 3.12.3。NVIDIA GeForce RTX 4090 上で CUDA BF16 を使用し、同じ venv にある Hugging Face のモデルキャッシュをオフラインで参照した。

```bash
HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 /usr/bin/time -f 'PRECHECK_WALL_SECONDS=%e' timeout 120s \
  /home/smorce/agent-manager-projects/qwen-shinka-engine/task/qwen/.venv/bin/python \
  "$PWD/task/qwen_backbone/precheck.py" "$PWD/task/qwen_backbone/initial.py"
```

終了コードは 0。512 トークンの入力から生成した `[1, 16]` のトークン列が、`return_logits=False` と `True` で一致した。モデルキャッシュとコンパイルキャッシュを保持した状態での、Python 起動と終了を含む壁時計時間は 8.46 秒だった。

PRECHECK_WALL_SECONDS=8.46

## GPU 不要の検証

テストは `shinka/tests/test_precheck.py` にある。Slurm のテストではランチャーとジョブ状態の応答を模擬した。

```bash
PYTHONPATH="$PWD/shinka" /home/smorce/agent-manager-local/swarm-worktrees/4c4c0bab54b1/T3/shinka/.venv/bin/python -m pytest shinka/tests -x -q -k precheck &&
  test -s task/qwen_backbone/precheck.py &&
  awk -F= '$1 == "PRECHECK_WALL_SECONDS" && $2 ~ /^[0-9]+([.][0-9]+)?$/ && $2 > 0 && $2 < 120 { passed=1 } END { exit !passed }' task/qwen_backbone/notes_precheck.md
```

確認コマンド全体の終了コードは 0。事前検査のテストは 14 件が通過し、3370 件が選択対象外だった。
