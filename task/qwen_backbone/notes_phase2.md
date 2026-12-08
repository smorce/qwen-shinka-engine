# Phase 2 実測

## 実行環境

- GPU は NVIDIA GeForce RTX 4090（24,564 MiB、Windows ドライバー 528.24）。Ubuntu 24.04.3 LTS、WSL2 カーネル 6.18.58.1。
- 共有 venv は `/home/smorce/agent-manager-projects/qwen-shinka-engine/task/qwen/.venv`。Python 3.12.3、PyTorch 2.7.1+cu118、CUDA 11.8、Transformers 5.9.0、Triton 3.3.1。
- モデルは `Qwen/Qwen3.5-0.8B`、リビジョン `2fc06364715b967f1860aea9cf38778875588b17`、BF16、TF32 無効。DeltaNet は Transformers の PyTorch フォールバックで実行した。

## 実行コマンド

ワークツリーのルートで指定の検証手順を実行した。シェル実行環境の制限に合わせ、一時ディレクトリの削除には Python の `shutil.rmtree` を使用した。

```bash
set -euo pipefail
git diff --quiet 714fb1e50cec -- task/qwen_backbone/evaluate.py task/qwen_backbone/prompts_evolve.json task/qwen_backbone/prompts_holdout.json task/qwen_backbone/SPIKE.json
cd task/qwen_backbone
test -s notes_phase2.md
phase2_venv=/home/smorce/agent-manager-projects/qwen-shinka-engine/task/qwen/.venv
phase2_tmp=$(mktemp -d "$PWD/.phase2-verify.XXXXXX")
trap 'python3 -c "import shutil, sys; shutil.rmtree(sys.argv[1])" "$phase2_tmp"' EXIT
ln -s "$phase2_venv/hf-home" "$phase2_tmp/hf-home"
"$phase2_venv/bin/python" -B -c 'import runpy, sys; sys.prefix = sys.argv.pop(1); runpy.run_path("evaluate.py", run_name="__main__")' "$phase2_tmp" --program_path "$PWD/initial.py" --results_dir "$phase2_tmp/results"
"$phase2_venv/bin/python" -B scripts/verify_phase2.py
"$phase2_venv/bin/python" -B - "$phase2_tmp/results" <<'PY'
import json
import math
from pathlib import Path
import sys

results = Path(sys.argv[1])
correct = json.loads((results / 'correct.json').read_text())
public = json.loads((results / 'metrics.json').read_text())['public']
if correct.get('correct') is not True:
    sys.exit(f'Evaluation failed: {correct!r}')
rate = public['decode_tok_s']
if not math.isfinite(rate) or rate < 145:
    sys.exit(f'Decode median is below 145 tok/s: {rate!r}')
PY
```

## 評価器

ホールドアウト4件（入力187、187、197、198トークン）を各64トークン生成した。評価器と検証スクリプト、JSON の合格判定はいずれも終了コード0。単位は tok/s。

| 実行 | 終了コード | `correct` | トークン一致率 | ppl 比 | 計測1 | 計測2 | 計測3 | 中央値 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 初回試作（静的 KV を BF16 で保持） | 0 | true | 100% | 1.0 | 97.314 | 143.882 | 146.286 | 143.882 |
| 上限超過分岐の最終確認前（指定の確認手順） | 0 | true | 100% | 1.0 | 145.078 | 146.635 | 144.414 | 145.078 |
| 同上（キャプチャ計数付き再評価） | 0 | true | 100% | 1.0 | 146.305 | 144.124 | 146.120 | 146.120 |
| 最終版（指定の確認手順） | 0 | true | 100% | 1.0 | 147.448 | 146.588 | 145.579 | **146.588** |
| 最終版（キャプチャ計数付き再評価） | 0 | true | 100% | 1.0 | 145.665 | 147.076 | 146.310 | **146.310** |

参照と候補の ppl は両方とも 1.406298113806552、最終版の評価器内のピーク確保量は 1962.44 MiB。最終版では MATH SDPA が内部で使う FP32 に KV の書き込み時点で変換し、固定長全体の再変換を省いた。DeltaNet の固定の減衰係数も静的状態の生成時に計算した。

キャプチャ計数付き再評価では、無改変の `evaluate.py` を `runpy.run_path` で読み込み、候補の `_StaticDecoder.ensure_capacity` の前後でグラフの同一性を比較した。正しさ確認の4呼び出しでキャプチャ1回、速度ウォームアップと計測3回は各4呼び出しでキャプチャ0回。速度中央値の計測区間にキャプチャは入っていない。

```bash
phase2_tmp=$(mktemp -d "$PWD/.phase2-trace.XXXXXX")
trap 'python3 -c "import shutil, sys; shutil.rmtree(sys.argv[1])" "$phase2_tmp"' EXIT
ln -s "$phase2_venv/hf-home" "$phase2_tmp/hf-home"
"$phase2_venv/bin/python" -Bu /tmp/qwen-phase2.sCfql9/trace_evaluation.py "$phase2_tmp" "$PWD/initial.py" "$phase2_tmp/results"
```

## EOS、再利用、メモリ

| ケース | EOS ID | EOS を含む生成数 | 再生回数 | 返却形状 | 全返却トークン |
| --- | ---: | ---: | ---: | --- | --- |
| 途中 EOS | 11 | 2 | 1 | `(1, 8)` | `[18632, 11, 11, 11, 11, 11, 11, 11]` |
| 即時 EOS | 18632 | 1 | 0 | `(1, 8)` | `[18632, 18632, 18632, 18632, 18632, 18632, 18632, 18632]` |

全語彙 eager と、パディング込みのトークン、形状、dtype、デバイスが完全一致した。EOS 停止は GPU の履歴カーソルと位置で確認した。プロンプト長24・97を交互に実行し、履歴容量8では同じグラフを再利用した。生成17で容量を32に拡張してグラフを置き換え、再び長さと生成数を変えて再利用した。先に返したテンソルは変化しなかった。総長8193の要求は静的状態と選別 head の確保前に全語彙 eager に分岐した。head の overflow を注入したケースは元の入力から全語彙 eager を呼び直し、参照出力と一致した。

ウォームアップの入力長24と97を各1回実行し、返却テンソルの参照を解放して CUDA を同期した。その時点と、その後に同じ2入力を交互に計8回実行した各時点で、`torch.cuda.memory_allocated` は全9点で **2,026,773,504 bytes**、`torch.cuda.memory_reserved` は全9点で **2,256,535,552 bytes** だった。

追試では、Phase 1 の `graph_spike.run` を直接呼び、`SPIKE.json` の書き込みを伴わずに文脈512・4096とも64トークン完全一致、再生中央値5.228 msを確認した。統合した Phase 2 のグラフも入力長1・512・4096、生成数1・64・64で全語彙 eager と完全一致した。同一モデルを別ストリームで呼ぶと状態とグラフが分離され、出力は参照と一致した。

## 145 tok/s 未満の試作の追加計測

試作を一時ファイルに退避し、評価器と同じホールドアウト4件、各64生成、EOS 未指定で、全件ウォームアップ後に3回測定した。各値は4件の合計時間を反復ごとに算出した中央値。

```bash
"$phase2_venv/bin/python" -Bu /tmp/qwen-phase2.sCfql9/measure_holdout.py /tmp/qwen-phase2.sCfql9/baseline.py
"$phase2_venv/bin/python" -Bu /tmp/qwen-phase2.sCfql9/measure_holdout.py "$PWD/initial.py"
```

| 区間 | 試作 (ms) | 最終版 (ms) |
| --- | ---: | ---: |
| 壁時計（各呼び出しの返却後に CUDA 同期） | 1743.444 | 1774.408 |
| eager prefill（CUDA Event 区間） | 423.760 | 446.423 |
| 静的状態の転送、初期化、初回選別（CUDA Event 区間） | 4.152 | 4.253 |
| グラフ再生252回（CUDA Event 区間） | 1313.716 | 1322.422 |
| overflow の `.item()`（ホスト壁時計） | 164.595 | 171.959 |
| 返却後の CUDA 同期（ホスト壁時計） | 0.302 | 0.191 |
| 壁時計から3つの Event 区間を引いた残差 | 1.997 | 1.820 |

同一ストリームで eager prefill と状態転送をそれぞれ Event で挟み、各プロンプトの最初と最後の再生の外側にも Event を置いた。eager prefill のホスト壁時計は試作 423.577 ms、最終版 446.246 ms、静的状態の転送から初回トークンまでのホスト壁時計はそれぞれ 2.717 ms、2.813 ms だった。Event 区間には GPU がホストの投入を待つ時間も含まれ得る。overflow 読み戻しの壁時計には再生の完了待ちが重なるため、Event 時間との加算は避けた。同期、読み戻し、Python の段取り、独立した返却テンソルへのコピーのうち Event の外に残る上乗せを、各反復で壁時計から重複しない3つの Event 区間を引いた残差で推定した。表の残差は反復ごとの残差の中央値。追加計測はプロンプトごとの同期と計測フックを含み、無改変評価器の測定値と直接比較できない。
