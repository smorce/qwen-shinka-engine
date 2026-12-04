# Qwen 進化タスクのセットアップ

WSL2 と NVIDIA GeForce RTX 4090（ドライバ 528.24、`nvidia-smi` の CUDA 表示は 12.0）で実行する。Python 3.12 の専用 venv に、CUDA 11.8 ビルドの PyTorch 2.7.1 と Transformers 5.9.0 を入れる。依存パッケージの版はすべて `requirements.txt` に固定している。

モデルは [Qwen/Qwen3.5-0.8B の固定リビジョン](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) を使う。[Transformers の `Qwen3_5ForCausalLM`](https://github.com/huggingface/transformers/blob/v5.9.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py) でテキスト部分をロードし、CUDA 上で BF16 推論する。ロード前に HF の認証環境変数を除き、`HF_HUB_DISABLE_IMPLICIT_TOKEN=1` と `token=False` を設定する。モデルとトークナイザのキャッシュは `task/qwen/.venv/hf-home` に置く。

## 実行

リポジトリルートから実行する。

```bash
bash task/qwen/setup_venv.sh
task/qwen/.venv/bin/python task/qwen/evaluate.py \
  --program_path task/qwen/initial.py --results_dir /tmp/f2_2_verify
```

結果は `/tmp/f2_2_verify/correct.json` と `/tmp/f2_2_verify/metrics.json` に出る。合格時は `correct: true` と正の `combined_score` が入る。精度や不変区間の検査で拒否した場合は、両ファイルに不合格を記録して終了する。

Shinka から実行する場合は、ジョブの `python_executable` に `task/qwen/.venv/bin/python` の絶対パスを指定する。評価スクリプトが結果ディレクトリへコピーされても、venv の親ディレクトリから初期ソースとホールドアウトを参照する。

GPU と無認証ロードは次のコマンドで確認できる。初回は Hub から重みを取得する。

```bash
/usr/lib/wsl/lib/nvidia-smi
task/qwen/.venv/bin/python -u - <<'PY'
import os
import sys

sys.path.insert(0, "task/qwen")
from initial import decode_greedy, load_model_and_tokenizer, torch
from huggingface_hub.utils import get_token

assert torch.cuda.is_available()
assert "RTX 4090" in torch.cuda.get_device_name()
assert torch.cuda.is_bf16_supported()
assert os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
assert get_token() is None
matrix = torch.full((128, 128), 0.5, dtype=torch.bfloat16, device="cuda")
product = matrix @ matrix
assert product.dtype == torch.bfloat16 and (product == 32).all().item()
model, tokenizer = load_model_and_tokenizer()
assert model.device.type == "cuda" and model.dtype == torch.bfloat16
input_ids = tokenizer("The capital city of France is", return_tensors="pt").input_ids.cuda()
ids = decode_greedy(model, input_ids, 16)
torch.cuda.synchronize()
assert ids.is_cuda and ids.shape == (1, 16)
print(tokenizer.decode(ids[0], skip_special_tokens=True))
PY
```

## 進化区間と採点

- `initial.py` の `EVOLVE-BLOCK` には greedy デコードを置く。初期実装は入力全体を prefill し、以降は `past_key_values` を渡して1トークンずつ生成する。`return_logits=True` では語彙全体のステップ logits も返す。EOS 指定時は終了済み系列に EOS を詰めて出力長を固定する。
- `prompts_evolve.json` は進化時の参照と手動確認用。`prompts_holdout.json` は評価専用で、要約、SQL、時刻の推論、翻訳の4本を使う。各入力は128〜512トークン、生成長は64トークン。評価時は EOS で打ち切らない。
- `evaluate.py` は候補のマーカーとブロック外のバイト一致を検査する。候補をロードする前に、全入力について Transformers の `generate` で参照トークンとステップ logits を取得し、参照 perplexity を確定する。
- 精度の門は全生成位置で参照とのトークン一致率 98% 以上、参照トークンに対して測った候補 perplexity が有限かつ参照の 1.01 倍以下、logits の返却有無で生成結果が完全一致すること。perplexity は FP32 の `log_softmax` から参照トークンの対数確率を取り、全位置で平均して算出する。
- 通過後、全件で1回ウォームアップし、CUDA 同期で挟んだ全件の実行を3回計測する。スコアは生成256トークンを各回の経過秒で割った値の中央値。各回に prefill が含まれる。VRAM はウォームアップ前にピーク統計をリセットして計測した PyTorch の最大割当量（MiB）。

## 実測ログ

初期プログラムは4件のホールドアウト（187、187、197、198入力トークン）で合格した。トークン一致率は100%、perplexity 比は1.0、スコアは41.010 tok/s、PyTorch のピーク割当量は1504.91 MiB、評価処理の経過時間は49.715秒だった。

- [venv_install.log](setup_logs/venv_install.log) と [requirements_resolve.log](setup_logs/requirements_resolve.log) に依存の解決・導入結果を保存した。
- [gpu_smoke.log](setup_logs/gpu_smoke.log) にドライバ、CUDA/BF16、無認証キャッシュ、テキスト生成の出力を保存した。
- [initial_eval.log](setup_logs/initial_eval.log) に初期評価の出力、採点、終了コードを保存した。
- [invariants.log](setup_logs/invariants.log) に、別ディレクトリにコピーした評価スクリプトでブロック外の変更とマーカーの重複を拒否した結果を保存した。
