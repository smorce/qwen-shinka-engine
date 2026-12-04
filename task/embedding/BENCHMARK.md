# ローカルコード埋め込みの固定ペア比較

2026-12-04 に WSL 上の Intel Core i7-14700KF で測定した。両モデルとも CPU、PyTorch 2.7.1+cpu、FP32、推論4スレッドで稼働した。公開モデルの取得後はローカル HTTP と CPU 推論を使用した。従量課金は発生せず、NVIDIA ドライバは 528.24 のまま。

[固定ペア](pairs/CODE_PAIRS.md) は Python のデコード処理と推論カーネルを題材に、5カテゴリ各4組、計20組。各モデルを1つずつポート 18080 で起動し、左右のコードを同じリクエストに入れて3周した。HTTP ラウンドトリップは2コード分の埋め込みとレスポンスの転送を含む。ウォームアップ2回と GPU 観測専用リクエスト1回は、レイテンシ集計から除外した。カテゴリ別の値は各ペア3回のコサイン類似度を平均し、カテゴリ内の4組で集計した。

## モデルとレイテンシ

| モデル | ベクトル次元 | pooling | 1リクエスト平均 | 中央値 | p95 | サーバの VRAM |
|---|---:|---|---:|---:|---:|---:|
| `nomic-ai/CodeRankEmbed` | 768 | CLS token | 108.26 ms | 84.75 ms | 176.38 ms | 0 MiB（GPU プロセスなし） |
| `jinaai/jina-code-embeddings-0.5b` | 896 | 最終非パディングトークン | 251.21 ms | 229.47 ms | 389.04 ms | 0 MiB（GPU プロセスなし） |

モデルのリビジョンは CodeRankEmbed が `3c4b60807d71f79b43f3c4363786d9493691f8b1`、Jina が `4db235132dafbe56a8b9c5f59b59795ecf58a4a7`。サーバはリポジトリの Sentence Transformers 設定で pooling を行い、出力を L2 正規化する。両モデルの入力上限は 8,192 トークンとした。

- CodeRankEmbed はリビジョンを固定して `trust_remote_code=True` でロードする。コード入力に接頭辞は付けず、`input_type: "query"` にはモデル指定の検索用接頭辞を付ける。 [モデルカード](https://huggingface.co/nomic-ai/CodeRankEmbed)
- Jina は標準の Transformers 実装と CPU の SDPA を使用する。対称なペア比較では左右とも `code2code_document`（`Candidate code snippet:\n`）で埋め込む。`input_type: "query"` は検索向けの `code2code_query` を使う。以下の類似度は document 同士のスコア。 [モデルカード](https://huggingface.co/jinaai/jina-code-embeddings-0.5b)

`GET /v1/models` の `created` は、モデル提供元が公開する Hub リポジトリの `createdAt` を Unix 秒に変換した値。CodeRankEmbed は 2024-11-03 19:47:00 UTC（`1730663220`）、Jina は 2025-08-19 14:30:17 UTC（`1755613817`）。起動時は同梱したファイルから読み、Hub のオフラインモードでも同じ値を返した。 [OpenAI API リファレンス](https://developers.openai.com/api/reference/resources/models/methods/list) [出典付きモデル情報](model_metadata.json) [取得時の生応答](../logs/embedding/model-creation-acquisition.log)

`/usr/lib/wsl/lib/nvidia-smi` は両モデルの起動後、GPU 観測専用の埋め込みリクエスト中、計測直後の計3回ずつ実行した。すべての `--query-compute-apps` が終了コード0で返り、サーバ PID の行は0件だった。各 PID の GPU デバイスハンドルは空で、稼働前後の `/health` でも CUDA は未初期化だった。6回とも GPU 全体の表示は 1,873 MiB で、表の 0 MiB は埋め込みサーバによる GPU 割り当て分を指す。

## カテゴリ別コサイン類似度

| カテゴリ | CodeRankEmbed 最小 / 平均 / 最大 | Jina 最小 / 平均 / 最大 |
|---|---:|---:|
| `rename_only` | 0.6684 / 0.7151 / 0.7751 | 0.7546 / 0.8043 / 0.8782 |
| `comment_only` | 0.8937 / 0.9061 / 0.9197 | 0.8872 / 0.9238 / 0.9450 |
| `same_algo_diff_impl` | 0.8217 / 0.9183 / 0.9850 | 0.8809 / 0.9413 / 0.9893 |
| `optimized_version` | 0.8024 / 0.8979 / 0.9759 | 0.8959 / 0.9497 / 0.9947 |
| `different_algo` | 0.8010 / 0.8548 / 0.9135 | 0.8502 / 0.8797 / 0.9318 |

## 採用モデルと閾値案

**CPU 上の埋め込みには CodeRankEmbed を採用候補とする。** 平均レイテンシは Jina の約43%で、下記の確認手順では8正例をすべて拾った。正例は名前変更・コメント変更の計8組、負例は実装変更・最適化・別アルゴリズムの計12組。同じ出力を返す実装も、性能やアルゴリズムを比較する対象として負例に含めた。

### コサイン類似度の上下両方向

20組のスコアが作る全分類境界を `cosine >= t` と `cosine < t` で調べた。最良境界は均衡精度（正例検出率と負例を保持した割合の平均）が最大で、同率なら誤検出が少ないものを選んだ。境界の正確な値と全候補は各 `summary.json` に保存した。

| モデル | 重複とする条件 | 閾値 | 検出 / 8 | 見逃し | 誤検出 / 12 | 均衡精度 |
|---|---|---|---:|---:|---:|---:|
| CodeRankEmbed | `cosine >= t` | 0.99 | 0 | 8 | 0 | 50.0% |
| CodeRankEmbed | `cosine < t` | 0.99 | 8 | 0 | 12 | 50.0% |
| CodeRankEmbed | `cosine >= t` | 最良（最大値 0.98505 の直上） | 0 | 8 | 0 | 50.0% |
| CodeRankEmbed | `cosine < t` | 最良（負例の最小値 約 0.80097） | 4 | 4 | 0 | 75.0% |
| Jina | `cosine >= t` | 0.99 | 0 | 8 | 1 | 45.8% |
| Jina | `cosine < t` | 0.99 | 8 | 0 | 11 | 54.2% |
| Jina | `cosine >= t` | 最良（最大値 0.99474 の直上） | 0 | 8 | 0 | 50.0% |
| Jina | `cosine < t` | 最良（負例の最小値 約 0.85023） | 3 | 5 | 0 | 68.8% |

上側の単一閾値で完全に分離するには、正例の最小値が負例の最大値を上回る必要がある。下側では、正例の最大値が負例の最小値を下回る必要がある。CodeRankEmbed の正例は 0.66839–0.91967、負例は 0.80097–0.98505。Jina の正例は 0.75461–0.94503、負例は 0.85023–0.99474。両モデルとも境界条件をどちらも満たさない。下側の最良境界でも両モデルでコメント変更4組をすべて見逃した。

### コメント変更を含む確認手順

**既定の 0.99 の流用は見送る。** 先に Python の構文木を比較し、一致した組をコメント・docstring のみの変更候補とする。通常のコメントは構文木に現れず、モジュール・クラス・関数の先頭にある docstring は比較前に取り除く。型コメント、識別子、演算子は比較に含める。構文木が異なる場合は、コサイン類似度がモデル別の暫定閾値を下回った組を名前変更の目視確認に回す。構文解析に失敗した組は保持する。名前変更候補として拾ったこと自体でコードを除外しない。

| モデル | 暫定閾値（下側） | 構文木一致で検出 | コサインで検出 | 検出 / 8 | 見逃し | 誤検出 / 12 |
|---|---:|---:|---:|---:|---:|---:|
| CodeRankEmbed | 0.7880 | 4 | 4 | 8 | 0 | 0 |
| Jina | 0.8362 | 4 | 3 | 7 | 1 | 0 |

暫定閾値は、負例の最小値と、それより低い名前変更スコアの最大値との中点を丸めた。CodeRankEmbed は 0.77509 と 0.80097、Jina は 0.82213 と 0.85023 の間。Jina が見逃した `eos-rename` のスコアは 0.87818 で、それより低い負例が3組あった。閾値の選定と評価には同じ固定20組を使用した。docstring を実行時に参照するコードや別の候補集合には、この評価結果をそのまま適用できない。

## 再現手順

リポジトリルートで実行する。モデルは `.venv/model-snapshots/<モデル名>/<リビジョン>` に置いた場合はそこから、なければ指定リビジョンを Hugging Face Hub から取得してロードする。別のローカルスナップショットのルートは `EMBEDDING_MODEL_DIR` で指定できる。Hub から取得する際は認証情報を送らない（`run_server.sh` と `server.py` が `HF_TOKEN`・`HUGGING_FACE_HUB_TOKEN` を外し、`HF_HUB_DISABLE_IMPLICIT_TOKEN=1` を設定し、保存済みトークンのない専用 `HF_HOME=task/embedding/.venv/hf-home`（`EMBEDDING_HF_HOME` で変更可）を使う）。

```bash
/home/smorce/.local/bin/uv venv --python 3.12 task/embedding/.venv
/home/smorce/.local/bin/uv pip install --python task/embedding/.venv/bin/python \
  --index pytorch-cpu=https://download.pytorch.org/whl/cpu -r task/embedding/requirements.txt

EMBEDDING_MODEL=nomic-ai/CodeRankEmbed task/embedding/run_server.sh start
# モデルの読み込み後、/health が HTTP 200 を返したら計測する。
curl -fsS http://127.0.0.1:18080/health
curl -fsS http://127.0.0.1:18080/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"model":"nomic-ai/CodeRankEmbed","input":"def decode(token): return token"}'
task/embedding/.venv/bin/python task/embedding/benchmark.py --model nomic-ai/CodeRankEmbed
task/embedding/run_server.sh stop

EMBEDDING_MODEL=jinaai/jina-code-embeddings-0.5b task/embedding/run_server.sh start
# このモデルでも /health が HTTP 200 を返してから計測する。
task/embedding/.venv/bin/python task/embedding/benchmark.py --model jinaai/jina-code-embeddings-0.5b
task/embedding/run_server.sh stop
```

起動・停止スクリプトでは `EMBEDDING_PORT` と `EMBEDDING_THREADS` でポートと推論スレッド数を指定できる。計測側でポートを変える場合は `benchmark.py --port` を使う。直接起動する場合は `CUDA_VISIBLE_DEVICES="" task/embedding/.venv/bin/python task/embedding/server.py` を実行する。

## 保存ログ

| モデル | ペア別スコア・集計・閾値探索 | リクエストごとのスコア・計時 | GPU 生ログ |
|---|---|---|---|
| CodeRankEmbed | [summary.json](../logs/embedding/benchmark-CodeRankEmbed-v7ydka38/summary.json) | [requests.jsonl](../logs/embedding/benchmark-CodeRankEmbed-v7ydka38/requests.jsonl) | [nvidia-smi.log](../logs/embedding/benchmark-CodeRankEmbed-v7ydka38/nvidia-smi.log) |
| Jina | [summary.json](../logs/embedding/benchmark-jina-code-embeddings-0.5b-oxza1v12/summary.json) | [requests.jsonl](../logs/embedding/benchmark-jina-code-embeddings-0.5b-oxza1v12/requests.jsonl) | [nvidia-smi.log](../logs/embedding/benchmark-jina-code-embeddings-0.5b-oxza1v12/nvidia-smi.log) |

各計測ディレクトリに `config.json`、入力ペアのコピー、計測前後の CPU 状態を含む `health.json` と `health-after.json`、ベクトルを含む圧縮済みの HTTP 生レスポンス `responses.jsonl.gz` を保存した。両モデルで入力ペアの SHA-256 は `74d4bc79c40a70414ea483a4d17ce98bd570eccf3ec427052194f037f91117aa` と一致した。

計測中に例外で中断すると、試行ディレクトリの `failure.log` に例外とトレースバックを保存する。サーバ未起動での試行では `GET http://localhost:18080/health` への接続拒否を保存し、終了コード1を確認した。 [失敗試行のトレースバック](../logs/embedding/benchmark-CodeRankEmbed-q6zi6elz/failure.log) [検証結果](../logs/embedding/review-verification.log)

セットアップ、以前の試行、モデル別の curl 応答も保存した。CodeRankEmbed の初回試行は KV 事前確保のコード片の修正前に走ったため、比較表には今回の再計測を使用した。 [ログディレクトリ](../logs/embedding/)
