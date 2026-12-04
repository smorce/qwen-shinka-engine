# ローカルコード埋め込みの固定ペア比較

2026-12-04 に WSL 上の Intel Core i7-14700KF で測定した。両モデルとも CPU、PyTorch 2.7.1+cpu、FP32、推論4スレッドで稼働した。公開モデルの取得後はローカル HTTP と CPU 推論を使用した。従量課金は発生せず、NVIDIA ドライバは 528.24 のまま。

[固定ペア](pairs/CODE_PAIRS.md) は Python のデコード処理と推論カーネルを題材に、5カテゴリ各4組、計20組。各モデルを1つずつポート 18080 で起動し、左右のコードを同じリクエストに入れて3周した。HTTP ラウンドトリップは2コード分の埋め込みとレスポンスの転送を含む。ウォームアップ2回と GPU 観測専用リクエスト1回は、レイテンシ集計から除外した。カテゴリ別の値は各ペア3回のコサイン類似度を平均し、カテゴリ内の4組で集計した。

## モデルとレイテンシ

| モデル | ベクトル次元 | pooling | 1リクエスト平均 | 中央値 | p95 | サーバの VRAM |
|---|---:|---|---:|---:|---:|---:|
| `nomic-ai/CodeRankEmbed` | 768 | CLS token | 94.60 ms | 89.15 ms | 158.81 ms | 0 MiB（GPU プロセスなし） |
| `jinaai/jina-code-embeddings-0.5b` | 896 | 最終非パディングトークン | 247.38 ms | 224.87 ms | 385.50 ms | 0 MiB（GPU プロセスなし） |

モデルのリビジョンは CodeRankEmbed が `3c4b60807d71f79b43f3c4363786d9493691f8b1`、Jina が `4db235132dafbe56a8b9c5f59b59795ecf58a4a7`。サーバはリポジトリの Sentence Transformers 設定で pooling を行い、出力を L2 正規化する。両モデルの入力上限は 8,192 トークンとした。

- CodeRankEmbed はリビジョンを固定して `trust_remote_code=True` でロードする。コード入力に接頭辞は付けず、`input_type: "query"` にはモデル指定の検索用接頭辞を付ける。 [モデルカード](https://huggingface.co/nomic-ai/CodeRankEmbed)
- Jina は標準の Transformers 実装と CPU の SDPA を使用する。対称なペア比較では左右とも `code2code_document`（`Candidate code snippet:\n`）で埋め込む。`input_type: "query"` は検索向けの `code2code_query` を使う。以下の類似度は document 同士のスコア。 [モデルカード](https://huggingface.co/jinaai/jina-code-embeddings-0.5b)

`/usr/lib/wsl/lib/nvidia-smi` は両モデルの起動後、GPU 観測専用の埋め込みリクエスト中、計測直後の計3回ずつ実行した。すべての `--query-compute-apps` が終了コード0で返り、どの時点にもサーバ PID の行がなかった。各 PID の GPU デバイスハンドルは空で、稼働前後の `/health` でも CUDA は未初期化だった。WSL の GPU 全体の表示は起動前が 1,881 MiB、測定中が 1,881 MiB、終了後が 1,880 MiB だった。0 MiB は埋め込みサーバによる GPU 割り当て分を指す。

## カテゴリ別コサイン類似度

| カテゴリ | CodeRankEmbed 最小 / 平均 / 最大 | Jina 最小 / 平均 / 最大 |
|---|---:|---:|
| `rename_only` | 0.6684 / 0.7151 / 0.7751 | 0.7546 / 0.8043 / 0.8782 |
| `comment_only` | 0.8937 / 0.9061 / 0.9197 | 0.8872 / 0.9238 / 0.9450 |
| `same_algo_diff_impl` | 0.8217 / 0.9183 / 0.9850 | 0.8809 / 0.9413 / 0.9893 |
| `optimized_version` | 0.8024 / 0.8979 / 0.9759 | 0.8959 / 0.9497 / 0.9947 |
| `different_algo` | 0.8010 / 0.8548 / 0.9135 | 0.8502 / 0.8797 / 0.9318 |

## 採用モデルと閾値案

**CPU 上の埋め込みには CodeRankEmbed を採用候補とする。** Jina に対して平均レイテンシが約38%で、類似度の上側の閾値が両群を分ける性能は同等だった。重複判定の正例は名前とコメントだけの変更8組、負例は実装変更・最適化・別アルゴリズムの12組とした。同じ出力を返す実装でも、性能やアルゴリズムを比較するために残す対象は負例に含めた。

| `cosine >= threshold` で重複と判定 | 正例の検出 | 負例の誤検出 | 均衡精度 |
|---|---:|---:|---:|
| CodeRankEmbed / 0.99 | 0 / 8 | 0 / 12 | 50.0% |
| Jina / 0.99 | 0 / 8 | 1 / 12 | 45.8% |
| CodeRankEmbed / 全境界を探索した最良値 | 0 / 8 | 0 / 12 | 50.0% |
| Jina / 全境界を探索した最良値 | 0 / 8 | 0 / 12 | 50.0% |

最良値は観測されたスコアの全境界で均衡精度を最大化し、同率時は負例の誤検出が少ない境界を選んだ。CodeRankEmbed では名前変更の最大値 0.77509 が意味のある変更の最小値 0.80097 を下回る。コメント変更は 0.89366–0.91967 にあり、実装変更と重なる。Jina は `temperature-inplace-opt` に 0.99474 を付け、0.99 でこの最適化を重複と誤判定した。

**既定の 0.99 は流用せず、コサイン類似度だけによる自動除外は無効にする。** CodeRankEmbed では、優先確認用の暫定閾値として **`cosine < 0.7880`** を提案する。名前変更の最大値と意味のある変更の最小値の中点（約 0.78803）を採り、この固定セットでは名前変更4組を拾い、意味のある変更12組はすべて残した。コメント変更4組は範囲外なので、自動除外が必要なら、コメント・docstring を除いた構文木の比較や、ローカル変数・引数の名前変更を正規化した比較を別途使う。同じ20組で選んで評価した閾値のため、導入時は実際の候補コードで確認する。

## 再現手順

リポジトリルートで実行する。モデルは `.venv/model-snapshots/<モデル名>/<リビジョン>` に置いた場合はそこから、なければ指定リビジョンを Hugging Face Hub から取得してロードする。別のローカルスナップショットのルートは `EMBEDDING_MODEL_DIR` で指定できる。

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
| CodeRankEmbed | [summary.json](../logs/embedding/benchmark-CodeRankEmbed-si6_b5re/summary.json) | [requests.jsonl](../logs/embedding/benchmark-CodeRankEmbed-si6_b5re/requests.jsonl) | [nvidia-smi.log](../logs/embedding/benchmark-CodeRankEmbed-si6_b5re/nvidia-smi.log) |
| Jina | [summary.json](../logs/embedding/benchmark-jina-code-embeddings-0.5b-6uzcpeqj/summary.json) | [requests.jsonl](../logs/embedding/benchmark-jina-code-embeddings-0.5b-6uzcpeqj/requests.jsonl) | [nvidia-smi.log](../logs/embedding/benchmark-jina-code-embeddings-0.5b-6uzcpeqj/nvidia-smi.log) |

各計測ディレクトリに `config.json`、入力ペアのコピー、計測前後の CPU 状態を含む `health.json` と `health-after.json`、ベクトルを含む圧縮済みの HTTP 生レスポンス `responses.jsonl.gz` を保存した。両モデルで入力ペアの SHA-256 は `74d4bc79c40a70414ea483a4d17ce98bd570eccf3ec427052194f037f91117aa` と一致した。

[ログディレクトリ](../logs/embedding/) にはセットアップ、起動待ち中の接続失敗、モデル別の curl 応答、[検証結果](../logs/embedding/verification.log) も保存した。CodeRankEmbed の [初回試行](../logs/embedding/benchmark-CodeRankEmbed-7hhy5qn1/) は KV 事前確保のコード片の修正前に走ったため、比較表には修正後の再計測を使用した。
