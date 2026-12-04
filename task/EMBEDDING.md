# 埋め込み連携と閾値の確定（T5）

2026-12-04 に WSL 上の Intel Core i7-14700KF で、`task/embedding/` の CPU 埋め込みサーバを Shinka の `local/<model>@http://localhost:<port>/v1` 形式で接続して検証した。その結果と [`embedding/BENCHMARK.md`](embedding/BENCHMARK.md) の固定ペア比較をもとに、採用モデルと運用閾値を以下のとおり確定する。従量課金は発生していない（API キー類はすべて unset、埋め込み費用 $0.0000、Claude CLI は `authMethod=claude.ai`・`apiKeySource=none` のサブスクリプション認証で動作）。Hugging Face Hub からのモデル取得も認証情報なしで行った（保存済みトークンの暗黙送信も無効化）。GPU も使っていない（サーバ PID の VRAM は 0 MiB）。`shinka/` 配下は変更していない。

## 確定事項

| 項目 | 確定値 |
|---|---|
| 採用モデル | `nomic-ai/CodeRankEmbed`（revision `3c4b60807d71f79b43f3c4363786d9493691f8b1`、768 次元、CLS pooling、L2 正規化、FP32、CPU 4 スレッド） |
| Shinka 接続文字列 | `local/nomic-ai/CodeRankEmbed@http://localhost:18080/v1` |
| サーバ | `EMBEDDING_MODEL=nomic-ai/CodeRankEmbed task/embedding/run_server.sh start`（`CUDA_VISIBLE_DEVICES=""`、`127.0.0.1:18080` で待ち受け。Hub へは認証情報を送らない: `HF_TOKEN` 等を unset、`HF_HUB_DISABLE_IMPLICIT_TOKEN=1`、保存済みトークンのない専用 `HF_HOME=task/embedding/.venv/hf-home`） |
| 重複候補の判定 | **二段階判定**: (1) docstring を除いた Python 構文木の一致 → (2) 構文木が異なる組は、コサイン類似度が **`0.7880` 未満**なら名前変更候補。実装は [`embedding/dedup.py`](embedding/dedup.py) |
| Shinka 既定 `code_embed_sim_threshold=0.99` | **流用禁止**（理由は後述）。Shinka 組み込みの新規性棄却は使わない（`novelty_llm_models: null`、`code_embed_sim_threshold: 1.0`） |

## 採用モデル: CodeRankEmbed

[`embedding/BENCHMARK.md`](embedding/BENCHMARK.md) の固定 20 組（正例 = 名前変更 4 組＋コメント変更 4 組の計 8 組、負例 = 実装変更・最適化・別アルゴリズムの計 12 組）による比較:

| モデル | 1 リクエスト平均 | 中央値 | p95 | VRAM | 二段階判定での検出 / 8 | 見逃し | 誤検出 / 12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`nomic-ai/CodeRankEmbed`** | **108.26 ms** | 84.75 ms | 176.38 ms | 0 MiB | **8** | **0** | **0** |
| `jinaai/jina-code-embeddings-0.5b` | 251.21 ms | 229.47 ms | 389.04 ms | 0 MiB | 7 | 1（`eos-rename`） | 0 |

CodeRankEmbed は Jina の約 43% のレイテンシで、二段階判定では見逃しも誤検出もなかった。Jina は `eos-rename`（0.87818）を見逃した。Jina では、これより低いスコアの負例が 3 組あるため、下側閾値をどう動かしても誤検出を増やさずにこの組を拾えない。以上から CodeRankEmbed を採用する。

今回の Shinka 接続でも同じ値を再現した（[`logs/embedding_shinka/03_shinka_embedding_similarity.log`](logs/embedding_shinka/03_shinka_embedding_similarity.log)）。

- Shinka の `EmbeddingClient` で 20 組を埋め込み、Shinka と同じ式（`np.dot(a,b)/(‖a‖‖b‖)`）でコサイン類似度を計算した。BENCHMARK の値との最大差は **0.0**（20 組すべてで完全一致）だった。
- 単発リクエスト（1 入力）の往復時間は 27.6 ms（ウォームアップ後、ログの `[4]` 行）。

## `0.99` を流用しない理由

Shinka の組み込み新規性判定（`shinka/shinka/core/novelty_judge.py`）は、DB 内の最大コサイン類似度が `code_embed_sim_threshold` を**上回る**と「似すぎ」と見なす（`max_similarity <= threshold` なら受理）。上側の単一閾値で判定する方式である。CodeRankEmbed の実測では、この方式は重複の検出に使えない。

1. **`0.99` では 0/8 検出。** 最大スコアは負例の `decoder-lengths-impl` 0.98505 で、20 組のどれも 0.99 を超えない。Shinka 接続での再計算でも `shinka_default_0_99 = {tp: 0, fn: 8, fp: 0, tn: 12}` だった（[`shinka_check.json`](logs/embedding_shinka/shinka_check.json)）。
2. **閾値を調整しても上側の単一閾値では分離できない。** 正例（重複とすべき組）は 0.66839–0.91967、負例（残すべき組）は 0.80097–0.98505 で、範囲が重なる。上側で完全に分離するには正例の最小値が負例の最大値を上回る必要があるが、実際は逆になっている。上側の最良境界も 0/8 検出（均衡精度 50.0%）。
3. **名前変更はむしろ類似度が低い。** CodeRankEmbed は識別子に敏感で、名前変更 4 組（0.66839–0.77509）は全負例より低い。「重複ほど cos が高い」という 0.99 の前提が、このモデルでは成り立たない。
4. 下側の単一閾値（`cosine < t`）でも最良は 4/8 検出（約 0.80097、均衡精度 75.0%）で、コメント変更 4 組（0.89366–0.91967）をすべて見逃す。

したがって、類似度の単一閾値（上側・下側とも）は使わず、次の二段階判定に置き換える。

## 確定仕様: 二段階判定（構文木比較＋コサイン下側閾値 `0.7880`）

実装: [`embedding/dedup.py`](embedding/dedup.py)（標準ライブラリのみ。`judge(left, right, cosine)` が理由コードを返す）。

1. **構文木比較**: `ast.parse(..., type_comments=True)` で解析し、モジュール・クラス・関数の先頭にある docstring を取り除いてから `ast.dump(..., include_attributes=False)` を比較する。一致すれば `matching_structure`（コメント・docstring のみの変更候補）。通常のコメントは構文木に現れない。型コメント、識別子、演算子は比較に含める。
2. **コサイン下側閾値**: 構文木が異なり、CodeRankEmbed のコサイン類似度が **`0.7880` 未満**なら `below_threshold`（名前変更の目視確認候補）。
3. それ以外は `keep`。構文解析に失敗した組は `parse_failed` として**保持**する。
4. 候補（`matching_structure` / `below_threshold`）に挙がったこと自体ではコードを除外しない。目視確認に回すだけとする。

`0.7880` は、負例の最小値 0.80097 と、それより低い名前変更スコアの最大値 0.77509 との中点（0.78803）を丸めた値。固定 20 組での結果は次のとおり（BENCHMARK と今回の Shinka 接続の再計算で一致）。

| 段階 | 検出 | 内訳 |
|---|---:|---|
| 構文木一致 | 4 | `softmax-comment` 0.91570、`causal-mask-comment` 0.89366、`rmsnorm-comment` 0.91967、`repeat-penalty-comment` 0.89519 |
| cos < 0.7880 | 4 | `kv-window-rename` 0.71372、`temperature-rename` 0.66839、`eos-rename` 0.77509、`gqa-rename` 0.70316 |
| 合計 | **8 / 8** | 見逃し 0、誤検出 0 / 12（tp 8, fn 0, fp 0, tn 12） |

**適用範囲の制約**: 閾値の選定と評価に同じ固定 20 組（Python のみ）を使っているため、汎化性能は未検証である。docstring を実行時に参照するコード、Python 以外の言語、別の候補集合にはこの結果をそのまま当てはめない。候補集合を変えた場合や、モデル・リビジョン・入力接頭辞（現在は document 入力で接頭辞なし）を変えた場合は、`benchmark.py` で再評価してから閾値を見直す。

## Shinka 側の設定方針

| 設定 | 値 | 理由 |
|---|---|---|
| `evo.embedding_model` | `local/nomic-ai/CodeRankEmbed@http://localhost:18080/v1` | 各プログラムの埋め込みを DB（`programs.embedding`）に保存し、PCA・クラスタ表示や事後の重複分析に使う |
| `evo.novelty_llm_models` | `null` | 組み込みの新規性判定（上側閾値＋LLM 判定）を無効にする。上記のとおり上側閾値では重複を検出できず、LLM 判定の呼び出し回数だけが増える |
| `evo.code_embed_sim_threshold` | `1.0` | 0.99 を残さないための明示値。将来 `novelty_llm_models` を有効にしても、コサインが 1.0 を超える組（実質的に完全一致のコード）以外では棄却が起きない |
| 重複候補の抽出 | `task/embedding/dedup.py` の二段階判定を親子ペア（または島内の組）に事後適用 | Shinka のコアを変更せずに確定仕様を適用できる。結果 DB への適用例は [`shinka_db_similarity.py`](embedding/shinka_db_similarity.py) |
| API キー | `LOCAL_OPENAI_API_KEY` を含め全 unset | Shinka は未設定時に `Bearer local` のダミー値を送る。サーバは認証を検査せず、`127.0.0.1` だけで待ち受ける |

設定例は [`logs/embedding_shinka/sine/config.yaml`](logs/embedding_shinka/sine/config.yaml)。

## Shinka 接続の検証結果

### 送信される `model` 値とサーバ判定の一致

- `shinka/shinka/local_openai_config.py` の `^local/(?P<model>[^@]+)@(?P<url>https?://.+)$` で、`local/nomic-ai/CodeRankEmbed@http://localhost:18080/v1` は `api_model_name = "nomic-ai/CodeRankEmbed"`、`base_url = "http://localhost:18080/v1"`、`provider = local_openai` に解決される。
- `shinka/shinka/embed/embedding.py` は `client.embeddings.create(model=self.model, input=code, encoding_format="float")` を呼ぶ。openai SDK の HTTP クライアント（`SyncHttpxClientWrapper` / `AsyncHttpxClientWrapper`）の `send` を検証スクリプト内でだけラップし、実際の送信 JSON を記録した。22 件すべてで `model = "nomic-ai/CodeRankEmbed"` だった。
- サーバの `GET /v1/models` の id（= `server.py` の `model_id`）も `nomic-ai/CodeRankEmbed` で、`payload.model != model_id` 判定を通る（`match=True`）。比較のため別名 `CodeRankEmbed` を送ると、`HTTP 404 {"detail":"Model is not loaded: CodeRankEmbed"}` が返る。

### 埋め込み・類似度・最小 `sine` 連携

| 確認 | 結果 | ログ |
|---|---|---|
| サーバ起動と `/health` | HTTP 200（起動 5 秒後）、`device: cpu`、`cuda_visible_devices: ""`、`torch_cuda_initialized: false`、`dimensions: 768` | [02](logs/embedding_shinka/02_server_health_gpu.log) |
| nvidia-smi（起動直後・テスト後・停止後） | `--query-compute-apps` はすべてヘッダのみで、サーバ PID の行なし → **VRAM 0 MiB**。サーバ PID の fd に `nvidia` / `/dev/dxg` なし | [02](logs/embedding_shinka/02_server_health_gpu.log), [05](logs/embedding_shinka/05_gpu_stop.log) |
| (a) 768 次元の取得 | `EmbeddingClient.get_embedding` で dim 768、L2 ノルム 1.000000。`AsyncEmbeddingClient`＋`get_code_embedding_async`（ShinkaEvolveRunner と同じ経路）でも dim 768 | [03](logs/embedding_shinka/03_shinka_embedding_similarity.log), [JSON](logs/embedding_shinka/shinka_check.json) |
| (b) 代表ペアの類似度 | `task/embedding/pairs/code_pairs.json` の 20 組で BENCHMARK と完全一致。`0.99` では 0/8、二段階判定では 8/8・誤検出 0 | 同上 |
| (c) 最小 `sine_approx_headless` 連携（初回） | `headless/claude`、`--num_generations 2`（gen_0＋変異 1 件）、並列数はすべて 1、標準入力は `/dev/null`。`shinka_run` は **EXIT=0**。gen_1 は `correct=true`、score 0.9999999999999303。両世代とも埋め込み取得は HTTP 200、`Total Embedding Cost $0.0000` | [sine/run_stdout_stderr.log](logs/embedding_shinka/sine/run_stdout_stderr.log) |
| 認証情報なしでの再実行（差し戻し対応） | 初回起動の 401 は、既定 `HF_HOME` の**保存済み OAuth トークン（期限切れ）が暗黙送信**されたため（対照確認で `authorization header sent: True`）。`run_server.sh`／`server.py` でトークン変数の unset・`HF_HUB_DISABLE_IMPLICIT_TOKEN=1`・トークンなしの専用 `HF_HOME` を設定し、curl 取得済みスナップショットを退避した上で、空の `HF_HOME` から固定リビジョンを Hub 経由で取得して起動した。`/health` は HTTP 200（`source: nomic-ai/CodeRankEmbed`＝Hub 取得、`hf_auth_header_sent: false`）、サーバログに 401・expired・Traceback なし、取得 12 ファイルは curl 版とバイト一致。サーバ PID の環境に HF トークン変数 0 件、GPU デバイス fd 0 件、nvidia-smi はヘッダのみ。停止後 `/health` は接続拒否 | [07](logs/embedding_shinka/07_hf_noauth_fetch_start_stop.log), [server-kkKeuGpt](logs/embedding_shinka/server-18080-CodeRankEmbed-kkKeuGpt.log) |
| (c) 最小 `sine` 連携（再実行・本番） | 上記サーバに対し `run.sh` を実行。`/health` を `curl -sS -o … -w '%{http_code}'` で確認（curl EXIT=0、HTTP 200）してから `shinka_run`（**EXIT=0**）。gen_1 は `correct=1`、score 0.9999999999827849。DB の 2 個体とも 768 次元、gen_1 と親のコサイン 0.88468（`compute_similarity`・`get_closest_k_neighbors` と一致）、二段階判定 `keep`。スクリプト全体 EXIT=0 | [runs/20261204T025852Z/run_stdout_stderr.log](logs/embedding_shinka/sine/runs/20261204T025852Z/run_stdout_stderr.log) |
| (c) 連携結果 DB の類似度 | `programs.sqlite` の 2 個体はどちらも 768 次元。gen_1 と親 gen_0 のコサインは 0.87189（Shinka の `ProgramDatabase.compute_similarity` と `get_closest_k_neighbors` で一致）。保存済みの埋め込みと再取得した埋め込みのコサインは 1.000000。二段階判定は `keep`（構文木が異なり、0.87189 ≥ 0.7880 なので重複候補ではない） | [04](logs/embedding_shinka/04_sine_db_similarity.log), [JSON](logs/embedding_shinka/sine_db_similarity.json) |
| 停止 | `run_server.sh stop` → `Server stopped on port 18080.`。その後の `/health` は接続拒否 | [05](logs/embedding_shinka/05_gpu_stop.log) |
| 担当範囲 | `git diff --name-only` は空で、`shinka/` 配下の変更・未追跡ファイルなし | [06](logs/embedding_shinka/06_scope_check.log) |

### Claude CLI がサブスクリプションで動作し、従量課金が発生していないことの確認

`run.sh` は API 認証情報（`ANTHROPIC_API_KEY`・`ANTHROPIC_AUTH_TOKEN`・`CLAUDE_CODE_OAUTH_TOKEN` など）と API 課金への切替変数（`CLAUDE_CODE_USE_BEDROCK`・`CLAUDE_CODE_USE_VERTEX`・`ANTHROPIC_BASE_URL`・`HEADLESS_CLAUDE_AUTH`）を unset した**同じ環境**で、次の 2 点を確認する（値はキー名と種別のみ記録し、メール・組織 ID などは出さない）。

1. **実行前のログイン状態**: `claude auth status --json` → `loggedIn: true`、`authMethod: "claude.ai"`、`apiProvider: "firstParty"`、`subscriptionType: "pro"`（[`claude_auth_status.json`](logs/embedding_shinka/sine/runs/20261204T025852Z/claude_auth_status.json)）。claude.ai アカウントのサブスクリプションでのログインで、Console の API キーや Bedrock／Vertex ではない。条件を満たさなければ sine を実行せずに中止する。
2. **sine 実行中の実際の呼び出し**: headless が `CLAUDE_BIN` を優先して呼ぶことを利用し、[`claude_tee.sh`](logs/embedding_shinka/sine/claude_tee.sh) 経由で Claude CLI の stream-json 生出力を [`claude_stream.jsonl`](logs/embedding_shinka/sine/runs/20261204T025852Z/claude_stream.jsonl) に記録した。変異生成の呼び出し（`claude -p … --output-format stream-json`）の init イベントは **`apiKeySource: "none"`**（API キーを使わず OAuth ログインで認証）で、result は `is_error: false`。[`check_claude_stream.py`](logs/embedding_shinka/sine/check_claude_stream.py) の全検査が合格（[`claude_billing_check.json`](logs/embedding_shinka/sine/runs/20261204T025852Z/claude_billing_check.json)、EXIT=0）。

ログに出る `Total API cost: $0.1641`（初回は `$0.1442`）と result の `total_cost_usd` は、Claude CLI が出す API 換算の推定値である（`shinka/SMOKE.md` と同じ）。上記のとおり実際の認証はサブスクリプションなので、従量課金は発生していない。埋め込みはローカルサーバで、Shinka 側の費用は `$0.0000`。

## 再現手順

リポジトリルートで実行する。両 `.venv/` はコミットしない。

```bash
# 1. venv（shinka/SETUP.md, task/embedding/BENCHMARK.md）
/home/smorce/.local/bin/uv venv --python 3.12 shinka/.venv
/home/smorce/.local/bin/uv pip install --python shinka/.venv/bin/python -C editable_mode=compat -e shinka
/home/smorce/.local/bin/uv venv --python 3.12 task/embedding/.venv
/home/smorce/.local/bin/uv pip install --python task/embedding/.venv/bin/python \
  --index pytorch-cpu=https://download.pytorch.org/whl/cpu -r task/embedding/requirements.txt

# 2. モデルは run_server.sh start 時に固定リビジョンを Hugging Face Hub から認証情報なしで取得する
#    （専用 HF_HOME=task/embedding/.venv/hf-home、HF_HUB_DISABLE_IMPLICIT_TOKEN=1、HF_TOKEN 等は unset）。
#    初回（02 ログ・IZ6MuzTO）は既定 HF_HOME の期限切れトークンが暗黙送信されて 401 になり、curl 取得で回避していた。
#    再実行（07 ログ）では curl 版を退避し、Hub からの無認証取得で起動できること・取得物が curl 版とバイト一致することを確認した。

# 3. 起動・確認
EMBEDDING_LOG_DIR=task/logs/embedding_shinka EMBEDDING_MODEL=nomic-ai/CodeRankEmbed task/embedding/run_server.sh start
curl -fsS http://localhost:18080/health        # HTTP 200 になるまで待つ
/usr/lib/wsl/lib/nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv
# 提出済みの shinka_check.json を上書きしないよう、再実行の出力は新しいディレクトリに書く
out=task/logs/embedding_shinka/reruns/$(date -u +%Y%m%dT%H%M%SZ); mkdir -p "$out"
shinka/.venv/bin/python task/embedding/shinka_check.py --out "$out/shinka_check.json" > "$out/shinka_check.log" 2>&1; echo "EXIT=$?" >> "$out/shinka_check.log"
# 4. 最小 sine 連携。出力は毎回新しい sine/runs/<UTC 時刻>/ に書く（既存なら中止）。提出済みの sine/results/ や
#    sine/run_stdout_stderr.log は上書き・削除しない。生ログ（run_stdout_stderr.log）、/health 応答、Claude 認証確認、
#    stream-json、結果 DB、検証 JSON（claude_billing_check.json, sine_db_similarity.json）、EXIT をすべてその中に残す。
bash task/logs/embedding_shinka/sine/run.sh < /dev/null          # 出力先を明示する場合: run.sh <新しいディレクトリ>
task/embedding/run_server.sh stop
```

## ログ一覧（`task/logs/embedding_shinka/`）

各 `NN_*.log` は `logrun.sh` で記録した。実行したコマンド、生の標準出力・標準エラー、`EXIT=<終了コード>` をそのまま残している。

| ファイル | 内容 |
|---|---|
| `01_setup.log` | 両 venv の構築、shinka の import／CLI 確認、torch 2.7.1+cpu（`cuda.is_available() False`） |
| `02_server_health_gpu.log` | 起動前の nvidia-smi、初回起動の失敗（Hub 401）、スナップショット取得（sha256 付き）、再起動、`/health`・`/v1/models` HTTP 200、サーバ PID の環境変数、nvidia-smi |
| `server-18080-CodeRankEmbed-*.log` | サーバ本体のログ（`IZ6MuzTO` = 失敗した初回（期限切れトークンの暗黙送信で 401。保持）、`etbSbe5n` = curl スナップショットでの初回本番、`kkKeuGpt` = 認証情報なしの再実行。リクエストごとのアクセスログを含む） |
| `03_shinka_embedding_similarity.log` / `shinka_check.json` | Shinka クライアントでの接続・送信 `model` 値・404 プローブ・768 次元・20 組の類似度・判定比較（1 回目は記録フックの掛け先誤りで EXIT=1、修正後の再実行で EXIT=0） |
| `sine/config.yaml`, `sine/run.sh`, `sine/claude_tee.sh`, `sine/check_claude_stream.py` | 最小 sine 連携の設定一式（run.sh は差し戻し後の版。`/health` を `-w` 引数・curl 終了コードつきで記録し HTTP 200 を確認してから実行、出力は `sine/runs/<時刻>/`） |
| `07_hf_noauth_fetch_start_stop.log` | 差し戻し対応: 401 の原因確認（保存済みトークンの暗黙送信）、認証情報なしでの固定リビジョン取得・起動・`/health`・nvidia-smi・sine 実行・停止 |
| `server-18080-CodeRankEmbed-kkKeuGpt.log` | 認証情報なしで再起動したサーバ本体のログ（HF 設定の記録、401 なし） |
| `sine/runs/20261204T025852Z/` | 再実行の本番（EXIT=0）: `run_stdout_stderr.log`、`health.json`、`claude_auth_status.json`、`claude_stream.jsonl`、`claude_billing_check.json`、`results/`、`sine_db_similarity.json`、`EXIT` |
| `sine/runs/20261204T025806Z_checker_bug_exit92/` | 再実行 1 回目（`shinka_run` は EXIT=0 だが、検証スクリプトが headless の `claude --version` 確認呼び出しも推論呼び出しとして数えたため EXIT=92。数え方を修正して上の本番を実行） |
| `sine/run_stdout_stderr.log`, `sine/results/` | 初回（差し戻し前の旧 run.sh）の連携本体の生ログ（EXIT=0）と結果ディレクトリ（`programs.sqlite`、gen_0/gen_1、headless プロンプト） |
| `sine/attempt1_wrong_cwd_exit127.log` | run.sh の `cd` 段数の誤りで `shinka_run` が見つからず EXIT=127 になった 1 回目（修正前の記録） |
| `04_sine_db_similarity.log` / `sine_db_similarity.json` | 連携結果 DB の埋め込み次元と、Shinka 側の類似度計算・二段階判定 |
| `05_gpu_stop.log` | テスト後の `/health`・nvidia-smi（サーバ PID の VRAM 0 MiB）、サーバ停止、停止後の確認 |
| `06_scope_check.log` | `git diff --name-only` が空で、`shinka/` 配下に変更がないことの確認 |
| `08_rerun_guard_scope_check.log` | 差し戻し対応後: 既存の出力先を渡すと run.sh が書き込まずに EXIT=98 で中止すること（提出済みログが残ること）、`git diff --name-only` と `main` との差分に `shinka/` 配下が 0 件であることの確認 |
