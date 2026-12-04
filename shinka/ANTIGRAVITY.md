# Shinka で Antigravity を使う

LLM モデルに `headless/antigravity` を指定する。既定バイナリは `/home/smorce/.local/bin/agy`。別の場所にインストールした場合は `SHINKA_ANTIGRAVITY_BINARY` に絶対パスを指定する。検証ではローカルに保存済みの Google ログインを使用した。`@<model>` と `?effort=<level>` を指定すると、ACP セッションが提示する `model` と `thought_level` の設定を適用する。時間制限は既存の `SHINKA_HEADLESS_TIMEOUT`（秒）で設定できる。

## 疎通と残量を確認する

リポジトリルートで [SETUP.md](SETUP.md) の手順に沿って `shinka/.venv` を作成し、以下を実行する。

```bash
env -i HOME="$HOME" PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHON_DOTENV_DISABLED=1 \
  shinka/.venv/bin/shinka_models --check headless/antigravity
```

`shinka_models --check` は `/home/smorce/.local/bin/agy usage --json` のコマンド、標準出力、標準エラー、終了コードを表示する。Shinka は進化実行の起動時にも同じコマンドで疎通を確認する。`env -i` で API キーを含む継承環境を消し、`PYTHON_DOTENV_DISABLED=1` で dotenv からの読み込みを無効にする。

## sine の変異を1件評価する

`sine_approx_headless` の初期プログラムと評価器を [検証設定のディレクトリ](logs/antigravity/) に収録した。[sine.yaml](logs/antigravity/sine.yaml) は埋め込みを無効にして、各ワーカー数を1に設定する。第0世代で初期プログラムを評価し、第1世代で full パッチを生成して評価する。

```bash
run_dir=$(mktemp -d -t shinka-antigravity-sine.XXXXXXXX)
env -i HOME="$HOME" PATH="$PWD/shinka/.venv/bin:/usr/bin:/bin" LANG=C.UTF-8 \
  PYTHON_DOTENV_DISABLED=1 SHINKA_HEADLESS_TIMEOUT=90 \
  shinka/.venv/bin/shinka_run --task-dir shinka/logs/antigravity \
  --config-fname sine.yaml --results_dir "$run_dir" --num_generations 2
```

## 実装と切替条件

- 既存の [headless.py](shinka/llm/providers/headless.py) が `headless/` のモデル指定を解釈し、同期・非同期クエリを [antigravity.py](shinka/llm/providers/antigravity.py) に渡す。プロンプトファイル、クエリ結果、CLI の同時実行制御は既存の headless 基盤を使用する。混在モデルの起動時には [model_availability.py](shinka/model_availability.py) が Antigravity と既存 headless CLI の確認をそれぞれ実行する。
- ACP 経路では `agy acp --stdio` を起動し、改行区切り JSON-RPC で `initialize` → `session/new` → `session/prompt` を実行する。`session/update` のテキスト断片を連結し、`end_turn` で結果を返す。権限要求には取消を返す。RPC の待機中は stdout の EOF と独立して ACP 本体の終了コードを監視する。本体の終了後も子プロセスがパイプを保持している場合は、同じプロセスグループの子を終了して到着済みの JSON-RPC メッセージを処理する。その後、本体の終了コード、stderr、応答開始の有無を使って切替を判定する。終了処理では stdin を閉じ、stdout と stderr を回収する。[ACP v1 トランスポート仕様](https://agentclientprotocol.com/protocol/v1/transports) · [ACP v1 プロンプト仕様](https://agentclientprotocol.com/protocol/v1/prompt-turn)
- 起動・初期化・セッション作成の失敗、またはプロンプト応答が始まる前の異常終了に限り、CLI の print モードに切り替える。`agy --input-format stream-json --output-format stream-json` の stdin にプロンプト全体を1件の `user` イベントとして渡し、stdin を閉じて `result` イベントから応答を取得する。この方式で長いプロンプトも OS の引数長制限を超えずに渡せる。[Antigravity CLI の標準入力仕様](https://antigravity.google/docs/cli/headless/#send-a-prompt)
- テキスト、推論、ツール呼び出し、実行計画（`plan`）の通知、またはプロンプトへの最終応答を受け取った時点で応答開始と判定する。プロンプトへの JSON-RPC エラー、応答開始後の異常終了、通常終了での応答欠落、プロンプトのタイムアウトでは ACP 側の失敗を返す。[ACP v1 エージェント計画仕様](https://agentclientprotocol.com/protocol/v1/agent-plan)
- 使用経路はログとクエリ結果の `headless_route`（`acp` または `print_fallback`）に残る。切替時は `headless_fallback` に `reason`、`exit_code`、`stderr` を記録する。起動できず終了コードが得られない場合は `null` になる。進化実行では [async_runner.py](shinka/core/async_runner.py) がクエリ結果の経路情報を試行の `metadata.json` に保存する。

## 実測結果

### 2回目の差し戻し修正後

| 確認 | 終了コード | 結果 |
| --- | ---: | --- |
| [公式残量確認の生ログ](logs/antigravity/check.log) | 0 | API キーを外して `agy usage --json` が `SUCCESS`。週間残量の表示は 57% |
| [sine の生ログ](logs/antigravity/sine.log) | 0 | `acp` で第1世代の `cody_waite_octant_horner` を1件適用。ACP 本体の終了コードも 0 |
| [Antigravity と既存 headless のテストログ](logs/antigravity/pytest-headless.log) | 0 | 30件成功。子が stdout と stderr を保持したまま本体が応答前に終了コード 17 で異常終了すると、理由・終了コード・stderr を記録して `print_fallback` に切り替えた。同じ条件で計画通知を受信済みの場合は ACP の失敗を返した |
| リポジトリルートで `shinka/.venv/bin/python -m pytest shinka/tests/` | 1 | 3356件成功、10件スキップ、既存4件失敗。失敗は `shinka/` を基準とする相対パスを使う編集テスト3件と、`wandb` が未導入のため失敗する認証テスト1件 |
| `shinka/` から CI と同じマーカー条件で全体テスト | 0 | 3358件成功、10件スキップ、2件除外 |

第1世代は `correct=true`。評価スコアは初期値の `0.1045206624370383` から `0.9999999999999996` に上がった。[経路とパッチのメタデータ](logs/antigravity/recheck-2/gen_1/metadata.json) · [正誤判定](logs/antigravity/recheck-2/gen_1/correct.json) · [評価指標](logs/antigravity/recheck-2/gen_1/metrics.json) · [生成コードと入出力](logs/antigravity/recheck-2/gen_1/)

### 差し戻し修正後

| 確認 | 終了コード | 結果 |
| --- | ---: | --- |
| [公式残量確認の生ログ](logs/antigravity/check.log) | 0 | API キーを外して `agy usage --json` が `SUCCESS`。週間残量の表示は 62% |
| [sine 再実行の生ログ](logs/antigravity/sine.log) | 0 | `acp`、ACP 本体も終了コード 0。第1世代に `cody_waite_cofunction_horner` を1件適用 |
| [print モードの標準入力を実機 CLI で確認した生ログ](logs/antigravity/print-stream.log) | 0 | 1件の `user` イベントに対して `SUCCESS` の `result` と応答 `OK` を取得 |
| [Antigravity と既存 headless のテストログ](logs/antigravity/pytest-headless.log) | 0 | 28件成功。計画通知直後に終了コード 17 でクラッシュした場合は切替なし。本体が同じ終了コードで異常終了し子が stderr を保持した場合は終了コードと stderr を保持して切替。150,000バイト超の入力はプロンプトファイルと受信内容がバイト単位で一致 |
| リポジトリルートで `shinka/.venv/bin/python -m pytest shinka/tests/` | 1 | 3354件成功、10件スキップ、既存4件失敗。編集テスト3件は `shinka/` を基準とする相対パスの参照で失敗し、W&B 認証テストは `wandb` が未導入のため失敗 |
| `shinka/` から CI と同じマーカー条件で全体テスト | 0 | 3356件成功、10件スキップ、2件除外 |

再実行で第1世代は `correct=true`。評価スコアは初期値の `0.1045206624370383` から `0.9999999999999996` に上がった。[経路とパッチのメタデータ](logs/antigravity/recheck/gen_1/metadata.json) · [正誤判定](logs/antigravity/recheck/gen_1/correct.json) · [評価指標](logs/antigravity/recheck/gen_1/metrics.json) · [生成コードと入出力](logs/antigravity/recheck/gen_1/)

実機 CLI は `--disable-slash-commands` が有効な場合に `--mode plan` が効かない旨を stderr に出力した。

### 初回実装時

| 確認 | 終了コード | 結果 |
| --- | ---: | --- |
| [公式 `agy usage --json` の生ログ](logs/antigravity/check.log) | 0 | 2回とも `SUCCESS`。Gemini Models の週間残量は実行前の表示で 65%、実行後の再確認で 62% |
| [sine 実行の生ログ](logs/antigravity/sine.log) | 0 | `acp`、ACP プロセスも終了コード 0。第1世代で `range_reduced_horner_taylor_sin` を1件適用 |
| [Antigravity と既存 headless のテストログ](logs/antigravity/pytest-headless.log) | 0 | ACP の正常応答・応答前のクラッシュ・初期化失敗・プロンプト失敗・タイムアウト・公式残量確認を検証 |
| CI と同じ除外条件での全体テスト | 0 | 3353件成功、10件スキップ、2件除外 |

第1世代は `correct=true`。161点で評価した `combined_score` は、初期プログラムの `0.1045206624370383` から `0.9999999999999996` に上がった。実行時の [経路とパッチのメタデータ](logs/antigravity/gen_1/metadata.json)、[正誤判定](logs/antigravity/gen_1/correct.json)、[評価指標](logs/antigravity/gen_1/metrics.json)、[生成コード](logs/antigravity/gen_1/main.py)、[プロンプト](logs/antigravity/gen_1/headless_prompt.md)、[モデルの生応答](logs/antigravity/gen_1/llm_response.txt) を収録した。

`sine.log` には、並列数を YAML の誤った階層に置いた初回実行の終了コード 2 と、設定修正後の成功実行の両方が含まれる。

リポジトリルートで `shinka/.venv/bin/python -m pytest shinka/tests/` を実行した結果は終了コード 1。既存の編集テスト3件が `shinka/` 基準の相対パスでテストデータを参照し、既存の W&B 認証テスト1件が別途導入が必要な `wandb` パッケージの読み込みで失敗した。CI と同様の除外条件でテストする場合は、`shinka/` を作業ディレクトリにする。

```bash
cd shinka
.venv/bin/python -m pytest tests/ -m "not requires_secrets and not models_dev_live"
```
