# ShinkaEvolve 導入記録 (T1R)

## 取得元

| 項目 | 値 |
|---|---|
| 上流 URL | https://github.com/SakanaAI/ShinkaEvolve.git |
| 取得コミット ID | `0f1ae6832551d8d0c8e74cdc6b019943cbcd0784` |
| コミット日時・件名 | 2026-11-30T20:37:50+01:00 docs: document search hint speedup and lock refresh |
| 取得日 | 2026-12-04 |
| パッケージ名 / 版 | `shinka-evolve` 0.0.8（`shinka/shinka/__init__.py` の `__version__`。pyproject の `dynamic = ["version"]` から取得） |

- 上流の `.git` は削除し、サブモジュールではなく通常ファイルとして `shinka/` 直下に配置した（上流で追跡されていた 464 ファイル全部）。
- 上流ファイルへの変更は `shinka/.gitignore` の末尾への追記だけ（下記）。
- コマンド・出力・終了コードの生ログ全体: [`logs/setup/setup.log`](logs/setup/setup.log)

## `shinka/.gitignore` への追記

上流の `.gitignore` には `*.log` があり、そのままだと `logs/setup/setup.log` が無視される。また `*.egg-info/` はルート直下（`/*.egg-info/`）しか指定されていない。そこで末尾に次を追記した。

```gitignore
# --- qwen-shinka-engine additions (T1R) ---
# Required local-env / cache ignores
.venv/
__pycache__/
*.pyc
*.egg-info/
.pytest_cache/
# Keep project setup docs and logs tracked (upstream ignores *.log)
!/SETUP.md
!/logs/
!/logs/**
```

## 再現手順（後続ワーカーが別 worktree で `shinka/.venv` を作り直す場合）

`shinka/.venv` は git で追跡していない。また editable install は worktree の絶対パスを `.pth` に書き込むため、別の worktree へコピーしても動かない。**各 worktree で作り直すこと。** コマンドはすべて worktree のルート（`shinka/` の親ディレクトリ）で実行する。uv は絶対パスで呼ぶ（非対話シェルでは PATH に `~/.local/bin` が入らないため）。

```bash
# 1. 仮想環境を作る（Python 3.12）
/home/smorce/.local/bin/uv venv --python 3.12 shinka/.venv

# 2. editable install（editable_mode=compat を必ず付ける。理由は下記）
/home/smorce/.local/bin/uv pip install --python shinka/.venv/bin/python -C editable_mode=compat -e shinka

# 3. 導入を確認する（終了コード 0、shinka.__file__ が shinka/shinka/__init__.py を指すこと）
shinka/.venv/bin/python -c "import importlib.metadata as m, shinka; print('shinka-evolve:', m.version('shinka-evolve')); print('shinka:', shinka.__file__)"; echo "EXIT=$?"

# 4. CLI エントリポイントを確認する（pyproject.toml の [project.scripts]）
for c in shinka_run shinka_launch shinka_models shinka_visualize; do shinka/.venv/bin/$c --help >/dev/null; echo "$c EXIT=$?"; done
```

### `-C editable_mode=compat` が必要な理由

指示どおりの `uv pip install --python shinka/.venv/bin/python -e shinka`（setuptools 既定の editable 方式）でも導入自体は成功する。ただし worktree のルートで確認コマンドを実行すると `shinka: None` になった（setup.log 参照）。原因は次のとおり。

- 既定方式は `sys.meta_path` に専用 finder を追加するが、この finder は標準の PathFinder より後に呼ばれる。
- `python -c` は `sys.path[0]` がカレントディレクトリになる。そのため worktree ルートにある外側の `shinka/`（`__init__.py` なし）を PathFinder が名前空間パッケージとして先に解決してしまう。
- `editable_mode=compat` を付けると `.pth` に `.../shinka` のパスが書き込まれる。PathFinder は名前空間パッケージより通常パッケージ（`shinka/shinka/__init__.py`）を優先するので、どのディレクトリから実行しても正しく解決される（`/tmp`、`shinka/`、worktree ルートの 3 か所で確認済み）。

ダミーパッケージ、別名パッケージ、手書きの版固定は一切使っていない。版は上流ソースの `__version__` から setuptools が自動で取得している。

## 確認コマンドと成功時の生ログ

`logs/setup/setup.log` から抜き出したもの（worktree ルートで実行、compat モードで再インストールした後）:

```
$ shinka/.venv/bin/python -c "import importlib.metadata as m, shinka; print('shinka-evolve:', m.version('shinka-evolve')); print('shinka:', shinka.__file__)"
shinka-evolve: 0.0.8
shinka: /home/smorce/agent-manager-local/swarm-worktrees/4c4c0bab54b1/T1/shinka/shinka/__init__.py
EXIT=0
```

CLI エントリポイント（出力の全文は setup.log にある。ここには先頭行と終了コードだけ載せる）:

```
$ shinka/.venv/bin/shinka_run --help
usage: shinka_run [-h] --task-dir TASK_DIR --results_dir RESULTS_DIR
EXIT=0

$ shinka/.venv/bin/shinka_launch --help
launch_hydra is powered by Hydra.
EXIT=0

$ shinka/.venv/bin/shinka_models --help
usage: shinka_models [-h] [--verbose]
EXIT=0

$ shinka/.venv/bin/shinka_visualize --help
usage: shinka_visualize [-h] [-p PORT] [--host HOST] [--allowed-host NAME]
EXIT=0
```

## 環境

- uv 0.7.13（`/home/smorce/.local/bin/uv`）、CPython 3.12.3（`/usr/bin/python3.12` をもとに作った venv）
- システム環境へのインストールなし。GPU ドライバ（528.24）は変更していない。API キーは使っていない（`--help` 以外の CLI は実行していない）。
- 依存パッケージ 102 個は `uv pip install` が解決した（`uv.lock` は使っていない。版を完全に固定したい場合は、上流の `shinka/uv.lock` を使う `uv sync --locked` を検討する）。
