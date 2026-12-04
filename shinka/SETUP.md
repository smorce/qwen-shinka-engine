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
# Keep project setup docs and logs tracked (upstream ignores *.log).
!/SETUP.md
!/logs/
!/logs/**
# Required local-env / cache ignores. These come AFTER the negations above
# so that they also apply under logs/ (later rules win in .gitignore).
.venv/
__pycache__/
*.pyc
*.egg-info/
.pytest_cache/
```

`.gitignore` では後に書いたルールが優先される。そのため、`!/logs/**` で `logs/` 配下のログを追跡対象に戻した**後**に 5 種類の除外ルールを書いている。こうすると `logs/` 配下にできた `.venv/`、`__pycache__/`、`*.pyc`、`*.egg-info/`、`.pytest_cache/` も無視される。`logs/x/` に 5 種類の生成物と `.log`・`.json` を置いて確かめた生ログは下の「`.gitignore` の検証（`logs/x/`）」にある。

### `.gitignore` の検証（`logs/x/`）

`logs/x/` に 5 種類の生成物と `run.log`・`result.json` を置き、生成物が無視（`!!`）され、`.log` と `.json` が追跡対象（`??`、`git add --dry-run` で追加される）になることを確かめた。確認後に `logs/x/` は削除した。`logs/setup/setup.log` の「Re-run [D]」から転記:

```
# Re-run [D]: 更新後の shinka/.gitignore を shinka/logs/x/ 配下で検証（5種類の生成物が無視され、.log と .json が追跡対象になること）
# cwd: /home/smorce/agent-manager-local/swarm-worktrees/4c4c0bab54b1/T1

$ test ! -e shinka/logs/x && mkdir -p shinka/logs/x/.venv/bin shinka/logs/x/__pycache__ shinka/logs/x/pkg.egg-info shinka/logs/x/.pytest_cache && touch shinka/logs/x/.venv/bin/python shinka/logs/x/__pycache__/m.cpython-312.pyc shinka/logs/x/m.pyc shinka/logs/x/pkg.egg-info/PKG-INFO shinka/logs/x/.pytest_cache/README.md && echo log > shinka/logs/x/run.log && echo "{}" > shinka/logs/x/result.json && find shinka/logs/x | sort
shinka/logs/x
shinka/logs/x/.pytest_cache
shinka/logs/x/.pytest_cache/README.md
shinka/logs/x/.venv
shinka/logs/x/.venv/bin
shinka/logs/x/.venv/bin/python
shinka/logs/x/__pycache__
shinka/logs/x/__pycache__/m.cpython-312.pyc
shinka/logs/x/m.pyc
shinka/logs/x/pkg.egg-info
shinka/logs/x/pkg.egg-info/PKG-INFO
shinka/logs/x/result.json
shinka/logs/x/run.log
EXIT=0

$ git status --porcelain --ignored --untracked-files=all shinka/logs/x/
?? shinka/logs/x/result.json
?? shinka/logs/x/run.log
!! shinka/logs/x/.pytest_cache/README.md
!! shinka/logs/x/.venv/bin/python
!! shinka/logs/x/__pycache__/m.cpython-312.pyc
!! shinka/logs/x/m.pyc
!! shinka/logs/x/pkg.egg-info/PKG-INFO
EXIT=0

$ git check-ignore -v --no-index shinka/logs/x/.venv/bin/python shinka/logs/x/__pycache__/m.cpython-312.pyc shinka/logs/x/m.pyc shinka/logs/x/pkg.egg-info/PKG-INFO shinka/logs/x/.pytest_cache/README.md
shinka/.gitignore:206:.venv/	shinka/logs/x/.venv/bin/python
shinka/.gitignore:207:__pycache__/	shinka/logs/x/__pycache__/m.cpython-312.pyc
shinka/.gitignore:208:*.pyc	shinka/logs/x/m.pyc
shinka/.gitignore:209:*.egg-info/	shinka/logs/x/pkg.egg-info/PKG-INFO
shinka/.gitignore:210:.pytest_cache/	shinka/logs/x/.pytest_cache/README.md
EXIT=0

$ git check-ignore -v --no-index shinka/logs/x/run.log shinka/logs/x/result.json; echo "check-ignore exit=$? (1 = none of the paths are ignored)"
shinka/.gitignore:203:!/logs/**	shinka/logs/x/run.log
shinka/.gitignore:203:!/logs/**	shinka/logs/x/result.json
check-ignore exit=0 (1 = none of the paths are ignored)
EXIT=0

$ git add --dry-run shinka/logs/x/
add 'shinka/logs/x/result.json'
add 'shinka/logs/x/run.log'
EXIT=0

$ rm -rf shinka/logs/x && test ! -e shinka/logs/x && echo "shinka/logs/x removed" && git ls-files shinka/.gitkeep | grep -c . ; git status --porcelain shinka/
shinka/logs/x removed
0
 M shinka/logs/setup/setup.log
EXIT=0

# NOTE: 直前の check-ignore -v は否定パターン（!/logs/**）に一致した行も表示して exit 0 を返す。表示された一致ルールは否定（=追跡対象に戻す）である。-v なしで「無視されるか」だけを判定し直した記録が次。

$ mkdir -p shinka/logs/x && echo log > shinka/logs/x/run.log && echo "{}" > shinka/logs/x/result.json && git check-ignore --no-index shinka/logs/x/run.log shinka/logs/x/result.json; echo "check-ignore exit=$? (1 = none of the paths are ignored)"; rm -rf shinka/logs/x; test ! -e shinka/logs/x && echo "shinka/logs/x removed"
check-ignore exit=1 (1 = none of the paths are ignored)
shinka/logs/x removed
EXIT=0
```

## 再現手順 1: 記録した上流コミットを取得して `shinka/` に配置する

`shinka/` はこのリポジトリで通常ファイルとして追跡しているので、後続ワーカーがこの手順を実行する必要は通常ない。上流から配置し直す場合や、内容が上流と一致するか確かめる場合に使う。`<repo>` はリポジトリ（worktree）のルート。

```bash
COMMIT=0f1ae6832551d8d0c8e74cdc6b019943cbcd0784
TMP=$(mktemp -d)
git clone https://github.com/SakanaAI/ShinkaEvolve.git "$TMP/ShinkaEvolve"
git -C "$TMP/ShinkaEvolve" checkout --detach "$COMMIT"
git -C "$TMP/ShinkaEvolve" rev-parse HEAD          # => 0f1ae683... であること
rm -rf "$TMP/ShinkaEvolve/.git"                     # サブモジュールにしない
mkdir -p <repo>/shinka
rm -f <repo>/shinka/.gitkeep                        # 既存のプレースホルダを削除する
cp -a "$TMP/ShinkaEvolve/." <repo>/shinka/          # 上流で追跡されていた 464 ファイル
test ! -e <repo>/shinka/.git && echo "shinka/.git: absent"
test ! -e <repo>/shinka/.gitkeep && echo "shinka/.gitkeep: absent"
# 最後に shinka/.gitignore の末尾へ上記の T1R 追記ブロックを足す
```

空のディレクトリ（`/tmp/t1r-repro/root`）でこの手順を実行した生ログ（`logs/setup/setup.log` の「Re-run [B]」から転記）:

```
$ git clone https://github.com/SakanaAI/ShinkaEvolve.git /tmp/t1r-repro/ShinkaEvolve
Cloning into '/tmp/t1r-repro/ShinkaEvolve'...
EXIT=0

$ git -C /tmp/t1r-repro/ShinkaEvolve checkout --detach 0f1ae6832551d8d0c8e74cdc6b019943cbcd0784
HEAD is now at 0f1ae68 docs: document search hint speedup and lock refresh
EXIT=0

$ git -C /tmp/t1r-repro/ShinkaEvolve rev-parse HEAD
0f1ae6832551d8d0c8e74cdc6b019943cbcd0784
EXIT=0

$ rm -rf /tmp/t1r-repro/ShinkaEvolve/.git && mkdir -p /tmp/t1r-repro/root/shinka && cp -a /tmp/t1r-repro/ShinkaEvolve/. /tmp/t1r-repro/root/shinka/ && test ! -e /tmp/t1r-repro/root/shinka/.git && echo 'shinka/.git: absent' && find /tmp/t1r-repro/root/shinka -type f | wc -l
shinka/.git: absent
464
EXIT=0
```

取得物とこのブランチの `shinka/` を比較した結果。差分は `.gitignore` 末尾の T1R 追記だけ（`SETUP.md`、`logs/`、無視対象の生成物は比較から除外）:

```
$ diff -r --exclude=.venv --exclude=__pycache__ --exclude='*.egg-info' --exclude=.pytest_cache --exclude=logs --exclude=SETUP.md /tmp/t1r-repro/root/shinka /home/smorce/agent-manager-local/swarm-worktrees/4c4c0bab54b1/T1/shinka | head -n 40
diff -r '--exclude=.venv' '--exclude=__pycache__' '--exclude=*.egg-info' '--exclude=.pytest_cache' '--exclude=logs' '--exclude=SETUP.md' /tmp/t1r-repro/root/shinka/.gitignore /home/smorce/agent-manager-local/swarm-worktrees/4c4c0bab54b1/T1/shinka/.gitignore
197a198,210
> 
> # --- qwen-shinka-engine additions (T1R) ---
> # Keep project setup docs and logs tracked (upstream ignores *.log).
> !/SETUP.md
> !/logs/
> !/logs/**
> # Required local-env / cache ignores. These come AFTER the negations above
> # so that they also apply under logs/ (later rules win in .gitignore).
> .venv/
> __pycache__/
> *.pyc
> *.egg-info/
> .pytest_cache/
EXIT=0
```

### タスク開始時点のチェックアウトからの実行記録（`.gitkeep` の削除を含む）

タスク開始時点のコミット（main `e981f3f`、`shinka/` には `.gitkeep` だけがある）を一時 worktree に取り出し、上の手順を実行した。`.gitkeep` が削除（`D`）され、配置後のインデックスに `.gitkeep`・`.git/`・`.venv/` が無く、内容がこのブランチの `shinka/` と一致した。`logs/setup/setup.log` の「Re-run [C]」から転記:

```
# Re-run [C]: タスク開始時点のチェックアウト (main e981f3f) から SETUP.md「再現手順 1」を実行し、shinka/.gitkeep が残らないことを確認
# cwd: /home/smorce/agent-manager-local/swarm-worktrees/4c4c0bab54b1/T1

$ git rev-parse main && git ls-tree -r --name-only e981f3f -- shinka/
e981f3f18a0036c4b170c85f59e7f619a36f7de5
shinka/.gitkeep
EXIT=0

$ rm -rf /tmp/t1r2 && mkdir -p /tmp/t1r2 && git worktree add --detach /tmp/t1r2/wt e981f3f && ls -A /tmp/t1r2/wt/shinka
Preparing worktree (detached HEAD e981f3f)
HEAD is now at e981f3f Merge swarm task T2: T1-5a ローカル埋め込みサーバ構築と固定ペア比較
.gitkeep
EXIT=0

$ git clone https://github.com/SakanaAI/ShinkaEvolve.git /tmp/t1r2/ShinkaEvolve
Cloning into '/tmp/t1r2/ShinkaEvolve'...
EXIT=0

$ git -C /tmp/t1r2/ShinkaEvolve checkout --detach 0f1ae6832551d8d0c8e74cdc6b019943cbcd0784 && git -C /tmp/t1r2/ShinkaEvolve rev-parse HEAD
HEAD is now at 0f1ae68 docs: document search hint speedup and lock refresh
0f1ae6832551d8d0c8e74cdc6b019943cbcd0784
EXIT=0

$ rm -rf /tmp/t1r2/ShinkaEvolve/.git && rm -f /tmp/t1r2/wt/shinka/.gitkeep && cp -a /tmp/t1r2/ShinkaEvolve/. /tmp/t1r2/wt/shinka/ && test ! -e /tmp/t1r2/wt/shinka/.git && echo "shinka/.git: absent" && test ! -e /tmp/t1r2/wt/shinka/.gitkeep && echo "shinka/.gitkeep: absent"
shinka/.git: absent
shinka/.gitkeep: absent
EXIT=0

$ sed -n '/^# --- qwen-shinka-engine additions (T1R) ---$/,$p' shinka/.gitignore > /tmp/t1r2/t1r-block.txt && { echo; cat /tmp/t1r2/t1r-block.txt; } >> /tmp/t1r2/wt/shinka/.gitignore && tail -n 13 /tmp/t1r2/wt/shinka/.gitignore

# --- qwen-shinka-engine additions (T1R) ---
# Keep project setup docs and logs tracked (upstream ignores *.log).
!/SETUP.md
!/logs/
!/logs/**
# Required local-env / cache ignores. These come AFTER the negations above
# so that they also apply under logs/ (later rules win in .gitignore).
.venv/
__pycache__/
*.pyc
*.egg-info/
.pytest_cache/
EXIT=0

$ cd /tmp/t1r2/wt && git add -A shinka && git status --porcelain shinka/.gitkeep shinka/.gitignore && git diff --cached --name-status -- shinka/.gitkeep && git ls-files shinka/ | grep -c . && (git ls-files shinka/ | grep -E "^shinka/(\.gitkeep|\.git/|\.venv/)" || echo "no .gitkeep/.git/.venv in index")
A  shinka/.gitignore
D  shinka/.gitkeep
D	shinka/.gitkeep
464
no .gitkeep/.git/.venv in index
EXIT=0

$ diff -r --exclude=.venv --exclude=__pycache__ --exclude="*.egg-info" --exclude=.pytest_cache --exclude=logs --exclude=SETUP.md /tmp/t1r2/wt/shinka shinka && echo "identical (excluding SETUP.md, logs/, generated files)"
identical (excluding SETUP.md, logs/, generated files)
EXIT=0

$ git worktree remove --force /tmp/t1r2/wt && rm -rf /tmp/t1r2 && (git worktree list | grep t1r2 || echo "temp worktree removed")
temp worktree removed
EXIT=0
```

## 再現手順 2: 別 worktree で `shinka/.venv` を作り直す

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

### 空の環境での実行記録

この手順を、このブランチの HEAD を `git worktree add` しただけの新しい worktree（`/tmp/t1r-repro/wt`、`.venv` なし）で実行した。以下は `logs/setup/setup.log` の「Re-run [C]」からの転記。`uv pip install` の出力は 100 行以上あるため、ここではコマンドの直後 3 行と、最後の 1 行・終了コードだけを載せる（全文は setup.log にある）。それ以外は省略していない。

```
$ git worktree add --detach /tmp/t1r-repro/wt HEAD && git -C /tmp/t1r-repro/wt rev-parse HEAD
Preparing worktree (detached HEAD 1e96c5a)
HEAD is now at 1e96c5a T1R Shinka導入の確定
1e96c5ad1283ab629d0620fd79b5eee268a3865a
EXIT=0

# cwd: /tmp/t1r-repro/wt（新しい worktree のルート）
$ test ! -e shinka/.venv && echo 'shinka/.venv: absent (empty environment)'; git status --porcelain | wc -l
shinka/.venv: absent (empty environment)
0
EXIT=0

$ /home/smorce/.local/bin/uv venv --python 3.12 shinka/.venv
Using CPython 3.12.3 interpreter at: /usr/bin/python3.12
Creating virtual environment at: shinka/.venv
Activate with: source shinka/.venv/bin/activate
EXIT=0

$ /home/smorce/.local/bin/uv pip install --python shinka/.venv/bin/python -C editable_mode=compat -e shinka
Using Python 3.12.3 environment at: shinka/.venv
Resolved 102 packages in 400ms
   Building shinka-evolve @ file:///tmp/t1r-repro/wt/shinka
...（中略。全文は setup.log）
 + yarl==1.25.1
EXIT=0

$ shinka/.venv/bin/python -c "import importlib.metadata as m, shinka; print('shinka-evolve:', m.version('shinka-evolve')); print('shinka:', shinka.__file__)"
shinka-evolve: 0.0.8
shinka: /tmp/t1r-repro/wt/shinka/shinka/__init__.py
EXIT=0

$ /home/smorce/.local/bin/uv pip show --python shinka/.venv/bin/python shinka-evolve
Using Python 3.12.3 environment at: shinka/.venv
Name: shinka-evolve
Version: 0.0.8
Location: /tmp/t1r-repro/wt/shinka/.venv/lib/python3.12/site-packages
Editable project location: /tmp/t1r-repro/wt/shinka
Requires: adjusttext, aiofiles, anthropic, backoff, boto3, dill, google-genai, httpx, hydra-core, instructor, markdown, matplotlib, moviepy, networkx, numpy, openai, pandas, psutil, pydantic, python-dotenv, python-levenshtein, radon, requests, scikit-learn, seaborn, unidiff
Required-by:
EXIT=0
```

同じ worktree での CLI の確認（出力全文）:

```
$ shinka/.venv/bin/shinka_run --help
usage: shinka_run [-h] --task-dir TASK_DIR --results_dir RESULTS_DIR
                  --num_generations NUM_GENERATIONS [--set NS.FIELD=VALUE]
                  [--config-fname CONFIG_FNAME]
                  [--max-evaluation-jobs MAX_EVALUATION_JOBS]
                  [--max-proposal-jobs MAX_PROPOSAL_JOBS]
                  [--max-db-workers MAX_DB_WORKERS] [--verbose | --no-verbose]
                  [--debug]

Run async Shinka evolution from a task directory.

Task directory contract:
  - evaluate.py
  - initial.<ext> (e.g. initial.py, initial.jl)

options:
  -h, --help            show this help message and exit

required arguments:
  --task-dir TASK_DIR   Directory containing evaluate.py and initial.<ext>.
  --results_dir RESULTS_DIR
                        Output directory for run artifacts/logs/databases. Authoritative: always sets evo.results_dir.
  --num_generations NUM_GENERATIONS
                        Number of generations to run. Authoritative: always sets evo.num_generations.

overrides:
  --set NS.FIELD=VALUE  Repeatable namespaced override.
                        Examples: --set evo.max_patch_attempts=4 --set db.num_islands=2 --set job.extra_cmd_args='{"seed":42}'
  --config-fname CONFIG_FNAME
                        Optional YAML config loaded before --set. Relative paths resolve from --task-dir. Supports evo/db/job or evo_config/db_config/job_config.

concurrency:
  --max-evaluation-jobs MAX_EVALUATION_JOBS
                        Override ShinkaEvolveRunner max_evaluation_jobs.
  --max-proposal-jobs MAX_PROPOSAL_JOBS
                        Override ShinkaEvolveRunner max_proposal_jobs.
  --max-db-workers MAX_DB_WORKERS
                        Override ShinkaEvolveRunner max_db_workers.

output/verbosity:
  --verbose, --no-verbose
                        Enable verbose runner logging (default: enabled; use --no-verbose to disable).
  --debug               Enable extra async runner diagnostics.

Override grammar:
  --set <namespace>.<field>=<value>
  namespaces: evo, db, job
  list/dict values must be valid JSON
  bool values: true,false,1,0,yes,no (case-insensitive)

Common evo settings via --set:
  budget: --set evo.max_api_costs=0.5
  models: --set evo.llm_models='["gpt-5-mini","gemini-3-flash-preview"]'
  patching: --set evo.patch_types='["diff","full"]' --set evo.patch_type_probs='[0.7,0.3]'
  llm kwargs: --set evo.llm_kwargs='{"temperatures":[0.0,0.5,1.0],"max_tokens":16384}'
  quality controls: --set evo.max_patch_resamples=3 --set evo.max_patch_attempts=1 --set evo.max_novelty_attempts=3
  embeddings: --set evo.embedding_model=text-embedding-3-small --set evo.code_embed_sim_threshold=0.99
              --set evo.embedding_model=local/text-embeddings-inference@http://localhost:8080/v1

Common db settings via --set:
  islands: --set db.num_islands=2
  parent selection: --set db.parent_selection_strategy=weighted
  archive: --set db.archive_size=40 --set db.num_archive_inspirations=1
  migration: --set db.migration_interval=10 --set db.migration_rate=0.0

Examples:
  Minimal:
    shinka_run --task-dir examples/circle_packing --results_dir results/circle_small --num_generations 20

  With overrides:
    shinka_run --task-dir examples/circle_packing --results_dir results/circle_custom --num_generations 50 --set db.num_islands=2 --set db.parent_selection_strategy=weighted --set job.time=00:10:00 --set job.activate_script=.venv/bin/activate --set evo.llm_models='["gpt-5-mini","gemini-3-flash-preview"]'

Failure behavior:
  - unknown namespace/field: non-zero exit
  - invalid value type: non-zero exit
  - missing evaluate.py or initial.<ext>/invalid --config-fname YAML: non-zero exit

Precedence:
  - --config-fname YAML loads first; --set overrides config YAML
  - --results_dir always sets evo.results_dir
  - --num_generations always sets evo.num_generations
EXIT=0

$ shinka/.venv/bin/shinka_launch --help
launch_hydra is powered by Hydra.

== Configuration groups ==
Compose your configuration from those groups (group=option)

cluster: gcp, local, remote
database: island_large, island_medium, island_small
evolution: large_budget, medium_budget, small_budget
task: circle_packing, novelty_generator
variant: circle_packing_example, default, novelty_generator_example


== Config ==
Override anything in the config (foo.bar=value)

verbose: false
results_dir: results
run_name: ${now:%Y.%m.%d}${now:%H%M%S}
output_dir: ${results_dir}/${exp_name}/${run_name}${variant_suffix}
db_config:
  _target_: shinka.database.DatabaseConfig
  num_islands: 2
  archive_size: 40
  elite_selection_ratio: 0.3
  num_archive_inspirations: 1
  num_top_k_inspirations: 1
  migration_interval: 10
  migration_rate: 0.0
  island_elitism: true
  enforce_island_separation: true
  parent_selection_strategy: weighted
  parent_selection_lambda: 10.0
  db_path: null
max_evaluation_jobs: 4
max_proposal_jobs: 6
max_db_workers: 2
evo_config:
  _target_: shinka.core.EvolutionConfig
  patch_types:
  - diff
  - full
  - cross
  patch_type_probs:
  - 0.6
  - 0.3
  - 0.1
  num_generations: 50
  max_patch_resamples: 3
  max_patch_attempts: 1
  llm_models:
  - gpt-5-mini
  - gemini-3-flash-preview
  - gemini-3.1-pro-preview
  - gpt-5.4
  llm_dynamic_selection: ucb
  llm_dynamic_selection_kwargs:
    cost_aware_coef: 0.5
  llm_kwargs:
    temperatures:
    - 0.0
    - 0.5
    - 1.0
    max_tokens: 16384
  meta_rec_interval: 10
  embedding_model: text-embedding-3-small
  code_embed_sim_threshold: 0.99
  enable_controlled_oversubscription: false
  results_dir: ${output_dir}
  task_sys_msg: 'You are an expert mathematician specializing in circle packing problems
    and computational geometry. The best known result for the sum of radii when packing
    26 circles in a unit square is 2.635.


    Key insights to explore:

    1. The optimal arrangement likely involves variable-sized circles

    2. A pure hexagonal arrangement may not be optimal due to edge effects

    3. The densest known circle packings often use a hybrid approach

    4. The optimization routine is critically important - simple physics-based models
    with carefully tuned parameters

    5. Consider strategic placement of circles at square corners and edges

    6. Adjusting the pattern to place larger circles at the center and smaller at
    the edges

    7. The math literature suggests special arrangements for specific values of n


    Be creative and try to find a new solution.

    '
  language: python
  init_program_path: examples/circle_packing/initial.py
  job_type: local
evaluate_function:
  _target_: examples.circle_packing.evaluate.main
  program_path: ???
  results_dir: ???
distributed_job_config:
  _target_: shinka.launch.SlurmCondaJobConfig
  modules:
  - cuda/12.4
  - cudnn/8.9.7
  - hpcx/2.20
  eval_program_path: shinka/eval_hydra.py
  conda_env: shinka
  time: 00:10:00
  cpus: 1
  gpus: 0
  mem: 8G
exp_name: shinka_circle_packing
job_config:
  _target_: shinka.launch.LocalJobConfig
  eval_program_path: ${distributed_job_config.eval_program_path}
variant_suffix: _default


Powered by Hydra (https://hydra.cc)
Use --hydra-help to view Hydra specific help


EXIT=0

$ shinka/.venv/bin/shinka_models --help
usage: shinka_models [-h] [--verbose]

Inspect current environment variables and discovered .env files, then emit JSON for catalog LLM and embedding models that are usable in the current environment.

options:
  -h, --help  show this help message and exit
  --verbose   Print the full JSON payload instead of only the available model list.

Output shape:
  {
    "embedding": [...],
    "llm": [...]
  }

Verbose output shape:
  {
    "available_providers": [
      {"provider": "google", "env_vars": {"GEMINI_API_KEY": true}, "llm_models": [...], "embedding_models": [...]}
    ],
    "embedding": [...],
    "llm": [...]
  }

Readiness checks are strict and provider-specific:
  anthropic: ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN
  azure LLM: AZURE_OPENAI_API_KEY + AZURE_API_ENDPOINT
  azure embedding: AZURE_OPENAI_API_KEY + AZURE_API_ENDPOINT + AZURE_API_VERSION
  bedrock: (AWS_ACCESS_KEY_ID + AWS_SECRET_ACCESS_KEY or AWS_BEARER_TOKEN_BEDROCK) + (AWS_REGION_NAME or AWS_REGION)
  deepseek: DEEPSEEK_API_KEY
  google: GEMINI_API_KEY or GOOGLE_GENAI_USE_VERTEXAI + GOOGLE_CLOUD_PROJECT + GOOGLE_CLOUD_LOCATION
  openai: OPENAI_API_KEY
  openrouter: OPENROUTER_API_KEY

Security:
  only availability booleans are printed; API key values are never shown

Default output:
  JSON object with separate embedding and llm lists
Verbose output:
  full JSON payload with provider details and the same top-level lists
EXIT=0

$ shinka/.venv/bin/shinka_visualize --help
usage: shinka_visualize [-h] [-p PORT] [--host HOST] [--allowed-host NAME]
                        [--open] [--db DB]
                        [root_directory]

Serve the Shinka visualization UI for evolution results.

positional arguments:
  root_directory        Root directory to search for database files (default:
                        current working directory)

options:
  -h, --help            show this help message and exit
  -p PORT, --port PORT  Port to listen on (default: 8000).
  --host HOST           Address to listen on (default: 127.0.0.1, this machine
                        only). Use 0.0.0.0 to accept connections from other
                        machines; the server has no authentication.
  --allowed-host NAME   Extra hostname browsers may use to reach the server,
                        e.g. a DNS alias or reverse-proxy name. Repeatable.
                        localhost, IP addresses and this machine's hostname
                        are always accepted; a server that listens beyond
                        localhost also accepts the machine's full and .local
                        names. The accepted names are printed at start-up.
  --open                Open browser on the local machine (if DISPLAY is set)
  --db DB               Path to a specific database file to serve.
EXIT=0
```

## 確認コマンドと成功時の生ログ

`logs/setup/setup.log` から抜き出したもの（worktree ルートで実行、compat モードで再インストールした後）:

```
$ shinka/.venv/bin/python -c "import importlib.metadata as m, shinka; print('shinka-evolve:', m.version('shinka-evolve')); print('shinka:', shinka.__file__)"
shinka-evolve: 0.0.8
shinka: /home/smorce/agent-manager-local/swarm-worktrees/4c4c0bab54b1/T1/shinka/shinka/__init__.py
EXIT=0
```

CLI エントリポイント（`logs/setup/setup.log` から、成功時のコマンド・出力全文・終了コードをそのまま転記。worktree ルートで実行）:

```
$ shinka/.venv/bin/shinka_run --help
usage: shinka_run [-h] --task-dir TASK_DIR --results_dir RESULTS_DIR
                  --num_generations NUM_GENERATIONS [--set NS.FIELD=VALUE]
                  [--config-fname CONFIG_FNAME]
                  [--max-evaluation-jobs MAX_EVALUATION_JOBS]
                  [--max-proposal-jobs MAX_PROPOSAL_JOBS]
                  [--max-db-workers MAX_DB_WORKERS] [--verbose | --no-verbose]
                  [--debug]

Run async Shinka evolution from a task directory.

Task directory contract:
  - evaluate.py
  - initial.<ext> (e.g. initial.py, initial.jl)

options:
  -h, --help            show this help message and exit

required arguments:
  --task-dir TASK_DIR   Directory containing evaluate.py and initial.<ext>.
  --results_dir RESULTS_DIR
                        Output directory for run artifacts/logs/databases. Authoritative: always sets evo.results_dir.
  --num_generations NUM_GENERATIONS
                        Number of generations to run. Authoritative: always sets evo.num_generations.

overrides:
  --set NS.FIELD=VALUE  Repeatable namespaced override.
                        Examples: --set evo.max_patch_attempts=4 --set db.num_islands=2 --set job.extra_cmd_args='{"seed":42}'
  --config-fname CONFIG_FNAME
                        Optional YAML config loaded before --set. Relative paths resolve from --task-dir. Supports evo/db/job or evo_config/db_config/job_config.

concurrency:
  --max-evaluation-jobs MAX_EVALUATION_JOBS
                        Override ShinkaEvolveRunner max_evaluation_jobs.
  --max-proposal-jobs MAX_PROPOSAL_JOBS
                        Override ShinkaEvolveRunner max_proposal_jobs.
  --max-db-workers MAX_DB_WORKERS
                        Override ShinkaEvolveRunner max_db_workers.

output/verbosity:
  --verbose, --no-verbose
                        Enable verbose runner logging (default: enabled; use --no-verbose to disable).
  --debug               Enable extra async runner diagnostics.

Override grammar:
  --set <namespace>.<field>=<value>
  namespaces: evo, db, job
  list/dict values must be valid JSON
  bool values: true,false,1,0,yes,no (case-insensitive)

Common evo settings via --set:
  budget: --set evo.max_api_costs=0.5
  models: --set evo.llm_models='["gpt-5-mini","gemini-3-flash-preview"]'
  patching: --set evo.patch_types='["diff","full"]' --set evo.patch_type_probs='[0.7,0.3]'
  llm kwargs: --set evo.llm_kwargs='{"temperatures":[0.0,0.5,1.0],"max_tokens":16384}'
  quality controls: --set evo.max_patch_resamples=3 --set evo.max_patch_attempts=1 --set evo.max_novelty_attempts=3
  embeddings: --set evo.embedding_model=text-embedding-3-small --set evo.code_embed_sim_threshold=0.99
              --set evo.embedding_model=local/text-embeddings-inference@http://localhost:8080/v1

Common db settings via --set:
  islands: --set db.num_islands=2
  parent selection: --set db.parent_selection_strategy=weighted
  archive: --set db.archive_size=40 --set db.num_archive_inspirations=1
  migration: --set db.migration_interval=10 --set db.migration_rate=0.0

Examples:
  Minimal:
    shinka_run --task-dir examples/circle_packing --results_dir results/circle_small --num_generations 20

  With overrides:
    shinka_run --task-dir examples/circle_packing --results_dir results/circle_custom --num_generations 50 --set db.num_islands=2 --set db.parent_selection_strategy=weighted --set job.time=00:10:00 --set job.activate_script=.venv/bin/activate --set evo.llm_models='["gpt-5-mini","gemini-3-flash-preview"]'

Failure behavior:
  - unknown namespace/field: non-zero exit
  - invalid value type: non-zero exit
  - missing evaluate.py or initial.<ext>/invalid --config-fname YAML: non-zero exit

Precedence:
  - --config-fname YAML loads first; --set overrides config YAML
  - --results_dir always sets evo.results_dir
  - --num_generations always sets evo.num_generations
EXIT=0

$ shinka/.venv/bin/shinka_launch --help
launch_hydra is powered by Hydra.

== Configuration groups ==
Compose your configuration from those groups (group=option)

cluster: gcp, local, remote
database: island_large, island_medium, island_small
evolution: large_budget, medium_budget, small_budget
task: circle_packing, novelty_generator
variant: circle_packing_example, default, novelty_generator_example


== Config ==
Override anything in the config (foo.bar=value)

verbose: false
results_dir: results
run_name: ${now:%Y.%m.%d}${now:%H%M%S}
output_dir: ${results_dir}/${exp_name}/${run_name}${variant_suffix}
db_config:
  _target_: shinka.database.DatabaseConfig
  num_islands: 2
  archive_size: 40
  elite_selection_ratio: 0.3
  num_archive_inspirations: 1
  num_top_k_inspirations: 1
  migration_interval: 10
  migration_rate: 0.0
  island_elitism: true
  enforce_island_separation: true
  parent_selection_strategy: weighted
  parent_selection_lambda: 10.0
  db_path: null
max_evaluation_jobs: 4
max_proposal_jobs: 6
max_db_workers: 2
evo_config:
  _target_: shinka.core.EvolutionConfig
  patch_types:
  - diff
  - full
  - cross
  patch_type_probs:
  - 0.6
  - 0.3
  - 0.1
  num_generations: 50
  max_patch_resamples: 3
  max_patch_attempts: 1
  llm_models:
  - gpt-5-mini
  - gemini-3-flash-preview
  - gemini-3.1-pro-preview
  - gpt-5.4
  llm_dynamic_selection: ucb
  llm_dynamic_selection_kwargs:
    cost_aware_coef: 0.5
  llm_kwargs:
    temperatures:
    - 0.0
    - 0.5
    - 1.0
    max_tokens: 16384
  meta_rec_interval: 10
  embedding_model: text-embedding-3-small
  code_embed_sim_threshold: 0.99
  enable_controlled_oversubscription: false
  results_dir: ${output_dir}
  task_sys_msg: 'You are an expert mathematician specializing in circle packing problems
    and computational geometry. The best known result for the sum of radii when packing
    26 circles in a unit square is 2.635.


    Key insights to explore:

    1. The optimal arrangement likely involves variable-sized circles

    2. A pure hexagonal arrangement may not be optimal due to edge effects

    3. The densest known circle packings often use a hybrid approach

    4. The optimization routine is critically important - simple physics-based models
    with carefully tuned parameters

    5. Consider strategic placement of circles at square corners and edges

    6. Adjusting the pattern to place larger circles at the center and smaller at
    the edges

    7. The math literature suggests special arrangements for specific values of n


    Be creative and try to find a new solution.

    '
  language: python
  init_program_path: examples/circle_packing/initial.py
  job_type: local
evaluate_function:
  _target_: examples.circle_packing.evaluate.main
  program_path: ???
  results_dir: ???
distributed_job_config:
  _target_: shinka.launch.SlurmCondaJobConfig
  modules:
  - cuda/12.4
  - cudnn/8.9.7
  - hpcx/2.20
  eval_program_path: shinka/eval_hydra.py
  conda_env: shinka
  time: 00:10:00
  cpus: 1
  gpus: 0
  mem: 8G
exp_name: shinka_circle_packing
job_config:
  _target_: shinka.launch.LocalJobConfig
  eval_program_path: ${distributed_job_config.eval_program_path}
variant_suffix: _default


Powered by Hydra (https://hydra.cc)
Use --hydra-help to view Hydra specific help


EXIT=0

$ shinka/.venv/bin/shinka_models --help
usage: shinka_models [-h] [--verbose]

Inspect current environment variables and discovered .env files, then emit JSON for catalog LLM and embedding models that are usable in the current environment.

options:
  -h, --help  show this help message and exit
  --verbose   Print the full JSON payload instead of only the available model list.

Output shape:
  {
    "embedding": [...],
    "llm": [...]
  }

Verbose output shape:
  {
    "available_providers": [
      {"provider": "google", "env_vars": {"GEMINI_API_KEY": true}, "llm_models": [...], "embedding_models": [...]}
    ],
    "embedding": [...],
    "llm": [...]
  }

Readiness checks are strict and provider-specific:
  anthropic: ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN
  azure LLM: AZURE_OPENAI_API_KEY + AZURE_API_ENDPOINT
  azure embedding: AZURE_OPENAI_API_KEY + AZURE_API_ENDPOINT + AZURE_API_VERSION
  bedrock: (AWS_ACCESS_KEY_ID + AWS_SECRET_ACCESS_KEY or AWS_BEARER_TOKEN_BEDROCK) + (AWS_REGION_NAME or AWS_REGION)
  deepseek: DEEPSEEK_API_KEY
  google: GEMINI_API_KEY or GOOGLE_GENAI_USE_VERTEXAI + GOOGLE_CLOUD_PROJECT + GOOGLE_CLOUD_LOCATION
  openai: OPENAI_API_KEY
  openrouter: OPENROUTER_API_KEY

Security:
  only availability booleans are printed; API key values are never shown

Default output:
  JSON object with separate embedding and llm lists
Verbose output:
  full JSON payload with provider details and the same top-level lists
EXIT=0

$ shinka/.venv/bin/shinka_visualize --help
usage: shinka_visualize [-h] [-p PORT] [--host HOST] [--allowed-host NAME]
                        [--open] [--db DB]
                        [root_directory]

Serve the Shinka visualization UI for evolution results.

positional arguments:
  root_directory        Root directory to search for database files (default:
                        current working directory)

options:
  -h, --help            show this help message and exit
  -p PORT, --port PORT  Port to listen on (default: 8000).
  --host HOST           Address to listen on (default: 127.0.0.1, this machine
                        only). Use 0.0.0.0 to accept connections from other
                        machines; the server has no authentication.
  --allowed-host NAME   Extra hostname browsers may use to reach the server,
                        e.g. a DNS alias or reverse-proxy name. Repeatable.
                        localhost, IP addresses and this machine's hostname
                        are always accepted; a server that listens beyond
                        localhost also accepts the machine's full and .local
                        names. The accepted names are printed at start-up.
  --open                Open browser on the local machine (if DISPLAY is set)
  --db DB               Path to a specific database file to serve.
EXIT=0
```

## 環境

- uv 0.7.13（`/home/smorce/.local/bin/uv`）、CPython 3.12.3（`/usr/bin/python3.12` をもとに作った venv）
- システム環境へのインストールなし。GPU ドライバ（528.24）は変更していない。API キーは使っていない（`--help` 以外の CLI は実行していない）。
- 依存パッケージ 102 個は `uv pip install` が解決した（`uv.lock` は使っていない。版を完全に固定したい場合は、上流の `shinka/uv.lock` を使う `uv sync --locked` を検討する）。
