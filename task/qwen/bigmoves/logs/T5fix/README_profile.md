# T5fix-A：統合オーバーヘッドのプロファイル（変更前＝HEAD e712c23 のシード）

## 結論（先に）
- **シード固有の上乗せは、構造的にはほぼゼロ（むしろ head 部分はベースラインより軽い）。** E2E の差は、`model.model` の実行ごとのばらつき（ノイズ）で決まっている。
- 同じプロセスの中（in-situ、実際の decode_greedy の中で CPU 時刻を記録）では、1 ステップあたりシードのほうが **0.05 ms 速い**。
  head と帳簿の部分が 0.085 ms/step（ベースラインは 0.135 ms/step）。1 decode あたりの固定費の差は −0.03 ms/decode（トークンあたり −0.0005 ms）。
- ホスト同期は **1 decode に 1 回だけ**（`initial.py:338` の最後の `maxcnt.item()`）。ステップあたり 1/64 = 0.0156 回。ステップごとの `.item()` はない。
  課題文の「`_screen_argmax` の `.item()` 同期」という容疑は、速度を測る経路（B=1、return_logits=False、`_screen_graph`）には当てはまらない。sync debug の警告数で確かめた（較正として既知の `.item()` 1 回で警告 1 件を確認済み）。
- 1 ステップ約 24 ms のうち **98% 超が `model.model`**（CPU 側の起動コスト。1 ステップで aten 演算約 8,200 個）。head 側をいくら削っても、E2E に効くのは最大でも約 0.2%（0.05 ms / 24 ms）。
  一方、E2E の 1 回ごとのばらつきは ±1〜2%（36〜42 tok/s の外れ値あり）。

## 計測
- スクリプト：`profile_step.py`（`--seed` に任意の initial.py 変種を渡せる。タスク B の変更後の計測にもそのまま使える）。
  - モデル：`--baseline` の `load_model_and_tokenizer()`（evaluate.py が使う関数と同じ。revision `2fc06364…`）。program は importlib + `exec(compile(...))` でファイルパスから読む（evaluate.py の `_load_decode` と同じ）。
  - 入力：`task/qwen_bigmoves/prompts_holdout.json`（4 プロンプト × max_new_tokens=64）。トークン化は evaluate.py と同じ。
  - E2E：evaluate.py と同じ形（全件を 1 回で計測、前後に synchronize）。各 1 回ウォームアップのあと、シードとベースラインを交互に N 回（順序も交互）。
  - in-situ：`model.model`（とベースラインの `lm_head`）に forward の前後フックを付け、シードの `_screen_graph` / `_screen_argmax` / `_get_head` をラップして CPU 時刻を記録する（`--wrap-fn` で変更できる）。
    フックとラッパがあるので、実測より数 µs/step 重く出る。両方の program に同じフックを付けるので、差の比較には効かない。
  - 単体ベンチ：50 回ずつ積んで synchronize し、中央値を取る（連続で何百回も積むと CUDA の起動キューが埋まり、cpu_enqueue が wall に引きずられる。
    1 回目の全設定の計測でこれが起きた（head_seed 0.149 ms、head_ref 0.390 ms）。そのため測り方を直して全設定をやり直した。`profile_before.json` はやり直した結果）。
- `profile_before.json`：2026-12-08 16:33 JST、フル設定（N=5）。`env` 欄：nvidia-smi に他の GPU プロセスは出ていない（WSL2 なので列挙されない可能性あり）。
  別ユーザーの `python3`（PID 1360071、CPU 74.5%）が常時動いていた。CPU が律速の計測なので、ばらつきの原因の候補。

## 数値（profile_before.json）
| 項目 | シード | ベースライン | 差（シード − ベース） |
|---|---|---|---|
| E2E tok/s（中央値、N=5） | 40.952 | 41.590 | ratio 0.985（回ごとの比の中央値 0.995） |
| E2E ms/token | 24.419 | 24.044 | **+0.375** |
| 各回 tok/s | 40.95, 40.80, 41.42, **36.25**, 41.66 | 41.05, 41.59, 41.62, 41.19, 41.73 | |
| in-situ decode の wall（ms/decode） | 1540.3 | 1550.8 | −10.5（トークンあたり −0.16） |
| in-situ step_total（ms/step） | 24.439 | 24.605 | −0.166 |
| └ model_model（ms/step、step 0 の prefill を含む平均） | 23.975 | 24.090 | −0.115（同じコード。ばらつき） |
| └ gap＝model.model の後〜次の model.model（ms/step） | 0.085 | 0.135 | **−0.050** |
| 　├ head（シード `_screen_graph` ＝ copy_ + replay／ベース `lm_head`） | 0.044 | 0.025 | |
| 　└ 残り（帳簿。ベースは CausalLM の外側処理と argmax も含む） | 0.042 | 0.109 | |
| prologue（decode 入口〜最初の model.model、ms/decode） | 0.155 | 0.041 | +0.114 |
| epilogue（最後の model.model 〜戻り、ms/decode。最後の head と `maxcnt.item()` の待ちを含む） | 0.430 | 0.168 | +0.262 |
| tail_sync（戻った後の synchronize の待ち、ms/decode） | 0.051 | 0.461 | −0.410 |
| prologue + epilogue + tail_sync | 0.635 | 0.670 | −0.035（トークンあたり −0.0005） |
| aten 演算数 / step（CPU プロファイラ） | 8233.2 | 8249.1 | −16（linear/mm/argmax/slice などがなくなり、copy_ が 1 増える） |
| Python GC（E2E 中） | 1 回あたり 0.2 回、≈0 ms | 0 回 | ≈0 |

単体ベンチ（per_step_ms、ms/step。cpu_enqueue / wall）：
- model_model：22.830 / 22.830（prefill 後に 64 ステップ。CPU 律速なので cpu ≒ wall。in-situ との約 1.1 ms の差は、in-situ が step 0 の prefill を平均に含むため）
- head_seed（`_screen_graph`）：0.013 / 0.305（参照とトークン一致を確認）。head_ref（`F.linear+argmax`）：0.026 / 0.589。lm_head モジュールの経路：0.035 / 0.591
- loop_bookkeeping：0.010 / 0.011
- GPU 時間はシードの head のほうが短い（0.305 vs 0.589 ms）。どちらも model.model の CPU 時間（約 23 ms）の陰に隠れる。

per_decode_ms：`_get_head` 0.022 ms（うち `_artifacts_dir()` のパス解決 0.018 ms）、`maxcnt.zero_` 0.005 ms、`maxcnt.item()`（GPU が空のときの往復）0.018 ms。

## シードとベースラインの差 ms/token の配分（このフル計測、+0.375 ms/token）
1. **E2E のばらつき（in-situ の構造差で説明できない残り）：約 +0.54 ms/token。** 上乗せの全部、それ以上を占める。シードの第 4 回 36.25 tok/s（1 回だけ約 −12%）が中央値を下げた。
   in-situ では同じプロセス・同じ時刻でシードのほうが 0.16 ms/token 速い。回ごとの比の中央値は 0.995。
2. `model.model` の in-situ 差：−0.115 ms/step。同じコードなので、これもノイズ（符号は実行ごとに変わる）。
3. head + 帳簿（gap）：**−0.050 ms/step**（シードが軽い）。シードは `model.model` を直接呼ぶので、CausalLM の外側処理（logits_to_keep のスライス、出力オブジェクトの組み立て）と lm_head/argmax の aten 演算が消える。
   代わりに増えるのは `h_static.copy_` 1 回と graph replay 1 回だけ。
4. decode ごとの固定費：prologue +0.114 ms/decode（`_get_head` 0.022、`maxcnt.zero_` 0.005、`_decode` の呼び出しなど）、epilogue +0.262 ms/decode（最後の `maxcnt.item()` が GPU の残りを待つ）。
   ただしベースラインは同じ待ちを計測側の synchronize（tail_sync）で払う。合計の差は **−0.035 ms/decode ≒ −0.0005 ms/token**（実質ゼロ）。

### 上乗せ要因の順位（シードが**足している**ものだけ。正のものを大きい順に）
1. epilogue の `maxcnt.item()` による待ち：+0.262 ms/decode。ただし tail_sync の −0.41 ms でほぼ相殺されるので、正味は約 0。
2. prologue（`_get_head` + `_artifacts_dir()` + `maxcnt.zero_` + `_decode` の呼び出し）：+0.114 ms/decode ≒ **+0.0018 ms/token（0.007%）**。
3. head の CPU（`h_static.copy_` + `g.replay()`）：+0.044 ms/step。ただしベースラインの lm_head + argmax + CausalLM 外側処理（約 0.09 ms/step）を取り除いているので、正味は −0.05 ms/step。

1 回目のフル計測（同日 16:29、同じスクリプトだが単体ベンチの測り方を直す前）では、E2E がシード 42.026 / ベース 41.369（ratio **1.016**、ms/token の差 −0.378）だった。
in-situ もシードが速い（step_total 24.097 vs 24.166、gap 0.083 vs 0.130）。単体ベンチ以外の項目は同じ傾向。
2 回のフル計測で E2E の比が 0.985 と 1.016 に分かれた。つまり、E2E の符号はノイズで決まる（1 回目のログはリポジトリに残していない。数値はこの段落に転記した分だけ）。

## タスク B への示唆
### 効かない候補（すでにゼロに近い。直しても E2E は測れるほど動かない）
- ステップごとのホスト同期の除去：**すでに 0**（1 decode で 1 回）。
- 最後の `maxcnt.item()` の除去：GPU が空なら 0.018 ms/decode。待ちは計測側の synchronize に移るだけで、正味 0。
- `_artifacts_dir()` / `_get_head` のキャッシュ（キーの計算を省く）：0.022 ms/decode ≒ 0.0003 ms/token（0.001%）。
- `maxcnt.zero_` を省く：0.005 ms/decode。
- head をさらに軽くする（グラフ化はすでに済み。copy_ + replay で 0.044 ms/step）：上限でも 0.044/24 ≒ **0.18%**。
- GC を止める：E2E 中の GC は 1 回あたり 0.2 回で、ほぼ 0 ms（T5 の `diag_ab_gc.log` でも 1.001 倍で不採用）。
- 帳簿（generated_ids への書き込み、current_ids の作成）：in-situ で 0.042 ms/step。ベースラインと共通の処理で、差は出ない。

### 効く可能性がある候補（見込みは上限としての見積もり。未測定）
- **`model.model` の CPU 起動コストを減らす**（1 ステップ約 23〜24 ms、98% 超）。例：デコードステップ全体の CUDA グラフ化（静的キャッシュが必要）、DeltaNet フォールバックの演算の融合・カーネル化、`aten::to/_to_copy`（約 2,000 回/5 ステップ。T5 `diag_sync.log`）の削減。
  `model.model` の CPU 時間を x% 減らすと、E2E はおよそ x × 0.98 % 上がる。GPU 側の実時間は CUPTI が使えず（WSL2）測れていない。そのため、グラフ化の上限（GPU 律速になる点）は **null（未測定）**。
  禁止事項（選別アルゴリズム・上界・余白・CAP・cuBLAS 一致・初期化時チェック）には触れない。`decode_greedy` のループ側の変更で済む。
- **計測のばらつきを下げる**（コード変更ではない）：同時に動く CPU 負荷（PID 1360071 の python3、CPU 74.5%）が残っている。この状態で「3 回の中央値がベースライン以上」を判定すると、head 側の改善（≤0.2%）はばらつき（±1〜2%、外れ値は −12%）に埋もれる。
  条件 6 を確実に満たすには、上の `model.model` 側の改善で数 % 以上を稼ぐ必要がある。

## 再計測（タスク B 向け）
```
PY=/home/smorce/agent-manager-projects/qwen-shinka-engine/task/qwen/.venv/bin/python
unset LM_HEAD_ARTIFACTS_DIR
$PY task/qwen/bigmoves/logs/T5fix/profile_step.py --seed task/qwen_bigmoves/initial.py \
    --baseline task/qwen/initial.py --out task/qwen/bigmoves/logs/T5fix/profile_after.json
```
- head の関数名を変えた場合：`--head-fn <名前>`（署名 `(d, weight, h)`、d は `_get_head(weight)`）と `--wrap-fn <カンマ区切り>` を指定する。
  見つからなければ head_seed の単体ベンチは null と理由が入る。in-situ の gap（model.model 以外の全部）は、関数名に関係なく取れる。
- `model.model` を呼ばない変種（グラフ化などで forward フックが 64 回発火しない）では、in-situ の数値は null になり、`insitu_ms.<seed|baseline>.error` に理由が入る（スクリプトは最後まで走る）。
- `--quick`（N=2、単体ベンチを縮小）は約 100 秒で終わる。
