# Qwen3.5-0.8B 投機的デコード Phase 0

## 実測と方式選択

初回はバッチ1・ドラフト深さ1の学習済み MTP を採用し、ターゲットは eager の `model.model` で検証する。未処理トークンと候補をまとめた幅2の forward を試し、BF16 の逐次経路との同値性を保証できない条件では逐次照合で確定する。速度は次フェーズで計測する。深さ2は、追加のドラフト計算と検証・復元のコストを含む比較対象に残す。

CUDA BF16、eval、inference_mode、TF32 無効、バッチ1で、固定リビジョン `2fc06364715b967f1860aea9cf38778875588b17` のホールドアウト4件を各64トークン生成した。トークン化は評価と同じ `tokenizer(text, return_tensors="pt")` で、チャットテンプレートを適用せず、MTP の基準列は EOS で打ち切らない greedy とした。基準列は評価と同じ引数の `model.generate` と256/256トークン一致した。環境、再実行コマンド、MTP 全15キーの shape と集計は [SPEC_SPIKE.json](SPEC_SPIKE.json)。

| プロンプト | 深さ1一致 / 位置 | 深さ2の第1一致 | 第2単独一致 | 連続受理 | 深さ2の共通分母 |
| --- | ---: | ---: | ---: | ---: | ---: |
| field-notes | 52 / 63 | 51 | 43 | 42 | 62 |
| warehouse-sql | 56 / 63 | 55 | 51 | 50 | 62 |
| route-reasoning | 59 / 63 | 58 | 52 | 51 | 62 |
| translation | 48 / 63 | 47 | 26 | 23 | 62 |
| 合計 | 215 / 252 | 211 | 172 | 166 | 248 |

深さ1は **85.32%**。一様なランダム top-1 の偶然率は `1/248320 ≈ 0.000004027` で、観測値は約21.2万倍。非有限 logits 行と語彙方向に一定の行は各0、異なる top-1 は155。深さ2では第1候補の成否によらず実際の第1候補を入力し、第2単独は `172/248 = 69.35%`、第1・第2とも一致した割合は `166/248 = 66.94%`。

境界での切り詰めを除くと、既に確定していた先頭トークンを除いた1検証サイクルの期待生成数は次のとおり。実測は逐次 greedy の各基準位置を母集団とするため、実際に投機デコードが訪れる位置での受理率や速度は後続計測で確かめる。

- 深さ1は `1 + 215/252 = 1.853175`。
- 深さ2は同じ248位置で `1 + 211/248 + 166/248 = 2.520161`。第2単独一致は連続受理の計算に加えない。

### MTP の入力と位置

Transformers 5.9.0 の `Qwen3_5ForCausalLM` は `mtp.*` をロード時の余剰キーとして無視する。実測では safetensors インデックスの指定シャードから15個すべてを厳密に照合してロードした。Qwen3.5 の RMSNorm（重みは `1 + weight`）、full-attention decoder layer（Q/K norm、部分 RoPE、ゲート、残差、MLP）を再利用した。入力は `pre_fc_norm_embedding(embed(x[t+1]))`、`pre_fc_norm_hidden(h[t])` の順で連結し、`fc → layers.0 → norm → lm_head` を通す。ターゲットの埋め込みと LM head は同じ BF16 Parameter で、MTP も同じ埋め込みと head を使う。[vLLM の Qwen3.5 MTP 実装](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5_mtp.py)

長さ `L` のプロンプトを0始まりで扱う。ターゲット prefill の最終 RMSNorm 後の `h[0:L-1]` と入力 ID の `x[1:L]` を組み合わせ、RoPE の位置を `1..L-1` として MTP を因果的に prefill する。最初の候補は `h[L-1]` とターゲットの greedy トークン `x[L]` を入力し、RoPE には埋め込んだトークンの位置 `L` を与える。MTP の KV 添字0は絶対位置1で、各 append の前後で履歴長を検査する。候補は、ターゲットが `x[L]` を消費した後の `x[L+1]` と照合する。以後も同じ位置規則を使い、ターゲットと MTP は独立したキャッシュをプロンプトごとに初期化する。

深さ2は、第1候補の最終 norm 後の MTP hidden と、第1候補自身の埋め込みから、同じ MTP 層で第2候補を出す。枝の追加は、その直前の K/V 参照を `finally` で復元して除去した。次の基準位置ではターゲット自身が出した hidden とトークンを使う。

## eager の検証サイクル

状態の境界は、ターゲットが確定 prefix のうち `L` トークンを消費済みで、直後の確定トークン `p` だけが未入力、という形に統一する。prefill 直後は `p = argmax(lm_head(h[L-1]))`。出力履歴に `p` を追加するのは確定時の1回だけとする。

1. ターゲットと MTP の開始状態を保存する。MTP で `[d1, …, dk]` を用意する。初回は通常 `k = 1`。
2. 既存の eager `model.model(input_ids=[p, d1, …, dk], past_key_values=cache, use_cache=True)` を1回呼ぶ。入力テンソルは `[1,k+1]`。既存キャッシュに続く `position_ids=[L,…,L+k]` と因果マスクを適用する。出力位置 `i-1` の hidden を参照と同じ BF16 1行の `lm_head` と `argmax` で採点し、`d_i` と比較する。同値性が未保証の構成では後述の逐次照合を使う。
3. 一致した最長の連続 prefix だけを受理する。最初の不一致が `d_i` なら出力位置 `i-1` の argmax を訂正トークンとする。全候補を受理した場合は出力位置 `k` から追加トークンを選ぶ。訂正または追加トークンを出力に追加し、次サイクルの唯一の未入力トークンにする。
4. 受理ゼロなら開始状態に戻して `p` だけを入力済みにする。部分拒否なら開始状態に戻し、`p` と受理済みドラフトだけを1トークンずつ再生する。全受理で逐次同等のキャッシュと hidden を保証できる場合は試行状態を使用する。逐次照合を使った場合はその照合がすでに再生を兼ねるので、受理ゼロ・部分拒否・全受理のいずれでも照合後の状態を使う。
5. MTP の基準履歴は、確定ターゲットの hidden と実際の入力トークンの組で進める。たとえば `d1` の受理後は、ターゲットが `p` を消費して得た `h[L]` と `d1` の組を絶対位置 `L+1` に入れる。再帰ドラフトで作った仮の hidden/KV は基準履歴へ移さない。

既に出力した `p` を含めず、残枠を `R = min(残り生成枠, コンテキスト上限 - (L+1))` とする。`p` が EOS、または `R <= 0` なら新規出力せずに終了する。残枠1では `k=0` として `p` のみ検証し、追加または訂正に1枠を使う。一般に1枠を訂正または追加に残し、生成枠とコンテキスト枠の両方に合わせて幅を縮める。固定側の上限は8192、eager 側はモデル設定の262144および呼び出し側の制約に従う。確定トークンが EOS に達した時点で終了し、受理した候補が EOS なら後続候補や追加の出力を捨てる。EOS を含むブロックで後続まで更新した場合は EOS より先の状態をコミットしない。EOS 後の固定幅の ID は既存 API と同じ EOS 埋めとし、ログイット返却モードは同値性を確認するまで既存 eager 経路を使う。

## 実装上の状態と rollback

0始まりの Gated DeltaNet 層は `0,1,2,4,5,6,8,9,10,12,13,14,16,17,18,20,21,22`。full attention 層は `3,7,11,15,19,23`。固定側は [initial.py](initial.py) の `_StaticDecoder`、eager 側はインストール済み Transformers 5.9.0 の `modeling_qwen3_5.py` と `cache_utils.py` に従う。B=1、合成入力16トークンの eager prefill と `_StaticDecoder.ensure_capacity(64)` の実インスタンスでも全層と共有ビューを照合した。設定の `mamba_ssm_dtype` は float32 だが、実装の `LinearAttentionLayer` は conv から得た dtype で両状態を確保するため、実キャッシュは BF16。

| 種別 | 状態と実測形状・型 | 更新箇所と復元 |
| --- | --- | --- |
| 履歴依存 | Gated DeltaNet 18層の eager `conv_states` / 固定 `conv` は `[1,6144,4]` BF16。eager `recurrent_states` / 固定 `recurrent` は `[1,16,128,128]` BF16 | eager の1トークン `causal_conv1d_update` は conv をインプレース更新し、幅2以上では cached conv を前置して `update_conv_state` が更新。再帰は幅1の recurrent と幅2以上の chunk の末尾状態を `update_recurrent_state` が `copy_`。固定 `_gated_delta` も conv をインプレース更新し recurrent を `copy_`。試行前は両方を全18層で clone し、元テンソルへ `copy_` で復元する。KV の切り詰めでこの状態は復元できない。 |
| 履歴依存 | eager full-attention 6層の `keys`・`values` は各 `[1,2,L,256]` BF16 | `DynamicLayer.update` は `torch.cat(dim=-2)` で参照を置換する。旧参照と旧長を保持して復元するか、初期化済み層を旧長へ個別に crop する。既定の `get_seq_length()` は最初の full-attention 層3を参照するので全6層でも復元長を照合する。 |
| 履歴依存 | 固定 full-attention 6層の `keys`・`values` は各 `[1,2,8192,256]` FP32 | `stage_prefill` が先頭区間をコピーし、`_attention` が `index_copy_` で試行位置を更新する。既存の有効区間を上書きする場合は重なる範囲を退避する。追記だけなら logical KV length を復元し、拒否区間をマスクで不可視にする。位置を再利用するときはマスクから見える前にその行を上書きする。 |
| 履歴依存 | eager の初期化情報 | full attention の `is_initialized`、線形層の `is_conv_states_initialized`、`is_recurrent_states_initialized`、`has_previous_state` を保存する。初回確保を試行対象に含む場合は状態の有無・旧参照と `dtype/device`、conv の `max_batch_size/conv_kernel_size` も復元する。初回実装の試行は prefill 後に限る。 |
| 履歴依存 | MTP 専用 dynamic `keys/values` 各 `[1,2,M,256]` BF16、有効長 `M`、初期化状態 | MTP full attention の `cache.update` が絶対位置1以降のペアを追記する。試行前に有効長と旧参照を保存して復元し、確定したペアだけを再追加する。 |
| 位置・継続 | eager の `position_ids` はテキスト `[1,W]` int64 から text/temporal/height/width の4行に展開される。固定側の `pos_buf [1]` int64 は次の入力位置で論理 KV 長に等しい | eager は復元長から次の位置と因果マスクを再生成する。明示位置・マスクを使う場合はその起点と有効範囲も保持する。固定 `step` は位置を1進めるので、元の `pos_buf` と logical KV length に戻す。純テキストでは RoPE の3軸に同じ絶対位置を渡す。RoPE 設定は theta 10000000、partial factor 0.25、interleaved の section `[11,11,10]`。 |
| 位置・継続 | `hidden_buf` と `head.hidden` は各 `[1,1024]` BF16 | `stage_prefill` / `step` は `hidden_buf` を更新し、eager の `_record_tokens` / `head.one` は `head.hidden` を更新する。次の MTP に使うターゲット最終 norm 後 hidden を保存し、後続再生が読む固定バッファには `copy_` で戻す。 |
| 位置・継続 | `head.output [1]` int64 と共有ビュー `token_input [1,1]` int64、eager の `current`、`cache`、`finished/done` と出力数 | `_pick` が出力を更新し次回 `step` が同じメモリを入力として読む。pending の値を clone し、復元は `head.output.copy_` で行ってビューを維持する。eager は `current` が共有ビューの場合も値を退避し、キャッシュ参照と停止状態を戻す。 |
| 出力履歴 | `cursor [1]` int64、`overflow [1]` int32、`history [capacity]` int64 と有効範囲 | `_reset` が cursor/overflow を初期化。`_pick` が history に追記して cursor を進め、overflow を候補数の累積最大として更新する。有効長とカウンタを保存し、試行が有効な履歴を上書きする場合だけ重複区間を退避する。拒否した尾部は公開せず、再利用時に上書きする。固定 decoder の history と head 単体の記録 history は別の割り当て。 |
| グラフ・固定データ | モデル重み、`_HEADS` / `_qwen_backbone_static`、`graph` / `token_graph` / `record_graph` とその参照先、固定 `arange_buf [8192]` int64、`cos/sin` 各 `[1,8192,64]` BF16、減衰係数、screening の係数 | ストリーム・デバイス・モデルに結び付けて再利用する。固定アドレスはスナップショットのテンソルと交換しない。必要な容量とグラフは試行の外で確保し、元の確定状態を stage してから利用する。 |
| 作業領域 | attention mask、層内一時テンソル、screening の `norm, upper, lower_max, threshold, indices, count, gathered, scores` | 各呼び出しで書き直す。`indices` は有効件数 `count` の外を参照しない。再利用時も値の復元は不要。 |

試行前に、ターゲットと MTP の状態、現在位置、pending、hidden、出力カーソル、有効な履歴長、overflow を同じストリーム順序で保存する。出力と停止フラグはコミットまで公開しない。試行または採点に失敗した場合は、CUDA ストリームが健全であれば途中まで変わった全状態を復元し、既知の prefix から eager で続行する。CUDA コンテキストが使用不能なら壊れたキャッシュを再利用せず失敗を伝える。検証付きの復元・再生中も、訂正トークンを出力した時点ではターゲットへ入力せず、次サイクルの先頭で1回だけ消費する。

## greedy の厳密性と BF16

帰納法の初期条件は、同じプロンプトの prefill と、その末尾 hidden から参照ターゲットが選んだ未入力トークン `p`。あるサイクルまで確定列が参照と一致していると仮定する。候補 `d_i` は、それ以前の候補がすべて受理されたときだけ、同じ確定 prefix を条件とする参照ターゲット自身の argmax と比較する。一致すればそのトークンまで帰納仮定を伸ばせる。不一致なら参照の訂正トークン、全受理なら最後の prefix に対する参照の追加トークンを確定する。各サイクルの終了時に参照と同じ prefix の継続状態を保存することが次サイクルの前提となる。

因果マスクが保証するのは未来トークンからの独立性。幅の違いによる BF16 丸めの同一性には、Gated DeltaNet の chunk/recurrent 経路、畳み込み、投影 GEMM と GEMV、SDPA の実装選択、およびキャッシュの型変換が関わる。比較は各行を参照と同じ shape の `lm_head` で採点し、同点時は `argmax` が返す最小 ID とする。差が小さい場合も、根拠のある誤差上界なしに logit margin から同値と判定しない。

補助検査では同じ4件の greedy 列から隣接する生成トークンを順に取り、各63位置で幅2の eager forward と、試行前のキャッシュに戻した後の単トークン forward 2回とを比較した。第1行と第2行をそれぞれ参照と同じ1行 `lm_head` で採点すると、argmax の不一致は各1/252で、いずれも field-notes で発生した。第1行の hidden は252/252、両入力消費後の再帰状態は252/252で少なくとも1要素が逐次側と異なった。この環境では幅2の結果を直接確定する条件を満たさない。

初回の安全な経路では、幅2 forward で暫定の照合結果を得た後、開始状態を復元し、単トークン eager で正解判定とコミットを行う。深さ1では、まず `p` の forward で `d1` と比較し、不一致なら訂正を pending にする。一致なら `d1` の forward で追加を求め、その状態を保持する。この経路は逐次照合を伴うため、測定した受理率だけから高速化は見込めない。

後続の有効化条件は、対象経路・幅の単トークン参照に対する token match **100%**、受理・拒否後の次トークンとキャッシュの継続同値、状態復元の試験成功。ホールドアウト全件、短い prompt、長い context、受理ゼロ・部分・全受理、EOS と各上限、同点・小 margin、繰り返し呼び出しを試験する。有限集合での100%に加え、適用範囲で同じ演算・丸めとキャッシュ値を保つ実装、または正しさを判定できる検証手段が揃ったところから逐次照合を省く。

## 後続フェーズの CUDA Graph 統合

固定アドレスに、幅2の入力 `[1,2]` int64、候補と各位置の採点結果、`pos_buf`、デバイス上の logical KV length と受理長、キャッシュの退避領域を置く。幅2だけを capture し、終了直前などの幅1は既存の1ステップ graph に渡す。試行位置ごとに `pos_buf + arange(width)` を RoPE に使い、固定 KV の未記入領域と各クエリの未来をマスクする。グラフを記録するテンソルは `copy_` で更新する。容量変更による再 capture は試行外で行う。

ブロック終了時に受理長ごとの状態をコミットできる構成なら、デバイス上の受理長に従って選び、拒否した KV を有効長で隠す。中間の conv/recurrent が逐次同値で得られない構成では、試行前の状態へ復元して `p` と受理済みドラフトだけを既存の1ステップ graph で再生する。既存の graph は head による pending の上書きと history 追記を含むので、再生入力を固定バッファへ明示的に設定し、検証用出力の領域と確定履歴を分ける。screening の overflow では元の確定状態からフル語彙の逐次採点に戻る。固定 SDPA と eager の数値差も有効化試験に含め、基準を通過した構成でサイクル時間、復元・再生、同期、ピーク VRAM、実効 tok/s を比較する。
