# T2 対照・VPO 実行と合否集計

**実験判定は着手前 STOP。凍結条件 (i)〜(iii) はすべて FAIL。**

作業ブランチ `swarm/e8049437/T2` の起点は、T1 取り込み済みの `main` と同じ `e7568e7c6094313f0ac1769ec200ecb307f74ab2`。コミット済み校正結果の `decision` は `STOP`。CodeRankEmbed による校正用差分19件の全171組について、保存済みのコサイン類似度が `0.9802286171348794`〜`1.0` で、全組が閾値 `0.7880` を超えていることを確認した。着手には `PROCEED` が必要なため、control と VPO はともに未実行。 [校正結果](vpo_calibration.json) [T1 の停止記録](../../FOLLOWUP.md#vpo-calibration-stop)

## 入力と実行証跡

- [初期プログラム](initial.py) の SHA-256 は、作業コピーと起点コミットの双方で `066901c854fffbb92d53aaac1f7141065cd603a1a416d3fcdcdc17274fd4c6a3`。
- T1 は校正で停止したため、予定の `task/qwen/run_vpo.sh` は起点コミットにも作業コピーにも存在しない。両モードの入力参照先と、実行時に読み込まれる Shinka の由来は未確認。 [T1 の停止記録](../../FOLLOWUP.md#vpo-calibration-stop)
- 予定していた呼び出しは `bash task/qwen/run_vpo.sh control 10`、続いて `bash task/qwen/run_vpo.sh vpo 10`。Shinka の世代設定値は `10`、呼び出し側の制限は各回とも3585秒で TERM、さらに15秒で KILL。どちらも起動していないため、予定結果先 `results/vpo_control/` と `results/vpo_trial/` は未生成で、呼び出し側終了コード、`EXIT`、ログ、`programs.sqlite`、評価結果、メタデータ、適用済み差分、埋め込みキャッシュは存在しない。
- ペア再計算の予定先・設定は `http://localhost:18080/v1/embeddings`、`nomic-ai/CodeRankEmbed`、校正時のリビジョン `3c4b60807d71f79b43f3c4363786d9493691f8b1`。採用個体の実行証跡が未生成のため、個体 ID、差分パス、ペアの値、実行時メタデータとキャッシュの照合結果はいずれも取得できていない。 [校正設定](vpo_calibration.json)

## 実測の集計

| 項目 | control | VPO |
| --- | --- | --- |
| 実評価済み変異数 | 未測定 | 未測定 |
| 精度ゲート通過数（多様性拒否を含む） | 未測定 | 未測定 |
| 多様性拒否数 | 未測定 | 未測定 |
| 採用数 | 未測定 | 未測定 |
| 初期個体込みの最良スコア・個体 ID | N/A | N/A |
| 採用変異のみの最良スコア・個体 ID | N/A | N/A |
| 再計算できた順不同ペア数 | 0組 | 0組 |
| 再計算したコサイン類似度の平均 | N/A | N/A |

両モード共通の集計定義では、generation 0 の初期個体、島コピー、未評価の提案失敗行を変異数から除外し、実評価で正解かつ多様性拒否がない変異を採用とする。上表の0組は取得済みのペア数を示す。

## 凍結条件の判定

| 条件 | 判定 | 理由・相対証跡パス |
| --- | --- | --- |
| (i) VPO の採用全件で実行時の `max`、`nearest`、`prior_count` が再計算と対応し、全ペアが未丸め値で厳密に `0.7880` 未満 | FAIL | 校正 STOP により VPO は未実行。予定先 `results/vpo_trial/` は未生成で、実行時の各値と全ペアの再計算を確認できない。初回は `prior_count=0`、`max=-1.0`、`nearest=null` が規約値であり、実測値はない。 [校正結果](vpo_calibration.json) |
| (ii) VPO で精度ゲート通過かつ採用済みの変異が2件以上 | FAIL | 予定先 `results/vpo_trial/` は未生成で、採用済み変異を確認できない。 [校正結果](vpo_calibration.json) |
| (iii) 両実行の完了と記録された `EXIT=0` | FAIL | `results/vpo_control/EXIT` と `results/vpo_trial/EXIT` は、両モード未実行のため未生成。 [T1 の停止記録](../../FOLLOWUP.md#vpo-calibration-stop) |

**報告書の機械検証は PASS。** 作業コピーで `test -s task/qwen/notes_vpo.md` を実行し、終了コード0を確認した。
