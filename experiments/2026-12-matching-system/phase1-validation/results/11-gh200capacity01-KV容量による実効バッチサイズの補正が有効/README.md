# Step11: KV容量によるPrefill補正

既存観測データのみ使用。新規シミュレーション・再fitなし。
M < H かつ C > M のとき、容量波ごとのPrefill件数 min(M,C-wave*M) を使用。弱・強Queueingはv1のまま。容量波の厳密な時刻モデルではない。
Step10は仮説形成データ、heldoutは追加の既存条件（完全な新規未観測検証ではない）。分割ログがないケースは不明。順位MAEは分布比較。

![Comparison](report_capacity.png)

| Source | PP | Affected clean n | Prefill MAE v1 | Candidate | TTFT MAE v1 | Candidate |
|---|---|---:|---:|---:|---:|---:|
| gh200ideal01 | 1 | 2 | 42.695 | 1.059 | 27.583 | 14.052 |
| gh200ideal01 | 2 | 2 | 41.698 | 0.063 | 26.221 | 15.414 |
| gh200held01 | 1 | 6 | 38.855 | 2.048 | 27.489 | 19.545 |
| gh200held01 | 2 | 6 | 37.416 | 3.487 | 24.394 | 24.705 |

Completed 52/52
Nonclean: []
Failures: []
