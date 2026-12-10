# gh200comp01：成分別対照実験（KV容量のみ変更）

係数: 独立校正・固定係数

GH200 / Llama-3.1-8B-Instruct / BF16 / TP1。等長・同時到着、prefix cache・CPU swapなし。ケース固有の条件は下表・各README参照。
計画 40、分析可能 40、clean 40、分析不可 0。

## 条件範囲
| 項目 | 値 |
|---|---|
| pp | 1, 2 |
| batch_tokens | 4096 |
| input_tokens | 1024 |
| output_tokens | 64 |
| concurrency | 12, 18, 2, 24, 36, 4, 6, 8 |
| effective_k | 113024, 123904, 13056, 19584, 3264, 4352, 6528, 8704 |
| category | reference, target |

alpha=0.02032981640625、gamma={'1': 5.651123858713064, '2': 5.676767775784311} (ms/token)

![ケース平均の予測精度](report_accuracy.png)

## Cleanケースの精度
| PP | n | MAE (ms) | RMSE (ms) | Bias (ms) | R² |
|---|---:|---:|---:|---:|---:|
| 1 | 20 | 5.422 | 8.323 | +1.136 | 0.9989 |
| 2 | 20 | 9.190 | 12.979 | -9.190 | 0.9656 |

## ケース別条件・結果
| ケース | PP | C | Sim (ms) | Pred (ms) | Bias (ms) | 状態 |
|---|---:|---:|---:|---:|---:|---|
| [p1_c2_k3264_target](p1_c2_k3264_target/README.md) | 1 | 2 | 40.576 | 41.635 | +1.059 | clean |
| [p1_c2_k3264_reference](p1_c2_k3264_reference/README.md) | 1 | 2 | 40.576 | 41.635 | +1.059 | clean |
| [p1_c2_k8704_target](p1_c2_k8704_target/README.md) | 1 | 2 | 40.576 | 41.635 | +1.059 | clean |
| [p1_c2_k8704_reference](p1_c2_k8704_reference/README.md) | 1 | 2 | 40.576 | 41.635 | +1.059 | clean |
| [p1_c4_k3264_target](p1_c4_k3264_target/README.md) | 1 | 4 | 156.490 | 172.276 | +15.787 | clean |
| [p1_c4_k3264_reference](p1_c4_k3264_reference/README.md) | 1 | 4 | 82.444 | 83.271 | +0.826 | clean |
| [p1_c4_k8704_target](p1_c4_k8704_target/README.md) | 1 | 4 | 82.444 | 83.271 | +0.826 | clean |
| [p1_c4_k8704_reference](p1_c4_k8704_reference/README.md) | 1 | 4 | 82.444 | 83.271 | +0.826 | clean |
| [p1_c6_k3264_target](p1_c6_k3264_target/README.md) | 1 | 6 | 270.648 | 275.160 | +4.512 | clean |
| [p1_c6_k3264_reference](p1_c6_k3264_reference/README.md) | 1 | 6 | 96.135 | 97.149 | +1.015 | clean |
| [p1_c6_k8704_target](p1_c6_k8704_target/README.md) | 1 | 6 | 96.135 | 97.149 | +1.015 | clean |
| [p1_c6_k8704_reference](p1_c6_k8704_reference/README.md) | 1 | 6 | 96.135 | 97.149 | +1.015 | clean |
| [p1_c12_k3264_target](p1_c12_k3264_target/README.md) | 1 | 12 | 684.144 | 700.573 | +16.429 | clean |
| [p1_c12_k3264_reference](p1_c12_k3264_reference/README.md) | 1 | 12 | 173.793 | 166.542 | -7.251 | clean |
| [p1_c12_k8704_target](p1_c12_k8704_target/README.md) | 1 | 12 | 285.470 | 285.215 | -0.254 | clean |
| [p1_c12_k8704_reference](p1_c12_k8704_reference/README.md) | 1 | 12 | 173.793 | 166.542 | -7.251 | clean |
| [p1_c18_k3264_target](p1_c18_k3264_target/README.md) | 1 | 18 | 1097.641 | 1116.734 | +19.093 | clean |
| [p1_c18_k3264_reference](p1_c18_k3264_reference/README.md) | 1 | 18 | 240.199 | 226.682 | -13.517 | clean |
| [p1_c18_k8704_target](p1_c18_k8704_target/README.md) | 1 | 18 | 465.091 | 464.029 | -1.062 | clean |
| [p1_c18_k8704_reference](p1_c18_k8704_reference/README.md) | 1 | 18 | 240.199 | 226.682 | -13.517 | clean |
| [p2_c4_k113024_target](p2_c4_k113024_target/README.md) | 2 | 4 | 84.418 | 83.271 | -1.147 | clean |
| [p2_c4_k113024_reference](p2_c4_k113024_reference/README.md) | 2 | 4 | 84.418 | 83.271 | -1.147 | clean |
| [p2_c4_k123904_target](p2_c4_k123904_target/README.md) | 2 | 4 | 84.418 | 83.271 | -1.147 | clean |
| [p2_c4_k123904_reference](p2_c4_k123904_reference/README.md) | 2 | 4 | 84.418 | 83.271 | -1.147 | clean |
| [p2_c8_k113024_target](p2_c8_k113024_target/README.md) | 2 | 8 | 105.986 | 104.089 | -1.897 | clean |
| [p2_c8_k113024_reference](p2_c8_k113024_reference/README.md) | 2 | 8 | 105.986 | 104.089 | -1.897 | clean |
| [p2_c8_k123904_target](p2_c8_k123904_target/README.md) | 2 | 8 | 105.986 | 104.089 | -1.897 | clean |
| [p2_c8_k123904_reference](p2_c8_k123904_reference/README.md) | 2 | 8 | 105.986 | 104.089 | -1.897 | clean |
| [p2_c12_k113024_target](p2_c12_k113024_target/README.md) | 2 | 12 | 128.077 | 124.906 | -3.171 | clean |
| [p2_c12_k113024_reference](p2_c12_k113024_reference/README.md) | 2 | 12 | 128.077 | 124.906 | -3.171 | clean |
| [p2_c12_k123904_target](p2_c12_k123904_target/README.md) | 2 | 12 | 128.077 | 124.906 | -3.171 | clean |
| [p2_c12_k123904_reference](p2_c12_k123904_reference/README.md) | 2 | 12 | 128.077 | 124.906 | -3.171 | clean |
| [p2_c24_k113024_target](p2_c24_k113024_target/README.md) | 2 | 24 | 202.879 | 187.360 | -15.520 | clean |
| [p2_c24_k113024_reference](p2_c24_k113024_reference/README.md) | 2 | 24 | 202.879 | 187.360 | -15.520 | clean |
| [p2_c24_k123904_target](p2_c24_k123904_target/README.md) | 2 | 24 | 202.879 | 187.360 | -15.520 | clean |
| [p2_c24_k123904_reference](p2_c24_k123904_reference/README.md) | 2 | 24 | 202.879 | 187.360 | -15.520 | clean |
| [p2_c36_k113024_target](p2_c36_k113024_target/README.md) | 2 | 36 | 274.029 | 249.813 | -24.216 | clean |
| [p2_c36_k113024_reference](p2_c36_k113024_reference/README.md) | 2 | 36 | 274.029 | 249.813 | -24.216 | clean |
| [p2_c36_k123904_target](p2_c36_k123904_target/README.md) | 2 | 36 | 274.029 | 249.813 | -24.216 | clean |
| [p2_c36_k123904_reference](p2_c36_k123904_reference/README.md) | 2 | 36 | 274.029 | 249.813 | -24.216 | clean |

## 成分別対照実験
![成分別精度](report_components.png)
Weak=十分なKV容量での観測Queue、Strong=KV制約によるQueue増分（直接測定ではない）。
