# smoke02：実機係数の探索評価・GH200校正後の再比較

係数: GH200校正後（探索データ、独立評価ではない）

GH200 / Llama-3.1-8B-Instruct / BF16 / TP1。等長・同時到着、prefix cache・CPU swapなし。ケース固有の条件は下表・各README参照。
計画 8、分析可能 8、clean 8、分析不可 0。

## 条件範囲
| 項目 | 値 |
|---|---|
| pp | 1, 2 |
| batch_tokens | 4096 |
| input_tokens | 1024 |
| output_tokens | 64 |
| concurrency | 1, 3, 5 |
| effective_k | 2176, 8704 |
| category | both, none, strong, weak |

alpha=0.02032981640625、gamma={'1': 5.651123858713064, '2': 5.676767775784311} (ms/token)

![ケース平均の予測精度](report_accuracy.png)

## Cleanケースの精度
| PP | n | MAE (ms) | RMSE (ms) | Bias (ms) | R² |
|---|---:|---:|---:|---:|---:|
| 1 | 4 | 12.064 | 17.092 | +12.064 | 0.9800 |
| 2 | 4 | 11.138 | 13.473 | +7.158 | 0.9878 |

## ケース別条件・結果
| ケース | PP | C | Sim (ms) | Pred (ms) | Bias (ms) | 状態 |
|---|---:|---:|---:|---:|---:|---|
| [pp1_none](pp1_none/README.md) | 1 | 1 | 20.764 | 20.818 | +0.054 | clean |
| [pp1_weak](pp1_weak/README.md) | 1 | 5 | 86.676 | 87.434 | +0.758 | clean |
| [pp1_strong](pp1_strong/README.md) | 1 | 3 | 162.015 | 181.127 | +19.111 | clean |
| [pp1_both](pp1_both/README.md) | 1 | 5 | 343.918 | 372.251 | +28.333 | clean |
| [pp2_none](pp2_none/README.md) | 2 | 1 | 21.272 | 20.818 | -0.454 | clean |
| [pp2_weak](pp2_weak/README.md) | 2 | 5 | 86.613 | 79.107 | -7.506 | clean |
| [pp2_strong](pp2_strong/README.md) | 2 | 3 | 163.621 | 181.665 | +18.044 | clean |
| [pp2_both](pp2_both/README.md) | 2 | 5 | 346.670 | 365.216 | +18.547 | clean |

## 実機係数のままの精度
![校正前](report_original_accuracy.png)
