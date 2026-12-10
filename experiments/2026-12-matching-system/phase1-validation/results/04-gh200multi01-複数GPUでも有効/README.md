# gh200multi01：Phase 1B：複数GPU・均等割当

係数: 独立校正・固定係数

GH200 / Llama-3.1-8B-Instruct / BF16 / TP1。等長・同時到着、prefix cache・CPU swapなし。ケース固有の条件は下表・各README参照。
計画 36、分析可能 36、clean 36、分析不可 0。

## 条件範囲
| 項目 | 値 |
|---|---|
| pp | 1, 2 |
| gpu_count | 2, 4, 8 |
| instance_count | 1, 2, 4, 8 |
| batch_tokens | 4096 |
| input_tokens | 1024 |
| output_tokens | 64 |
| concurrency | 12, 16, 24, 32, 4, 48, 8 |
| effective_k | 113024, 123904, 3264, 8704 |
| category | balanced |

alpha=0.02032981640625、gamma={'1': 5.651123858713064, '2': 5.676767775784311} (ms/token)

![ケース平均の予測精度](report_accuracy.png)

## Cleanケースの精度
| PP | n | MAE (ms) | RMSE (ms) | Bias (ms) | R² |
|---|---:|---:|---:|---:|---:|
| 1 | 18 | 5.779 | 7.822 | -2.464 | 0.9909 |
| 2 | 18 | 4.888 | 5.805 | -4.888 | 0.9025 |

## ケース別条件・結果
| ケース | PP | C | Sim (ms) | Pred (ms) | Bias (ms) | 状態 |
|---|---:|---:|---:|---:|---:|---|
| [g2_m3_c4_pp1](g2_m3_c4_pp1/README.md) | 1 | 4 | 41.462 | 41.635 | +0.173 | clean |
| [g2_m3_c4_pp2](g2_m3_c4_pp2/README.md) | 2 | 4 | 84.418 | 83.271 | -1.147 | clean |
| [g2_m3_c8_pp1](g2_m3_c8_pp1/README.md) | 1 | 8 | 158.343 | 172.276 | +13.933 | clean |
| [g2_m3_c8_pp2](g2_m3_c8_pp2/README.md) | 2 | 8 | 105.986 | 104.089 | -1.897 | clean |
| [g2_m3_c12_pp1](g2_m3_c12_pp1/README.md) | 1 | 12 | 273.469 | 275.160 | +1.691 | clean |
| [g2_m3_c12_pp2](g2_m3_c12_pp2/README.md) | 2 | 12 | 128.077 | 124.906 | -3.171 | clean |
| [g2_m8_c4_pp1](g2_m8_c4_pp1/README.md) | 1 | 4 | 41.462 | 41.635 | +0.173 | clean |
| [g2_m8_c4_pp2](g2_m8_c4_pp2/README.md) | 2 | 4 | 84.418 | 83.271 | -1.147 | clean |
| [g2_m8_c8_pp1](g2_m8_c8_pp1/README.md) | 1 | 8 | 84.215 | 83.271 | -0.944 | clean |
| [g2_m8_c8_pp2](g2_m8_c8_pp2/README.md) | 2 | 8 | 105.986 | 104.089 | -1.897 | clean |
| [g2_m8_c12_pp1](g2_m8_c12_pp1/README.md) | 1 | 12 | 98.791 | 97.149 | -1.641 | clean |
| [g2_m8_c12_pp2](g2_m8_c12_pp2/README.md) | 2 | 12 | 128.077 | 124.906 | -3.171 | clean |
| [g4_m3_c8_pp1](g4_m3_c8_pp1/README.md) | 1 | 8 | 43.234 | 41.635 | -1.598 | clean |
| [g4_m3_c8_pp2](g4_m3_c8_pp2/README.md) | 2 | 8 | 86.188 | 83.271 | -2.917 | clean |
| [g4_m3_c16_pp1](g4_m3_c16_pp1/README.md) | 1 | 16 | 161.803 | 172.276 | +10.473 | clean |
| [g4_m3_c16_pp2](g4_m3_c16_pp2/README.md) | 2 | 16 | 107.756 | 104.089 | -3.667 | clean |
| [g4_m3_c24_pp1](g4_m3_c24_pp1/README.md) | 1 | 24 | 278.618 | 275.160 | -3.458 | clean |
| [g4_m3_c24_pp2](g4_m3_c24_pp2/README.md) | 2 | 24 | 130.571 | 124.906 | -5.664 | clean |
| [g4_m8_c8_pp1](g4_m8_c8_pp1/README.md) | 1 | 8 | 43.234 | 41.635 | -1.598 | clean |
| [g4_m8_c8_pp2](g4_m8_c8_pp2/README.md) | 2 | 8 | 86.188 | 83.271 | -2.917 | clean |
| [g4_m8_c16_pp1](g4_m8_c16_pp1/README.md) | 1 | 16 | 87.755 | 83.271 | -4.484 | clean |
| [g4_m8_c16_pp2](g4_m8_c16_pp2/README.md) | 2 | 16 | 107.756 | 104.089 | -3.667 | clean |
| [g4_m8_c24_pp1](g4_m8_c24_pp1/README.md) | 1 | 24 | 104.103 | 97.149 | -6.953 | clean |
| [g4_m8_c24_pp2](g4_m8_c24_pp2/README.md) | 2 | 24 | 130.571 | 124.906 | -5.664 | clean |
| [g8_m3_c16_pp1](g8_m3_c16_pp1/README.md) | 1 | 16 | 46.776 | 41.635 | -5.141 | clean |
| [g8_m3_c16_pp2](g8_m3_c16_pp2/README.md) | 2 | 16 | 89.728 | 83.271 | -6.457 | clean |
| [g8_m3_c32_pp1](g8_m3_c32_pp1/README.md) | 1 | 32 | 168.886 | 172.276 | +3.390 | clean |
| [g8_m3_c32_pp2](g8_m3_c32_pp2/README.md) | 2 | 32 | 111.300 | 104.089 | -7.211 | clean |
| [g8_m3_c48_pp1](g8_m3_c48_pp1/README.md) | 1 | 48 | 289.241 | 275.160 | -14.082 | clean |
| [g8_m3_c48_pp2](g8_m3_c48_pp2/README.md) | 2 | 48 | 136.764 | 124.906 | -11.857 | clean |
| [g8_m8_c16_pp1](g8_m8_c16_pp1/README.md) | 1 | 16 | 46.776 | 41.635 | -5.141 | clean |
| [g8_m8_c16_pp2](g8_m8_c16_pp2/README.md) | 2 | 16 | 89.728 | 83.271 | -6.457 | clean |
| [g8_m8_c32_pp1](g8_m8_c32_pp1/README.md) | 1 | 32 | 94.835 | 83.271 | -11.564 | clean |
| [g8_m8_c32_pp2](g8_m8_c32_pp2/README.md) | 2 | 32 | 111.300 | 104.089 | -7.211 | clean |
| [g8_m8_c48_pp1](g8_m8_c48_pp1/README.md) | 1 | 48 | 114.727 | 97.149 | -17.577 | clean |
| [g8_m8_c48_pp2](g8_m8_c48_pp2/README.md) | 2 | 48 | 136.764 | 124.906 | -11.857 | clean |

## PP選択
一致 18/18、平均regret 0.000 ms。
![PP選択](report_pp_selection.png)
