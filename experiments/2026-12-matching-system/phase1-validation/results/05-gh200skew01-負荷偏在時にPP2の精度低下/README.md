# gh200skew01：Phase 1C：複数GPU・負荷偏在

係数: 独立校正・固定係数

GH200 / Llama-3.1-8B-Instruct / BF16 / TP1。等長・同時到着、prefix cache・CPU swapなし。ケース固有の条件は下表・各README参照。
計画 12、分析可能 12、clean 12、分析不可 0。

## 条件範囲
| 項目 | 値 |
|---|---|
| pp | 1, 2 |
| gpu_count | 8 |
| instance_count | 4, 8 |
| batch_tokens | 4096 |
| input_tokens | 1024 |
| output_tokens | 64 |
| concurrency | 48 |
| effective_k | 113024, 123904, 3264, 8704 |
| category | moderate, strong, uniform |

alpha=0.02032981640625、gamma={'1': 5.651123858713064, '2': 5.676767775784311} (ms/token)

![ケース平均の予測精度](report_accuracy.png)

## Cleanケースの精度
| PP | n | MAE (ms) | RMSE (ms) | Bias (ms) | R² |
|---|---:|---:|---:|---:|---:|
| 1 | 6 | 10.785 | 12.465 | -8.337 | 0.9971 |
| 2 | 6 | 17.472 | 18.393 | -17.472 | 0.8000 |

## ケース別条件・結果
| ケース | PP | C | Sim (ms) | Pred (ms) | Bias (ms) | 状態 |
|---|---:|---:|---:|---:|---:|---|
| [uniform_m3_pp1](uniform_m3_pp1/README.md) | 1 | 48 | 289.241 | 275.160 | -14.082 | clean |
| [uniform_m3_pp2](uniform_m3_pp2/README.md) | 2 | 48 | 136.764 | 124.906 | -11.857 | clean |
| [uniform_m8_pp1](uniform_m8_pp1/README.md) | 1 | 48 | 114.727 | 97.149 | -17.577 | clean |
| [uniform_m8_pp2](uniform_m8_pp2/README.md) | 2 | 48 | 136.764 | 124.906 | -11.857 | clean |
| [moderate_m3_pp1](moderate_m3_pp1/README.md) | 1 | 48 | 436.167 | 436.425 | +0.258 | clean |
| [moderate_m3_pp2](moderate_m3_pp2/README.md) | 2 | 48 | 160.916 | 145.724 | -15.192 | clean |
| [moderate_m8_pp1](moderate_m8_pp1/README.md) | 1 | 48 | 201.807 | 184.243 | -17.564 | clean |
| [moderate_m8_pp2](moderate_m8_pp2/README.md) | 2 | 48 | 160.916 | 145.724 | -15.192 | clean |
| [strong_m3_pp1](strong_m3_pp1/README.md) | 1 | 48 | 840.875 | 847.959 | +7.085 | clean |
| [strong_m3_pp2](strong_m3_pp2/README.md) | 2 | 48 | 233.546 | 208.177 | -25.368 | clean |
| [strong_m8_pp1](strong_m8_pp1/README.md) | 1 | 48 | 366.575 | 358.431 | -8.144 | clean |
| [strong_m8_pp2](strong_m8_pp2/README.md) | 2 | 48 | 233.546 | 208.177 | -25.368 | clean |

## PP選択
一致 6/6、平均regret 0.000 ms。
![PP選択](report_pp_selection.png)

## インスタンス別成分誤差
![成分誤差](report_component_bias.png)
