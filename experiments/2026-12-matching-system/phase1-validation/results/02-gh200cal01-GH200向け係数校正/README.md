# gh200cal01：GH200独立成分校正

係数: 校正データ自身への適用（独立精度評価ではない）

GH200 / Llama-3.1-8B-Instruct / BF16 / TP1。等長・同時到着、prefix cache・CPU swapなし。ケース固有の条件は下表・各README参照。
計画 18、分析可能 18、clean 16、分析不可 0。

## 条件範囲
| 項目 | 値 |
|---|---|
| pp | 1, 2 |
| batch_tokens | 4096 |
| input_tokens | 1024, 2048, 4096, 512 |
| output_tokens | 128, 16, 256, 512 |
| concurrency | 1, 4 |
| effective_k | 10240, 12288, 2304, 2560, 3072, 8192, 9216 |
| category | alpha, gamma_high, gamma_low |

alpha=0.02032981640625、gamma={'1': 5.651123858713064, '2': 5.676767775784311} (ms/token)

![ケース平均の予測精度](report_accuracy.png)

## Cleanケースの精度
| PP | n | MAE (ms) | RMSE (ms) | Bias (ms) | R² |
|---|---:|---:|---:|---:|---:|
| 1 | 8 | 10.829 | 20.584 | +10.619 | 0.9928 |
| 2 | 8 | 10.636 | 20.084 | +9.213 | 0.9932 |

## ケース別条件・結果
| ケース | PP | C | Sim (ms) | Pred (ms) | Bias (ms) | 状態 |
|---|---:|---:|---:|---:|---:|---|
| [pp1_alpha_l512](pp1_alpha_l512/README.md) | 1 | 1 | 11.250 | 10.409 | -0.841 | clean |
| [pp1_alpha_l2048](pp1_alpha_l2048/README.md) | 1 | 1 | 40.575 | 41.635 | +1.060 | clean |
| [pp1_alpha_l4096](pp1_alpha_l4096/README.md) | 1 | 1 | 82.444 | 83.271 | +0.827 | clean |
| [pp1_gamma_o128_low](pp1_gamma_o128_low/README.md) | 1 | 4 | 407.319 | 442.117 | +34.799 | clean |
| [pp1_gamma_o128_high](pp1_gamma_o128_high/README.md) | 1 | 4 | 82.444 | 83.271 | +0.826 | clean |
| [pp1_gamma_o256_low](pp1_gamma_o256_low/README.md) | 1 | 4 | 757.162 | 803.789 | +46.627 | clean |
| [pp1_gamma_o256_high](pp1_gamma_o256_high/README.md) | 1 | 4 | 82.444 | 83.271 | +0.826 | clean |
| [pp1_gamma_o512_low](pp1_gamma_o512_low/README.md) | 1 | 4 | 768.204 | 1527.133 | +758.929 | non-clean |
| [pp1_gamma_o512_high](pp1_gamma_o512_high/README.md) | 1 | 4 | 82.444 | 83.271 | +0.826 | clean |
| [pp2_alpha_l512](pp2_alpha_l512/README.md) | 2 | 1 | 11.514 | 10.409 | -1.105 | clean |
| [pp2_alpha_l2048](pp2_alpha_l2048/README.md) | 2 | 1 | 41.572 | 41.635 | +0.064 | clean |
| [pp2_alpha_l4096](pp2_alpha_l4096/README.md) | 2 | 1 | 84.417 | 83.271 | -1.146 | clean |
| [pp2_gamma_o128_low](pp2_gamma_o128_low/README.md) | 2 | 4 | 410.144 | 443.746 | +33.602 | clean |
| [pp2_gamma_o128_high](pp2_gamma_o128_high/README.md) | 2 | 4 | 84.418 | 83.271 | -1.147 | clean |
| [pp2_gamma_o256_low](pp2_gamma_o256_low/README.md) | 2 | 4 | 761.329 | 807.059 | +45.730 | clean |
| [pp2_gamma_o256_high](pp2_gamma_o256_high/README.md) | 2 | 4 | 84.418 | 83.271 | -1.147 | clean |
| [pp2_gamma_o512_low](pp2_gamma_o512_low/README.md) | 2 | 4 | 772.379 | 1533.685 | +761.306 | non-clean |
| [pp2_gamma_o512_high](pp2_gamma_o512_high/README.md) | 2 | 4 | 84.418 | 83.271 | -1.147 | clean |

## 独立成分の校正
![校正](report_calibration.png)
除外した出力長: [512]。校正点の当てはまりであり検証点ではない。
