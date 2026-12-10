# gh200held01：Phase 1A：未観測条件

係数: 独立校正・固定係数

GH200 / Llama-3.1-8B-Instruct / BF16 / TP1。等長・同時到着、prefix cache・CPU swapなし。ケース固有の条件は下表・各README参照。
計画 24、分析可能 24、clean 24、分析不可 0。

## 条件範囲
| 項目 | 値 |
|---|---|
| pp | 1, 2 |
| batch_tokens | 2048, 8192 |
| input_tokens | 1024, 2048, 512 |
| output_tokens | 128, 256, 64 |
| concurrency | 3, 4, 5, 9 |
| effective_k | 1280, 14080, 14784, 3840, 4480, 6336 |
| category | both, none, strong, weak |

alpha=0.02032981640625、gamma={'1': 5.651123858713064, '2': 5.676767775784311} (ms/token)

![ケース平均の予測精度](report_accuracy.png)

## Cleanケースの精度
| PP | n | MAE (ms) | RMSE (ms) | Bias (ms) | R² |
|---|---:|---:|---:|---:|---:|
| 1 | 12 | 17.173 | 23.876 | +10.591 | 0.9963 |
| 2 | 12 | 18.627 | 23.058 | +3.910 | 0.9966 |

## ケース別条件・結果
| ケース | PP | C | Sim (ms) | Pred (ms) | Bias (ms) | 状態 |
|---|---:|---:|---:|---:|---:|---|
| [pp1_b2048_l512_o128_none](pp1_b2048_l512_o128_none/README.md) | 1 | 3 | 33.193 | 31.227 | -1.966 | clean |
| [pp1_b2048_l512_o128_strong](pp1_b2048_l512_o128_strong/README.md) | 1 | 3 | 253.754 | 270.458 | +16.704 | clean |
| [pp1_b2048_l512_o128_weak](pp1_b2048_l512_o128_weak/README.md) | 1 | 5 | 42.896 | 43.717 | +0.822 | clean |
| [pp1_b2048_l512_o128_both](pp1_b2048_l512_o128_both/README.md) | 1 | 5 | 585.647 | 617.871 | +32.224 | clean |
| [pp1_b8192_l2048_o64_none](pp1_b8192_l2048_o64_none/README.md) | 1 | 4 | 179.056 | 166.542 | -12.514 | clean |
| [pp1_b8192_l2048_o64_strong](pp1_b8192_l2048_o64_strong/README.md) | 1 | 4 | 231.733 | 255.547 | +23.814 | clean |
| [pp1_b8192_l2048_o64_weak](pp1_b8192_l2048_o64_weak/README.md) | 1 | 5 | 187.294 | 174.869 | -12.425 | clean |
| [pp1_b8192_l2048_o64_both](pp1_b8192_l2048_o64_both/README.md) | 1 | 5 | 308.134 | 317.277 | +9.143 | clean |
| [pp1_b8192_l1024_o256_none](pp1_b8192_l1024_o256_none/README.md) | 1 | 4 | 82.444 | 83.271 | +0.826 | clean |
| [pp1_b8192_l1024_o256_strong](pp1_b8192_l1024_o256_strong/README.md) | 1 | 4 | 423.786 | 443.530 | +19.744 | clean |
| [pp1_b8192_l1024_o256_weak](pp1_b8192_l1024_o256_weak/README.md) | 1 | 9 | 181.446 | 168.855 | -12.591 | clean |
| [pp1_b8192_l1024_o256_both](pp1_b8192_l1024_o256_both/README.md) | 1 | 9 | 1546.583 | 1609.892 | +63.309 | clean |
| [pp2_b2048_l512_o128_none](pp2_b2048_l512_o128_none/README.md) | 2 | 3 | 33.945 | 31.227 | -2.719 | clean |
| [pp2_b2048_l512_o128_strong](pp2_b2048_l512_o128_strong/README.md) | 2 | 3 | 255.237 | 271.543 | +16.306 | clean |
| [pp2_b2048_l512_o128_weak](pp2_b2048_l512_o128_weak/README.md) | 2 | 5 | 42.773 | 39.554 | -3.219 | clean |
| [pp2_b2048_l512_o128_both](pp2_b2048_l512_o128_both/README.md) | 2 | 5 | 588.642 | 616.313 | +27.671 | clean |
| [pp2_b8192_l2048_o64_none](pp2_b8192_l2048_o64_none/README.md) | 2 | 4 | 182.982 | 166.542 | -16.440 | clean |
| [pp2_b8192_l2048_o64_strong](pp2_b8192_l2048_o64_strong/README.md) | 2 | 4 | 235.270 | 255.951 | +20.681 | clean |
| [pp2_b8192_l2048_o64_weak](pp2_b8192_l2048_o64_weak/README.md) | 2 | 5 | 187.247 | 158.215 | -29.032 | clean |
| [pp2_b8192_l2048_o64_both](pp2_b8192_l2048_o64_both/README.md) | 2 | 5 | 312.413 | 301.269 | -11.144 | clean |
| [pp2_b8192_l1024_o256_none](pp2_b8192_l1024_o256_none/README.md) | 2 | 4 | 84.418 | 83.271 | -1.147 | clean |
| [pp2_b8192_l1024_o256_strong](pp2_b8192_l1024_o256_strong/README.md) | 2 | 4 | 426.764 | 445.165 | +18.400 | clean |
| [pp2_b8192_l1024_o256_weak](pp2_b8192_l1024_o256_weak/README.md) | 2 | 9 | 184.204 | 159.603 | -24.601 | clean |
| [pp2_b8192_l1024_o256_both](pp2_b8192_l1024_o256_both/README.md) | 2 | 9 | 1555.017 | 1607.178 | +52.161 | clean |
