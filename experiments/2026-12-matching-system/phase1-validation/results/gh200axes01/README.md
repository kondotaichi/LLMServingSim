# Step11 final: controlled sensitivity sweeps

Fixed GH200 coefficients; candidate prefill correction. Each curve changes one parameter except queue (2x2 C/K). PP uses one logical instance and fixed logical K; GPU count follows P. GPU-count sweep fixes total requests and per-instance K. Open markers flag split/unknown or nonclean; no selective omission.

| Axis | Planned | Completed | Clean | Clean unsplit MAE (ms) | All clean MAE (ms) |
|---|---:|---:|---:|---:|---:|
| gpu | 4 | 4 | 4 | 1.1685933750000004 | 1.1685933750000004 |
| pp | 4 | 4 | 4 | 1.2774628749999977 | 1.2774628749999977 |
| batch | 6 | 6 | 6 | 5.906967166666665 | 5.906967166666665 |
| input | 6 | 6 | 6 | 5.341805166666667 | 5.341805166666667 |
| output | 14 | 14 | 10 | 3.6087398013332574 | 3.6087398013332574 |
| kv | 8 | 8 | 8 | 6.514824131666323 | 6.514824131666323 |
| skew | 3 | 3 | 3 | 1.25314175 | 1.25314175 |
| queue | 8 | 8 | 8 | 6.785550144617465 | 5.993208860915282 |

## gpu
![gpu](figures/report_gpu.png)

## pp
![pp](figures/report_pp.png)

## batch
![batch](figures/report_batch.png)

## input
![input](figures/report_input.png)

## output
![output](figures/report_output.png)

## kv
![kv](figures/report_kv.png)

## skew
![skew](figures/report_skew.png)

## queue
![queue](figures/report_queue.png)

Nonclean: ['output_128_pp1_low_kv', 'output_256_pp1_low_kv', 'output_128_pp2_low_kv', 'output_256_pp2_low_kv']
Split: ['queue_weak_pp1']
Trace unknown: []
Failures: []
