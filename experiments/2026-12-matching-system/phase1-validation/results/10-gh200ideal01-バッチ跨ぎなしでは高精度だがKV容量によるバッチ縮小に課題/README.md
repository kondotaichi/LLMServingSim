# Step10: ideal environment versus split prefill

GH200, single logical instance, B4096, PP1/2, L512/1024, O1/64, C=H/2,H,3H, H=B/L. K65536; four additional low-K controls (O64, C=H, M=H/2).
All predictions use frozen v1; O1 uses its algebraically equivalent prefill/weak terms with strong=0 under sufficient KV. Chunked prefill remains enabled. Trace counts are diagnostics only, not model inputs. Sorted MAE compares distributions, not IDs.

![Accuracy](report_ideal.png)

![Load error](report_load_error.png)

Completed 28/28; nonclean 0; trace unknown 0.

| PP | Observed group (high KV, clean) | n | Prefill MAE | TTFT MAE |
|---|---|---:|---:|---:|
| 1 | unsplit | 10 | 0.919 | 1.084 |
| 1 | split | 2 | 5.873 | 5.096 |
| 2 | unsplit | 10 | 0.961 | 1.014 |
| 2 | split | 2 | 2.788 | 3.053 |

Nonclean: []
Trace unknown: []
Failures: []
