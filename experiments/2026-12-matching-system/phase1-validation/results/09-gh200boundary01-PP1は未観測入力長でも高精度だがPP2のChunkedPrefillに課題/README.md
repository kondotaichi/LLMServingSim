# Step09: held-out input lengths

GH200 / B4096 / K65536 / PP1,2 / C12,36 / O1,64 / 16 GB/s.
L960/1008: 16 held-out cases; L1024: 8 reused Step07 controls, excluded from held-out metrics.
L does not divide B: v1 is out of scope. Baseline is the identical Step08 packing model with O=1, candidate uses actual O. Chunked prefill may consume nominal slack with another prompt, so slack is not reserved decode capacity.
Frozen alpha; no target timings are prediction inputs. Sorted MAE compares distributions, not IDs.

![Boundary comparison](report_boundary.png)

| Group | n | Baseline MAE | Candidate MAE | Candidate bias |
|---|---:|---:|---:|---:|
| p1_o1 | 4 | 0.511 | 0.511 | -0.511 |
| p1_o64 | 4 | 0.922 | 0.758 | -0.758 |
| p2_o1 | 4 | 6.850 | 6.850 | -6.850 |
| p2_o64 | 4 | 7.045 | 6.997 | -6.997 |

Failures: []
Nonclean: []
