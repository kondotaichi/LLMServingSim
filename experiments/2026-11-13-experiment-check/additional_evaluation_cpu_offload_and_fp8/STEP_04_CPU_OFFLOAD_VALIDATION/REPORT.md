# STEP 04 — Peak 6x CPU offload validation

## 実行条件と完走確認

- `experiment/sim-hack` の修正済みシミュレータを使用。シミュレータ本体の追加変更なし。
- 既存Dockerコンテナ `llmservingsim_sim_local`、既存GH200 BF16プロファイル、Peak 6x seed 1 の600リクエスト、既存入力・配置・ネットワーク条件を使用。
- STEP05の `scripts/run.py --pilot --methods <method>` を8手法に対して呼ぶキューを使用。最大4並列で、1 run終了ごとに次の手法を開始した。
- 8 runすべて exit code 0。各runの600件はrequest IDの重複なし。
- 実行コード: [`run_queue.py`](scripts/run_queue.py)。実行ログ: [`logs/pilot_seed1/`](logs/pilot_seed1/)。各runのcommand、commit、submodule、設定スナップショットは `results/seed1/<method>/` に保存。
- 再集計: `python3 experiments/2026-11-13-experiment-check/additional_evaluation_cpu_offload_and_fp8/scripts/summarize.py experiments/2026-11-13-experiment-check/additional_evaluation_cpu_offload_and_fp8/STEP_04_CPU_OFFLOAD_VALIDATION/results --expected 8 --requests 600`
- 指標と図: [`analyze_step04.py`](scripts/analyze_step04.py)。

## 8手法の結果

TTFT/TBTはrequest別TTFTおよび全生成tokenのITLから算出。throughputは各runのシミュレータ出力値。時間はms。

| 手法 | TTFT mean / P95 / P99 | TBT mean / P95 / P99 | 生成 tok/s | 平均VRAM空き待ち |
|---|---:|---:|---:|---:|
| local_only | 1540.18 / 5342.45 / 6839.93 | 9.16 / 8.17 / 54.00 | 7151.42 | 1483.62 ms |
| pp_only | 1063.22 / 4234.97 / 5214.53 | 14.02 / 46.74 / 80.65 | 6607.82 | 1004.31 ms |
| redirect_cold | 867.64 / 2796.00 / 3148.13 | 10.59 / 8.23 / 83.46 | 8001.40 | 788.44 ms |
| redirect_cold_pp | 496.94 / 2192.84 / 2407.10 | 16.92 / 73.92 / 127.31 | 7378.30 | 414.57 ms |
| kv_redirect_only | 618.52 / 1840.08 / 2119.59 | 9.37 / 8.17 / 54.76 | 8182.11 | 449.53 ms |
| kv_redirect_pp | 173.49 / 714.95 / 894.23 | 14.18 / 47.52 / 83.04 | 7892.48 | 53.54 ms |
| local_only_swap | 1540.18 / 5342.45 / 6839.93 | 9.16 / 8.17 / 54.00 | 7151.42 | 1483.62 ms |
| kv_redirect_pp_swap | 173.49 / 714.95 / 894.23 | 14.18 / 47.52 / 83.04 | 7892.48 | 53.54 ms |

## TTFT内訳

平均値を以下に分解した。容量待ちはrouterの`router_capacity_wait_ns`、scheduler queueは`queueing_before_ttft_ns - router_capacity_wait_ns`、残りはGPU推論、PP転送、KV移行、KV移行を除く通信、残差である。

| 手法 | VRAM待ち | Scheduler queue | GPU推論 | PP転送 | KV移行 | その他通信 | 残差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| local_only | 1483.62 | 7.32 | 46.45 | 0.00 | 0.00 | 1.28 | 1.50 |
| pp_only | 1004.31 | 5.15 | 48.94 | 1.01 | 0.00 | 1.28 | 2.52 |
| redirect_cold | 788.44 | 4.33 | 65.44 | 0.00 | 0.00 | 1.63 | 7.79 |
| redirect_cold_pp | 414.57 | 7.13 | 65.77 | 1.42 | 0.00 | 1.50 | 6.54 |
| kv_redirect_only | 449.53 | 2.68 | 48.06 | 0.00 | 110.72 | 1.64 | 5.92 |
| kv_redirect_pp | 53.54 | 7.20 | 50.83 | 1.05 | 55.27 | 1.46 | 4.15 |
| local_only_swap | 1483.62 | 7.32 | 46.45 | 0.00 | 0.00 | 1.28 | 1.50 |
| kv_redirect_pp_swap | 53.54 | 7.20 | 50.83 | 1.05 | 55.27 | 1.46 | 4.15 |

## CPU転送とSwap

8条件ともCPU KV load bytes、Swap out/in回数、Swap out/in bytes、recompute preemption/token数はすべて0。peak CPU使用量カウンタも0 bytes。Swap有効化による実際のCPU KV offloadは今回発生せず、`*_swap`と対応する非Swap条件の結果は一致した。Swapを発生させるための条件変更は行っていない。

### CPU prefix tierを有効にしたSwap 2条件の再実行

元の8 runを残したまま、同じ入力・配置・ネットワーク・VRAM条件で`local_only_swap`と`kv_redirect_pp_swap`を再実行した。両方に`--cpu-prefix-tier --cpu-kv-swap`を指定し、600件完走・request ID整合を確認。成果物は[`results_cpu_prefix_tier/`](results_cpu_prefix_tier/)、実行コードは[`run_prefix_tier_pair.py`](scripts/run_prefix_tier_pair.py)。

| 手法 | 指標 | Active Swapのみ | Swap + CPU prefix tier |
|---|---|---:|---:|
| local_only_swap | TTFT mean / P95 / P99 (ms) | 1540.18 / 5342.45 / 6839.93 | 1540.18 / 5342.45 / 6839.93 |
|  | TBT mean / P95 / P99 (ms) | 9.16 / 8.17 / 54.00 | 9.16 / 8.17 / 54.00 |
|  | 生成 throughput (tok/s) | 7151.42 | 7151.42 |
| kv_redirect_pp_swap | TTFT mean / P95 / P99 (ms) | 173.49 / 714.95 / 894.23 | 173.49 / 714.95 / 894.23 |
|  | TBT mean / P95 / P99 (ms) | 14.18 / 47.52 / 83.04 | 14.18 / 47.52 / 83.04 |
|  | 生成 throughput (tok/s) | 7892.48 | 7892.48 |

CPU prefix tierは実際にprefixを保存し、累積保存量は`local_only_swap`で170.29 GB（17,453 async D2H transfer、推定転送時間合計0.532秒）、`kv_redirect_pp_swap`で165.86 GB（12,747 async D2H transfer、同0.507秒）。peak CPU使用量はそれぞれ57.34 GB、84.33 GBだった。一方、CPUからのprefix loadは両方0 bytes、CPU prefix hitも0 tokensで、GPU prefix hit tokensはtierなしのrunと同じだった。Active Swapも0回のまま。つまり今回の600件では、GPUから追い出されたprefixはCPUへコピーされたが、後続requestによるCPU再利用はなかった。CPU tierの書き込みは非同期としてモデル化され、その合計転送時間もrun時間に比べて小さいため、TTFT/TBT/throughputの測定値に差が現れなかった。CPUメモリ使用だけが増えており、このworkloadでは有効な再利用先にならなかった。

比較CSVは[`analysis/cpu_prefix_tier_pair.csv`](analysis/cpu_prefix_tier_pair.csv)、図は[PNG](figures/step04_cpu_prefix_tier_pair.png) / [PDF](figures/step04_cpu_prefix_tier_pair.pdf)。

## 修正前の既存6手法との比較

比較元は [`../../re-evaluation/results/seed1/`](../../re-evaluation/results/seed1/) とそのrun log。各手法とも同じseedと600件。以下は旧値からSTEP04への変化率（負値は指標の低下）で、TTFT/TBTは小さいほど良く、throughputは大きいほど良い。

| 手法 | TTFT mean | TTFT P95 | TTFT P99 | TBT mean | TBT P95 | TBT P99 | 生成 throughput |
|---|---:|---:|---:|---:|---:|---:|---:|
| local_only | -0.67% | -4.90% | -1.64% | -0.49% | +0.01% | -2.07% | +0.20% |
| pp_only | +1.98% | -1.15% | +7.07% | +0.28% | -0.26% | -0.10% | -0.99% |
| redirect_cold | +1.67% | -5.37% | -18.00% | -0.43% | +0.51% | +0.62% | +0.79% |
| redirect_cold_pp | +14.00% | +9.18% | +3.18% | +1.68% | -0.33% | +1.86% | -0.13% |
| kv_redirect_only | -2.85% | +1.21% | +4.52% | -0.48% | -0.96% | -1.21% | +0.39% |
| kv_redirect_pp | +1.81% | +7.30% | -4.46% | -0.52% | +0.58% | +2.55% | -0.30% |

このseedの再実行差は小さい指標が多い一方で、`redirect_cold_pp`の平均TTFTと`pp_only`のP99 TTFTなどは数%変動した。単一seedであり、これを統計的有意差や一般的な性能改善とは解釈しない。修正後6手法のプロファイル・ワークロード・トポロジ条件は旧結果と同じ設定を使った。

## Active KV Swap発動時の別条件比較

Peak 6xではActive Swapのフラグを付けたものの、実行中requestのpreemptionがなく、CPU offloadの性能差は測れなかった。offload自体の挙動と差分は、別条件で行った[STEP 02Cの比較](../STEP_02_ACTIVE_KV_SWAP_CHECK/STEP_02C_CPU_OFFLOAD_COMPARISON/FINAL_REPORT.md)で確認できる。これはBF16、TP1/PP1、同時到着4 requestの決定的decode-growth fixtureで、GPU KV容量を16/20/24/28ブロックに変えた小規模な制御実験。

| KV容量 | 方式 | mean TTFT (ms) | mean TBT (ms) | total token tok/s | Recompute | Swap out/in | CPU D2H/H2D |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | GPU-only + Recompute | 5.656 | 6.143 | 648.80 | 2回 / 128 tokens | 0 / 0 | 0 / 0 MiB |
| 16 | Active KV Swap | 5.656 | 6.607 | 572.60 | 0回 / 0 tokens | 1 / 1 | 8 / 8 MiB |
| 20 | GPU-only + Recompute | 5.656 | 5.616 | 748.18 | 1回 / 48 tokens | 0 / 0 | 0 / 0 MiB |
| 20 | Active KV Swap | 5.656 | 5.598 | 756.54 | 0回 / 0 tokens | 1 / 1 | 10 / 10 MiB |
| 24 | GPU-only + Recompute | 5.656 | 5.347 | 897.12 | 0回 / 0 tokens | 0 / 0 | 0 / 0 MiB |
| 24 | Active KV Swap | 5.656 | 5.347 | 897.12 | 0回 / 0 tokens | 0 / 0 | 0 / 0 MiB |
| 28 | GPU-only + Recompute | 5.656 | 5.347 | 897.12 | 0回 / 0 tokens | 0 / 0 | 0 / 0 MiB |
| 28 | Active KV Swap | 5.656 | 5.347 | 897.12 | 0回 / 0 tokens | 0 / 0 | 0 / 0 MiB |

このfixtureでは、Swapの利点はpreemption時にKVを捨てず、後で再計算する代わりにCPUへ退避・復帰できる点。16ブロックでは再計算を避けた一方、転送のコストで生成throughputが約11.7%低下。20ブロックではSwapが10 MiBずつ転送し、throughputは約1.1%高かった。24/28ブロックは発動イベントがなく、offload差は出ない。4 requestの合成負荷での観測なので、Peak 6xでの性能予測や一般的な性能改善を示すものではない。詳細な再現性、容量予約の診断、制約は上記STEP 02Cレポートを参照。

## 図表とデータ

- [8手法比較・既存6手法overlay・TTFT内訳 (PNG)](figures/step04_eight_methods.png) / [PDF](figures/step04_eight_methods.pdf)
- [`step04_summary.csv`](analysis/step04_summary.csv): 全8手法のTTFT/TBT、throughput、TTFT内訳、メモリ統計
- [`step04_vs_existing6_seed1.csv`](analysis/step04_vs_existing6_seed1.csv): 既存6手法との旧値・STEP04値・差分
- [`step04_transfer_swap.csv`](analysis/step04_transfer_swap.csv): CPU転送とSwap/recompute統計
- [`results/summary.csv`](results/summary.csv): 600件完走検証を含む集計

STEP 05は開始していない。
