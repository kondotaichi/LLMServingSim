# STEP 05 — Peak 6x本評価

STEP04通過後に既存6手法と local_only_swap / kv_redirect_pp_swap の8手法×3 seedsを同一コード・入力・物理会計で比較。CPU Prefix tierなし、BF16、RAN75%、GH200 8台、同じ配置・workload・通信・ルータ条件。max seq1024は既存条件だが実測profileの128超の利用は外挿として確認する。STEP04と出力先を分離。

```bash
S=experiments/2026-11-13-experiment-check/additional_evaluation_cpu_offload_and_fp8/STEP_05_CPU_OFFLOAD_SIMULATION
python3 "$S/scripts/run.py" --seeds 1 2 3
python3 "$S/../scripts/summarize.py" "$S/results" --expected 24 --requests 600
````

比較：local vs local+Swap、local+Swap vs 提案、提案 vs 提案+Swap。TTFT主指標、TBT・SLO・転送量・VRAM待ち・throughputを診断。seed別値と平均/標本SDを保存。Swapゼロなら現行ルータ下でオフロードが発動しないとの結果であり、オフロード一般の性能劣位とはしない。実機E2E未検証、CPU/地域間stagingの競合未モデル化。未実行。
