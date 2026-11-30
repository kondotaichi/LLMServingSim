# STEP 04 — Peak 6x CPU offload validation

修正済みLLMServingSimを既存Dockerコンテナで動かし、Peak 6x・seed 1・600 requestsの8手法を最大4並列で評価する。既存GH200 BF16プロファイル、入力、配置、ネットワーク条件を使う。Swap発動のための設定変更やSTEP05の実行は行わない。

```bash
S=experiments/2026-11-13-experiment-check/additional_evaluation_cpu_offload_and_fp8/STEP_04_CPU_OFFLOAD_VALIDATION
python3 "$S/scripts/run_queue.py" --max-parallel 4
python3 experiments/2026-11-13-experiment-check/additional_evaluation_cpu_offload_and_fp8/scripts/summarize.py "$S/results" --expected 8 --requests 600
python3 "$S/scripts/analyze_step04.py"
python3 "$S/scripts/run_prefix_tier_pair.py" --max-parallel 2
python3 experiments/2026-11-13-experiment-check/additional_evaluation_cpu_offload_and_fp8/scripts/summarize.py "$S/results_cpu_prefix_tier" --expected 2 --requests 600
python3 "$S/scripts/analyze_prefix_tier_pair.py"
```

`run_queue.py`はSTEP05の`run.py --pilot --methods <method>`を以下の全手法について順次キュー投入する。

`local_only`, `pp_only`, `redirect_cold`, `redirect_cold_pp`, `kv_redirect_only`, `kv_redirect_pp`, `local_only_swap`, `kv_redirect_pp_swap`

実行結果、指標、既存6手法比較、グラフは[REPORT.md](REPORT.md)を参照。
CPU prefix tier付き再実行は既存結果を上書きせず、`results_cpu_prefix_tier/`に保存する。
