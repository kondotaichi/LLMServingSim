# STEP 03 — 同時処理件数とActive KV Swap

目的：VRAM逼迫時にCPU転送が生成遅延・TTFT・throughputに与える影響を切り分ける。優劣は先取りしない。

GH200 BF16 TP1 PP1、AI予算23.89425 GiB、CPU64 GiB、C2C等価350.5 GB/s、固定2650 ns（STEP02Cと同じ近似、実測host切片とは異なる）。B8192、max seq128、block16。独立prefix、input3840/output288、同時到着8/16/24/32件（実際の同時decode数とは区別）。GPU KV需要上限は約4/8/12/16 GiB、予算約8.94 GiB。

3手法：GPU-only+Recompute、Active Swap（同じVRAM）、全KV常駐参考（VRAMを増やすため公平な同容量比較ではない）。CPU Prefix tierなし。まず8/24件だけを実行、完走後に16/32件追加。Swapが発動しない条件を失敗扱いせず件数を報告。追加で必要なら帯域感度を調べる。実機E2E一致を主張しない。

リポジトリルートのLinux sim環境で：

```bash
S=experiments/2026-11-13-experiment-check/additional_evaluation_cpu_offload_and_fp8/STEP_03_CONCURRENCY_SWEEP
python3 "$S/scripts/run.py" --concurrency 8 24
python3 "$S/scripts/run.py" --concurrency 16 32
python3 "$S/../scripts/summarize.py" "$S/results" --expected 12
````

全12 runの完走、転送量、preemption/recompute、TTFT/TBT/SLO、throughputを記録。結果は新規ディレクトリにのみ保存。既存結果は変更しない。未実行。
