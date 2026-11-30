# STEP 04B: Active KV Swap under Peak 6x

## 目的

STEP 04ではCPU Swapの有無で差が出なかった。NEAREST_KVはRouterで各requestの最終KV需要を事前予約し、容量不足のrequestをRouterで待たせるため、Scheduler内の退避条件に到達しにくい。Swapの効果を検証するには、同一物理VRAMで、将来KV需要を保守的に全量予約する制約とSwapの制約を分離する。

## 条件

- 既存のPeak 6x、seed1、PP1、600件、GH200 ×8、AI用23.89425 GiB/GPU、BF16、NEAREST_KV、50% prefix reuse。
- STEP 01を踏まえたSTEP 04と同じ解析設定（等価350.5 GB/s、固定2650 ns。方向別実測そのものではない）。
- 将来KV予約の上限のみ物理KV予算の1.5倍にする。個別requestは物理容量内に収まること、warm seedの物理収容、Schedulerの物理予約・解放チェックは維持。
- 比較は local_relaxed_recompute と local_relaxed_swap の2条件。元の厳格な local_only は参考。元の条件と異なるのはRouterのAdmission方針、同じ緩和条件の中でSwap有無を比較する。
- GPU warm seedは従来どおりAdmission時に配置。ただし待ち行列中にevictされる可能性もあるため、実際のGPU hit tokensを確認する。

## 実行

repo root、既存のsimコンテナ内:

```bash
BASE=experiments/2026-11-13-experiment-check/additional_evaluation_cpu_offload_and_fp8
python3 "$BASE/scripts/check_step04bc.py"
python3 "$BASE/scripts/run_step04bc.py" --step b --dry-run
python3 "$BASE/scripts/run_step04bc.py" --step b --max-parallel 2
python3 "$BASE/scripts/analyze_step04bc.py" --step b
```

04B/Cを一緒に実行する場合は `--step both --max-parallel 4`。既存結果は上書きしない。Swapが発動しない場合のみ、追加の感度分析として `--step b --multiplier 2 --max-parallel 2` を実行できる（results_factor2、同条件ペア）。結果を見て都合の良い条件だけを採用しない。

## 合格条件・解釈

- 両条件600件完走、同一ID集合、物理容量超過なし。Swapありで非ゼロD2H/H2D（方向別・回数・量）、なしでSwap 0。未発動なら性能の優劣を判定しない。
- TTFT/TBT SLO、平均/尾部、生成throughput、Router待ち、GPU/CPU peak、実GPU hit、recompute tokensを比較。CPU退避が有利/不利の双方を記録する。
- Swapの有無が提案手法の優劣を証明するわけではない。既存6手法との比較条件はSTEP 05で統一する。
- Active Swapとwrite-through CPU Prefix tierの混在は対象外。実機E2E精度評価は別。
