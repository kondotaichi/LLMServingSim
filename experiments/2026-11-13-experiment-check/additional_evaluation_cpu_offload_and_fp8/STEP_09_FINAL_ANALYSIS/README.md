# STEP 09 — 結果統合

## 目的
RQ1〜RQ3の回答と研究発表用の図表を整理する。

## 依存関係
STEP 05,08

## 作業項目
同一条件・seedでの比較、TTFT内訳/CDF、TBT/TPOT、SLO、転送量。CPUオフロードの有効条件・併用効果、FP8の容量制約、実機との誤差・限界を明記。AGENTS.mdの図表スタイルに従う。

## 完了条件
結果と再現コマンド、出力パス、主張と根拠をREPORT.mdにまとめる。

## 成果物
- 実行時に再現用 scripts/・configs/ を必要に応じて追加。
- REPORT.md に実行コマンド、コード・入力・プロファイルの版、結果パス、結果・考察・残課題を記録。

## 状態
図の生成スクリプト準備済み。実験結果（低VRAM FP8、STEP08のCSV）のローカル集計待ち。

## Discussion用の図（Seed1）

既存STEP04B/Cの同一admission対照、STEP08のBF16/FP8評価、FP8低VRAM条件を一枚に集約する。
STEP04B/CではGPU/CPU Prefixの対照と、倍率1.5のRecompute/Active Swap対照を分ける。
BF16提案手法はSTEP08から、FP8は23.89425 GiBと19.43 GiBの各3手法（Local、KV移送、KV移送＋PP）を掲載する。
この図は600件・seed1の追加検証であり、第7章の5 seeds評価と区別する。
19.43 GiBはPP1のBF16基準とほぼ同じKV収容トークン数となる条件であり、異なるGPUの実機性能を再現するものではない。

コンテナ内で低VRAM評価を完了し、同じ精度指定で集計する:

```bash
BASE=experiments/2026-11-13-experiment-check/additional_evaluation_cpu_offload_and_fp8
S="$BASE/STEP_08_FP8_EVALUATION"
python3 "$S/scripts/evaluate.py" run --seeds 1 --precisions q1 --vram-gib 19.43 --max-parallel 4
python3 "$S/scripts/evaluate.py" analyze --seeds 1 --precisions q1 --vram-gib 19.43
```

すでに実行済みの場合はrunを繰り返さない。
STEP04B/Cのsummary_with_transfer.csvとSTEP08の通常VRAM/低VRAMのby_seed.csv、provenance.jsonを既存出力から参照する。

```bash
BASE=experiments/2026-11-13-experiment-check/additional_evaluation_cpu_offload_and_fp8
python3 "$BASE/STEP_09_FINAL_ANALYSIS/scripts/plot_discussion.py"
```

出力先: `STEP_09_FINAL_ANALYSIS/analysis/discussion_seed1/`。discussion_ttft.pdf/pngと元データを記録するCSVを生成する。不足ファイルはエラーとし、結果の補完・推測は行わない。コード来歴が異なる場合は警告を確認し、論文掲載前に実行ソースの比較を行う。
構文・合成データによる集計/描画は確認済み。実データによる図の生成と本文確定は未実施。
