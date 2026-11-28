# STEP 05 — CPU Offload本評価

## 目的
提案手法に対するCPUオフロードの性能・併用効果を比較する。

## 依存関係
STEP 04

## 作業項目
既存6手法と同一GPU数・入力・seed・RAN条件で比較。Local+Weight、Prefixのみ、Active Swapあり、Weight+KV、提案+Offloadを追加。PP/移送単体との比較も保持。負荷、VRAM、CPU容量、C2C帯域を必要な範囲で変化。無償Prefix配置に依存しない公平なcold/warm条件を揃える。

## 完了条件
平均/p95/p99 TTFT、TBT/TPOT、SLO、内訳、転送量、メモリ使用量を報告。優劣を先取りしない。

## 成果物
- 実行時に再現用 scripts/・configs/ を必要に応じて追加。
- REPORT.md に実行コマンド、コード・入力・プロファイルの版、結果パス、結果・考察・残課題を記録。

## 状態
未着手。
