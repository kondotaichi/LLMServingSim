# STEP 05B — Weight Offload

## 目的
CPU配置でGPU重み占有を減らし、転送コストを評価可能にする。

## 依存関係
STEP 01（機能改修は先行可）

## 作業項目
CPU配置とMemoryModelの計上を整合。CPU容量、GPU一時バッファ、層別転送と依存関係を確認。既存BF16演算プロファイルを再利用し、Miyabiでオフロード量別のメモリ・Prefill・Decode・overlapを測定。

## 完了条件
GPU/CPU容量収支と転送bytesが正しく、実測との比較が可能。

## 成果物
- 実行時に再現用 scripts/・configs/ を必要に応じて追加。
- REPORT.md に実行コマンド、コード・入力・プロファイルの版、結果パス、結果・考察・残課題を記録。

## 状態
任意・後回し。KVオフロード本評価の必須依存ではない。
