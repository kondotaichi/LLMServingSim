# STEP 07 — W8A8プロファイル受入・整備

## 目的
別チャットのFP8作業と連携し、W8A8構成を正しく扱う。

## 依存関係
外部FP8作業（STEP 06とは独立に進行可）

## 作業項目
重複測定・改修は避け、成果を引き継ぐ。Q2 W8A8+BF16 KV、Q3 W8A8+FP8 KVを独立指定できること、実際のquantization/kernelとvariantが一致することを確認。autoが重み精度に追従する問題、scale・混合精度、通信activation bytesを確認。

## 完了条件
Q2/Q3 bundleとmetadata、variant/容量/転送の整合を確認。

## 成果物
- 実行時に再現用 scripts/・configs/ を必要に応じて追加。
- REPORT.md に実行コマンド、コード・入力・プロファイルの版、結果パス、結果・考察・残課題を記録。

## 状態
FP8プロファイル取得は別チャットで進行中。
