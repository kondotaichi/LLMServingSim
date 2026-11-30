# STEP 06 — BF16＋FP8 KVプロファイル受入

## 目的
別チャットで進行中のFP8プロファイルを受け入れ、利用可能性を検証する。

## 依存関係
なし（外部作業の成果待ち）

## 作業項目
新規測定を重複実行しない。bf16-kvfp8 bundle、meta、kernel、精度、vLLM版、測定範囲・BF16比較条件、skew、sampler fallbackを確認。simのvariant読込・容量・転送bytesをsmoke test。

## 完了条件
別作業のプロファイル所在・SHA・測定条件・読込確認を記録。

## 成果物
- 実行時に再現用 scripts/・configs/ を必要に応じて追加。
- REPORT.md に実行コマンド、コード・入力・プロファイルの版、結果パス、結果・考察・残課題を記録。

## 状態
2026-11-30: GH200の実測 `bf16-kvfp8` bundleを受入。Q1はBF16重み＋FP8 KV。2026-11-29 05:32:53 UTC、vLLM 0.26.0、TP1。BF16と同じ最大8192 batch tokens、128 sequences、KV範囲16384。dense/attention/skew/skew_fit/per_sequenceあり。未取得samplerの32行はBF16対照と同じ既存fallbackを追記し、meta.yamlに元の測定blobと来歴を保存した。
実環境でのloader/容量/移送量チェックは [STEP 08](../STEP_08_FP8_EVALUATION/README.md) のcheckで実施。W8A8とは区別する。
