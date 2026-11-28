# STEP 02 — Active KV Swap機能検証

## 目的
性能比較前に退避・復元とメモリ収支を検証する。

## 依存関係
なし（STEP 01と並行）

## 作業項目
physicalモードでSwapを確実に発動させる人工負荷。PP1→PP2、ブロック境界、GPU残存Prefix、CPU容量不足・fallback、LRU、D2H完了前の解放やH2D完了前の計算がないか、per-rank bytesを検証。Prefix tierのみと区別。

## 完了条件
Swapが非ゼロで退避・復元・解放・転送課金をログとテストで確認。

## 成果物
- 実行時に再現用 scripts/・configs/ を必要に応じて追加。
- REPORT.md に実行コマンド、コード・入力・プロファイルの版、結果パス、結果・考察・残課題を記録。

## 状態
未着手。
