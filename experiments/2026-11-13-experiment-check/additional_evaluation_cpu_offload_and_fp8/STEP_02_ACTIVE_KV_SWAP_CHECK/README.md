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
着手中。GitHubの現行コードにはQ11の実装マーカーがないため、ローカル作業ツリーの確認から開始。


## 実装の出発点
2026-11-28時点のGitHub branchではQ11 REPORT.mdとworkerは存在するが、serving/__main__.pyにphysical / cpu-kv-swapフラグ、MemoryModelにswap_out/swap_inが存在しない。以前のCodex調査で確認した未コミット実装を保全・確認すること。既存再評価やFP8作業を上書きしない。Q11の過去の全実験でpreempt_count=0だったため、単なる高到着負荷だけではSwapを発動できない。

## STEP 02A: preflight（ローカルのリポジトリルート）
```bash
STEP=experiments/2026-11-13-experiment-check/additional_evaluation_cpu_offload_and_fp8/STEP_02_ACTIVE_KV_SWAP_CHECK
python3 "$STEP/scripts/preflight.py"
```
失敗時は既存の未コミット実装、別ブランチ、submoduleの状態を確認する。再実装やreset/stashは自動で行わない。

## STEP 02B: 決定的な機能テスト
- PP1、BF16、block size=16、1 GPU。実際のメモリモデルからモデル重みと使用可能KV blocksを取得。
- 独立したprefix、複数リクエストのprefillが収容可能だがdecodeでKV blocksが不足する条件を作る。長いoutput、狭いHBM予算、同時到着。最初に少数・極小ケースで実行。各request単体は収容可能とする。
- 目標: preempt>0、swap_out>0、swap_in_bytes>0、全件完走。GPUに残るprefixだけを復元不要とするケースも検証。
- no-swap / prefix-tier-only / active-swapを同一入力で比較し、CPU不足fallback、GPU/CPU容量・ロック・block alignment、転送完了前の再利用/compute開始を確認。全件完走と無限再試行なしを確認。
- まずローカル実装の実際のシグネチャ・イベント形式を確認し、専用テストを追加。Q11の既存workerは参照に留める。
- 集計の最低限の確認:
```bash
python3 "$STEP/scripts/check_swaps.py" path/to/requests.csv --expected-requests 4 --expect swap
```
4は実際の件数に合わせる。集計だけでは正しさを証明できない。

## STEP 02C: concurrency sweep（機能確認後）
固定GPU数・VRAM・input/output length・token budget・prefix条件でC=1/2/4/8/16/32/64を起点とし、KV容量境界付近を細かく測定。PP2時は同じ物理GPU総数でDPとの比較も行う。Active KV需要/利用可能KV容量、preempt/swap回数、H2D/D2H bytes、転送サービス時間・待ち、TTFT/TBT/TPOT、完走数を記録。admission controlでswapが発生しない場合も結果として報告する。性能劣化は仮説であり、不利になる条件を強制的に作って一般化しない。

STEP 01の実測候補はH2D 425 / D2H 298 GB/s。STEP 02Bの正しさの検証では既存の転送設定を固定してよい。方向別帯域、実効固定遅延、実際の転送粒度はSTEP 04で妥当性確認する。
