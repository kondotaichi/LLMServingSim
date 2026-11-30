# STEP 08 — FP8 KV環境の容量制約評価

## 目的と範囲
KV CacheのFP8化で同時収容可能なKV量を増やしたとき、提案手法（地域間KV移送＋拠点内PP）の追加効果がどの程度残るかを確認する。
W8A8重み・Activation量子化の性能や精度は別評価とする。Q0/Q1の重みはいずれもBF16。

| 構成 | weight dtype | KV cache dtype | profile variant | 全モデルKV bytes/token |
|---|---|---|---|---:|
| Q0 | bfloat16 | auto (BF16) | bf16 | 131072 |
| Q1 | bfloat16 | fp8 | bf16-kvfp8 | 65536 |

Miyabi実測bundle（GH200、Llama-3.1-8B-Instruct、vLLM 0.26.0、TP1、最大8192 batch tokens/128 sequences、KV範囲16384）を使用。
Q1は2026-11-29測定。samplerはvLLM 0.26.0のcapture対象外のため、BF16対照と同じ32行の既存fallbackを補完した。FP8で実測したsamplerとはみなさない。実測行およびdense、attention、skew、skew_fitは変更しない。
1ページ16 tokens、KVページ容量はQ1で半分、同一VRAM予算下ではKVトークン収容能力が約2倍になる。PP2では各rankの容量はさらに半分。重みは減らない。定量値はsimの容量式であり、スケール等の追加メモリや推論品質は未評価。

## 第一段階（8 run）
既存のPeak 6x（600件、seed1、東京4＋鹿児島4 GPU、RAN 75%、23.89425 GiB/GPU、50% warm prefix想定）を維持。
Q0/Q1 × local_only、pp_only、kv_redirect_only、kv_redirect_pp の4手法。CPU Prefix/Active Swapは使用しない。Q0も同じコード/入力条件で測り直す。router admission multiplier=1。
既存STEP05からbatch上限8192、max_num_seqs=1024、APN bandwidth 10.7 Gbps、固定伝搬300500 ns、KV staging 297.8 GB/s・2650 nsを継承。
実測profileのsequence上限128を超えるlookupは外挿となる点に注意。

## 実行
Macのrepo rootでpull後に既存Docker環境へ入る（コンテナ内からgit pullしない）。

```bash
git pull --ff-only origin experiment/sim-hack
docker run --rm -it --pull never -v "$(pwd):/app/LLMServingSim" -w /app/LLMServingSim llmservingsim-sim:local bash
```

コンテナ内:
```bash
BASE=experiments/2026-11-13-experiment-check/additional_evaluation_cpu_offload_and_fp8
S="$BASE/STEP_08_FP8_EVALUATION"
python3 "$S/scripts/evaluate.py" check
python3 "$S/scripts/evaluate.py" run --seeds 1 --max-parallel 4 --dry-run
python3 "$S/scripts/evaluate.py" run --seeds 1 --max-parallel 4
```

checkでは実際のprofile loader、sampler/lm_head lookup、PP1/PP2のKV容量、全モデル分のmigration bytes/tokenを確認してからrunに進む。
各runは results/vram_23.89425/q0|q1/seed1/<method> に独立保存。完了したworkerから次へ進む。既存結果は上書き不可。失敗時にrun.logを確認し、失敗条件のフォルダを別名で保全し、--precisions/--methods/--seedsで該当条件のみ再実行する。

Mac側で集計（matplotlibを利用可能な環境で）:
```bash
S=experiments/2026-11-13-experiment-check/additional_evaluation_cpu_offload_and_fp8/STEP_08_FP8_EVALUATION
python3 "$S/scripts/evaluate.py" analyze --seeds 1
A="$S/analysis/vram_23.89425/seeds_1"
cat "$A/by_seed.csv"
open "$A/fp8_ttft.png"
```

600 unique requests、入力fingerprint、GPU容量上限、設定、profile/input hashの一致、migration bytes/tokenを確認。
ゼロ時間のlocal seed記録は実際に課金されたKV転送と区別する。TTFT、Router capacity wait、残りTTFT、TBT、SLO、throughput、hit、移送量を保存し、precision間・手法間の対応seed差を出力。seed SDは複数seedの場合のみ。
従来のCPU offload結果は変更しない。

## 第二段階（必要な場合のみ）
FP8によってVRAM待ちがほぼ解消した場合、メモリ予算を減らす感度分析で容量制約を再現する。予算は第一段階の実測結果から選ぶ（例: `--vram-gib 20`）。GH200の演算・帯域を維持した容量感度分析であり、別GPU実機再現ではない。Q1でも容量待ちが再発し、提案手法が有効となる条件があるかを検証する。同一予算・同一seedで比較し、必要な条件だけseed2/3へ拡張する。
W8A8（Q2/Q3）は実測bundleが揃ってから別途評価する。

## 状態
プロファイル受入と比較スクリプト準備済み。シミュレーション未実施。実環境上でcheckと8 runを実行後、REPORT.mdで結果・制約を記録する。
