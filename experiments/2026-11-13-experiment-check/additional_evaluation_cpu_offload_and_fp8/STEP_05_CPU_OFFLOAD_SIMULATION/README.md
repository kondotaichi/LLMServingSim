# STEP 05 — Peak 6x統一条件でのCPU Offload比較

## 目的

STEP 04B/Cでは600件の完走、Active SwapのD2H/H2D、CPU seedのH2Dを確認した（2026-11-30のローカル実行ログ）。本STEPでは同一修正版シミュレータ・入力・物理GPU容量で、従来6手法とCPUオフロード条件を比較する。TTFTを主指標とし、特定手法の劣位を前提としない。

## 本評価：13手法 × 3 seeds = 39 run

| 方法 | PP | Admission倍率 | Prefix配置 | Active Swap |
|---|---:|---:|---|---|
| local_only | 1 | 1.0 | GPU | off |
| pp_only | 2 | 1.0 | GPU | off |
| redirect_cold | 1 | 1.0 | 従来のcold redirect | off |
| redirect_cold_pp | 2 | 1.0 | 従来のcold redirect | off |
| kv_redirect_only | 1 | 1.0 | 従来のKV移送 | off |
| kv_redirect_pp | 2 | 1.0 | 従来のKV移送 | off |
| local_only_swap | 1 | 1.0 | GPU | on |
| kv_redirect_pp_swap | 2 | 1.0 | 従来のKV移送 | on |
| local_cpu_seed | 1 | 1.0 | CPU read-only bank | off |
| local_relaxed_recompute_125 | 1 | 1.25 | GPU | off |
| local_relaxed_swap_125 | 1 | 1.25 | GPU | on |
| local_relaxed_recompute | 1 | 1.5 | GPU | off |
| local_relaxed_swap | 1 | 1.5 | GPU | on |

- Peak 6x、GH200 8台、RAN75%、AI VRAM 23.89425 GiB/GPU、BF16、既存の600件/seed、seed1/2/3、B=8192、block=16、max_num_seqs=1024。PP2は拠点内。同じ既存入力、配置、通信パラメータ（APN固定300500 ns、10.7 Gbps、staging 297.8 GB/s、2650 ns）。
- CPU–GPU転送はSTEP04と同じ等価350.5 GB/s＋2650 ns。方向別実測値そのものではない。GPU物理容量はAdmission倍率に関係なく固定。
- 1.25と1.5のSwap/Recomputeペアを両方報告し、事後的に悪い条件だけを選ばない。緩和はNEAREST_KVのみ対応。Strict Swapが未発動なら、その事実を記録する。
- CPU Prefix OffloadはSTEP04Cのoracle warm-prefix CPU-only seed（到着後のAdmission時、write-throughなし）。保存容量増加による長期再利用効果とは区別する。
- CPU seedとActive Swapの混在やCPU seedでの地域間移送は検証未完了なので対象外。移送ありの提案手法に緩和フラグを流用しない。PP2とCPU offloadの併用は後述の追加条件で独立に確認する。
- max seq 128超およびattention profile範囲外は外挿の可能性がある。実機E2E未検証、CPU転送と地域間stagingの競合未モデル化。

## 実行（既存Dockerコンテナ、repo root）

まず最新のブランチを取得。既存未コミット変更があるなら保全してからpull（強制resetしない）。
実験コードを固定し、STEP05が完了するまでコードを変更しない。既存結果には上書きしない。

```bash
BASE=experiments/2026-11-13-experiment-check/additional_evaluation_cpu_offload_and_fp8
S="$BASE/STEP_05_CPU_OFFLOAD_SIMULATION"
python3 "$BASE/scripts/check_step04bc.py"
python3 "$BASE/scripts/check_step04bc_swap_resume.py"
python3 "$BASE/scripts/check_step04bc_cpu_summary.py"
python3 "$S/scripts/run.py" --seeds 1 2 3 --max-parallel 4 --dry-run
python3 "$S/scripts/run.py" --seeds 1 --max-parallel 4
python3 "$S/scripts/analyze.py" --seeds 1
python3 "$S/scripts/run.py" --seeds 2 3 --max-parallel 4
python3 "$S/scripts/analyze.py" --seeds 1 2 3
```

上記はseed1の13 runを先に確認する手順。問題なければ残り26 runを4並列のキューで実行する。1 runが終了すると次のrunを開始する。全39 runを一度に実行する場合は `run.py --seeds 1 2 3 --max-parallel 4`（上記のseed別実行とは排他的に選択）。
失敗した場合は該当ディレクトリのログを確認して保全・退避し、`--seeds N --methods NAME` で失敗条件のみ再実行。成功結果を上書きしない。

## 集計

`analysis/seeds_1_2_3/`:
- by_seed.csv、by_method.csv（平均・標本SD）、paired_comparisons.csv
- mean_ttft.png/pdf（Router容量待ちと残余、seed間標本SD）、ttft_cdf.png/pdf（各seedの経験CDFの等重み平均）
- provenance.json（コード、submodule、プロファイル、入力ハッシュ）

各条件600件/seed、同一ID・入力/出力長・元送信時刻、コード/submodule/profile、PP別入力ハッシュ、GPU/CPU容量上限を確認。CPU transfer bytes、swap/recompute、GPU/CPU hit tokens、観測されたmechanismを記録する。旧`prefill_requested_tokens`は未ヒット等が欠落し得るので、実際の全prompt tokensを別途計算する。replay時のhit counterはヒット率と断定しない。
CPU読み戻しまたはSwapが未発動でも正しく完走した条件は報告するが、機構の有効性を観測したとは扱わない。TTFT 2秒とTBT 200msは参照値。
図はmatplotlibが必要。入っていない場合は集計のみ `--no-plots` としてホストで後から図を生成可能。

## 追加条件（PP + CPU Offload）

PP1で検証した機構をPP2で組み合わせる場合、seed1の3 runを先に確認する。

```bash
python3 "$S/scripts/run.py" --seeds 1 --methods pp_cpu_seed pp_relaxed_recompute pp_relaxed_swap --max-parallel 3
python3 "$S/scripts/analyze.py" --seeds 1 --methods pp_only pp_cpu_seed pp_relaxed_recompute pp_relaxed_swap
```

PP2 CPU bankはシミュレータのインスタンス単位CPU容量/転送キューを用いる近似。未検証のPP2条件は主評価とは分ける。seed1で完走・容量・転送を確認できた場合に限りseed2/3へ展開。CPU PrefixとSwapの同時有効化は行わない。

## 状態

スクリプト準備。本STEPのシミュレーション結果は未取得。旧STEP04/04B/04C、既存再評価、FP8関連の成果物は変更しない。
