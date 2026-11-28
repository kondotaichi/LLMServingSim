# Q11: GH200 Grace CPUへのKV Cacheオフロード 実装・検証レポート（中間）

作成日: 2026-10-11
状態: Phase 1〜3 実施済み（tok4x 条件を含む）。600件の本評価は未実行。

---

## 1. 目的

AI-and-RAN環境でVRAMが足りなくなったときの代替策として、GH200 Grace CPUメモリへのKVオフロードを評価する。
「CPUオフロードによるKV容量の拡大」と「提案方式（地域間KV移送＋PP）による計算負荷の分散」を比較できる状態にするのが目的。

## 2. 実験条件

| 項目 | 値 |
|---|---|
| GPU | GH200（HBM 96 GB/GPU） |
| LLMが使えるHBM | 23.89 GiB/GPU（RAN 75%。既存の `airan_ran75_fixed` と同じ値） |
| Grace CPUメモリ | 120 GB/GPU（`cpu_mem.mem_size`） |
| NVLink-C2C | 片方向 450 GB/s（感度用に 150 / 50 GB/s の構成も用意）、レイテンシ 2650 ns |
| モデル | Llama-3.1-8B-Instruct、BF16 weights / BF16 KV |
| スケジューラ | max-num-seqs 1024、max-num-batched-tokens 8192、chunked prefill、prefix caching |
| ワークロード | `03_geographical_offload_merit/workloads_ai_70_30`（hongo, seed1）の先頭N件 |
| ルーティング | NEAREST_KV（Local Only） |

構成ファイル: `configs/airan_ran75_c2c{450,150,50}_pp{1,2}.json`
（`04_proposed_method/configs/airan_ran75_fixed_pp*.json` から `cpu_mem` だけを変更したもの）

## 3. Phase 1：既存CPU Offloadのスモークテスト

既存の `--prefix-storage CPU` を、ran29_2 構成（HBM 67 GB）・peak 5x・120件で実行した。

- 正常に完了した（エラーなし）
- HBMに余裕がある構成なので、CPU tierからのヒットは18トークンのみ。TTFTはベースラインとほぼ同一（平均 50.83 → 50.96 ms）
- 結果: `analysis/phase1_smoke_summary.csv`

## 4. Phase 2：実装内容

すべて新しいフラグの裏に実装した。**デフォルト（フラグなし）では従来と完全に同じ動作になる**（§5.1で検証済み）。

### 4.1 追加したCLIフラグ

| フラグ | 内容 |
|---|---|
| `--kv-transfer-accounting {legacy,physical}` | `legacy`（デフォルト）は従来どおりの課金。`physical` はNVLink-C2Cを実際に流れるバイトだけを課金する |
| `--cpu-prefix-tier` | インスタンスごとのwrite-through CPU Prefix tier（容量 `cpu_mem.mem_size`）。`physical` が必須 |
| `--cpu-kv-swap` | プリエンプトされた実行中リクエストのKVをCPUへSwapする。`physical` が必須 |
| `--kv-offload-summary-output <json>` | インスタンス別の転送量・追い出し・プリエンプション・メモリピークの集計を出力する |

「完了済みPrefixのオフロード」（`--cpu-prefix-tier`）と「実行中KVのSwap」（`--cpu-kv-swap`）は別機能で、per-request CSVでも列を分けている。

### 4.2 `physical` モードの意味（従来の問題点の修正）

| 従来（legacy）の問題 | physical での扱い |
|---|---|
| GPU Prefix Cacheから捨てたエントリが、GPU→CPU書き込みとして課金される | 捨てるだけなので無料 |
| プリエンプション時にGPU KVを解放しないのに、再開時に全量の読み戻しが課金される | Swapなし: KVはGPUに残したまま待機（deferred）し、読み戻しは課金しない。Swapあり: 下記の4段階 |
| CPU tierへのwrite-through書き込み時間が計上されない | 非同期のGPU→CPUコピーとして課金する（計算とオーバーラップ） |
| CPUヒット分の読み戻しが、chunked prefillのチャンクごとに重複して課金される | 1回だけ課金する |
| バッチに入れなかったリクエストにもPrefixヒットのクレジットが残り、読み戻しも再計算も課金されない | バッチに入れなかった場合はクレジットを取り消す（全入力ヒットの場合は従来どおり保持） |
| 読み戻し先のGPUブロックがバッチ収容判定に含まれない | 収容判定に含める |
| H2DとD2Hが同じキューを使う（半二重） | 方向ごとに別キュー（全二重）。帯域は片方向の値 |

### 4.3 実行中KVのSwap（`--cpu-kv-swap`）

1. プリエンプト時に、KV全量を（ブロック単位に切り上げて）CPUへ保存する。GPU→CPUの書き込みが完了するまで、そのバッチの計算はブロックされる
2. GPU上の該当ブロックのロックを外して、回収可能にする（LRUで再利用される）
3. 再開時に、GPU上に残っているブロックを照合し、足りない分だけCPUから読み戻す
4. 読み戻しが完了するまで、そのバッチの計算（デコード再開）は開始しない

**CPUに空きがない場合**: まずCPU Prefix tierの未ロックのエントリをLRUで捨てて空きを作る。それでも足りなければSwapせず、KVをGPUに残したまま待機させる（`swap_fallbacks` として計上）。

### 4.4 KVの事前配置の統一

既存の実験では、各リクエストの再利用Prefix（`reuse_prefix_toks`）が到着時に自拠点のGPUへ無償で配置されていた（全方式で共通）。
CPU tierがある場合は、同じPrefixをCPU tierにも無償で配置する。過去にwrite-throughで書き込まれていた、という扱い。GPU側の配置条件は全方式で同一のまま。

### 4.5 変更ファイル

- `serving/__main__.py`: フラグ、整合性チェック、集計JSONの出力
- `serving/core/scheduler.py`: physical課金、Swap、クレジット取り消し、集計カウンタ、CSV列の追加
- `serving/core/memory_model.py`: `swap_out` / `swap_in`、CPUプールの共有容量、事前配置の複製、統計
- `serving/core/request.py`: Request属性の追加、`Batch.store_async`
- `serving/core/trace_generator.py`: `kv_store` 行（非同期のGPU→CPU）、D2Hキューの割り当て
- `serving/core/config_builder.py`: `duplex_cpu_link` 指定時に remote_mem の device 数を2倍にする
- `astra-sim/extern/graph_frontend/chakra/src/converter/llm_converter.py`: `kv_store` を、どの計算ノードの親にもならないMEM_STOREノードとして出力する（chakraサブモジュール内の変更）

per-request CSVに追加した列: `gpu_prefix_hit_tokens, cpu_prefix_hit_tokens, cpu_kv_load_bytes, preempt_count, swap_out_count, swap_out_bytes, swap_in_bytes`

## 5. 検証

### 5.1 既存実験への回帰テスト

Phase 1 の2ケース（変更前のコードで実行したもの）を、変更後のコードのデフォルト（legacy）で再実行して、per-request CSVを比較した（`scripts/compare_csv.py`）。

| ケース | 結果 |
|---|---|
| ran29_2, peak 5x, 120件, ベースライン | 既存の190列すべてで **完全一致** |
| 同上 + `--prefix-storage CPU` | 既存の190列すべてで **完全一致** |

追加7列以外の出力は変わっていない。既存の地域間KV移送とPPの経路は、フラグなしでは影響を受けない。

### 5.2 機能テスト（ran75, C2C 450, peak 10x, 60件）

legacy / physical / +tier / +tier+swap の4種類がすべて正常に完了した（`analysis/phase2_functional_summary.csv`）。
この負荷ではHBMが溢れないため、legacyとphysicalは完全に一致した。tierによる追加の書き込みは17 GBで、平均TTFTへの影響は +0.2 ms。

### 5.3 開発中に見つけて修正した不具合

- プロンプト全体がGPU Prefix Cacheにヒットするリクエストに対して、クレジット取り消しが毎回走り、永久にスケジュールされないデッドロックが起きた。全入力ヒットのクレジットは保持するよう修正した。
- この不具合による無駄なスケジューリング試行の繰り返しで、tierモードの実行速度が大きく落ちていたが、修正後は解消した。

## 6. Phase 3：小規模A/B（PP=1, C2C 450 GB/s, 200件）

結果: `analysis/phase3_ab_wave1_summary.csv`

| 負荷 | 方式 | 平均TTFT (ms) | p95 (ms) | p99 (ms) | 2秒SLO達成率 | 平均TPOT (ms) | スループット (tok/s) | CPUヒット (tok) | GPU追い出し (tok) | プリエンプション | GPU→CPU (GB) | CPU→GPU (GB) | ピークHBM (GB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10x | Local Only | 409.4 | 1648.9 | 2448.2 | 96.5% | 9.50 | 4405 | 0 | 305,344 | 0 | 0 | 0 | 25.65 |
| 10x | +CPU Offload | 409.0 | 1648.9 | 2447.7 | 96.5% | 9.49 | 4406 | 2,054 | 305,344 | 0 | 57.6 | 0.27 | 25.65 |
| 20x | Local Only | 728.6 | 2768.7 | 3186.2 | 86.0% | 12.04 | 4435 | 0 | 302,800 | 0 | 0 | 0 | 25.65 |
| 20x | +CPU Offload | 728.1 | 2768.7 | 3186.0 | 86.0% | 11.91 | 4439 | 22 | 302,800 | 0 | 57.6 | 0.01 | 25.65 |
| 30x | Local Only | 906.8 | 2987.6 | 3586.7 | 82.5% | 12.25 | 4424 | 0 | 302,608 | 0 | 0 | 0 | 25.65 |
| 30x | +CPU Offload | 899.4 | 2947.8 | 3586.5 | 82.5% | 12.19 | 4438 | 22 | 302,608 | 0 | 57.6 | 0.01 | 25.65 |
| 50x | Local Only | 1042.6 | 3230.0 | 3889.5 | 77.5% | 13.21 | 4425 | 0 | 302,480 | 0 | 0 | 0 | 25.65 |
| 50x | +CPU Offload | 1037.7 | 3216.2 | 3889.3 | 77.5% | 13.11 | 4437 | 22 | 302,480 | 0 | 57.6 | 0.01 | 25.65 |

- 「+CPU Offload + Swap」は全条件で「+CPU Offload」と完全に同一だった（プリエンプションが0件のため）。

#### tok4x 条件（入力・出力トークン4倍、peak 5x、200件、C2C 450 GB/s）

結果: `analysis/phase3_ab_tok4x_summary.csv`

| 方式 | 平均TTFT (ms) | p95 (ms) | p99 (ms) | 最大 (ms) | 2秒SLO達成率 | 平均TPOT (ms) | 平均E2E (ms) | スループット (tok/s) | CPUヒット (tok) | CPUヒット率 | GPU追い出し (tok) | プリエンプション | GPU→CPU (GB) | CPU→GPU (GB) | ピークHBM (GB) | ピークCPU (GB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Local Only | 22517.5 | 63982.1 | 77017.9 | 91789.2 | 20.5% | 8.30 | 31513.7 | 2083 | 0 | 0% | 2,777,552 | 0 | 0 | 0 | 25.65 | 0 |
| +CPU Offload | 22450.1 | 63810.6 | 76864.5 | 91573.8 | 20.5% | 8.29 | 31436.2 | 2087 | 21,000 | 0.67% | 2,777,552 | 0 | 231.6 | 2.76 | 25.65 | 80.0 |

- 「+CPU Offload + Swap」はこの条件でも「+CPU Offload」と完全に同一（プリエンプション0件）。
- トークン4倍で HBM 逼迫は大幅に強まった（GPU追い出し 約278万トークン、wave 1 の約9倍）。それでも CPU からの読み戻しは 21,000 トークン（Prefix要求の0.67%）にとどまり、平均TTFTの改善は −0.3%（−67 ms）、SLO達成率は変化なし。
- GPU→CPU の write-through は 231.6 GB（推定転送時間の合計 約0.69 s）に増えたが、非同期で計算と重なるため悪影響は見られない。CPU 使用量のピークは 80 GB で、Grace の容量上限には達していない（CPU側の追い出し 0）。
- TTFT が 22 秒台まで悪化している主因は、wave 1 と同じく計算能力不足による待ち行列（スループット 約2,080 tok/s で頭打ち）。

### 6.1 考察

1. **この条件（tok4x を含む）ではCPUオフロードの効果はほぼゼロ。** HBMは上限まで使われ、約30万トークンのKVがGPUから追い出されている。しかし、それらがその後再利用されることはほとんどない（CPUからの読み戻しは最大2,054トークン）。追い出されるKVの大半は、再利用されない完了済みリクエストのもの。
2. **TTFTの悪化は、計算能力の不足による待ち行列が原因。** スループットは負荷によらず約4,400 tok/sで頭打ちになっている。CPUオフロードはKV容量を増やすが計算能力は増やさないので、この悪化は改善できない。提案方式（別拠点への計算負荷の分散）で対処すべき領域であり、Q11への反論の根拠になる。
3. **write-throughのコストは小さい。** 57.6 GBのGPU→CPUコピーは計算とオーバーラップしており、TTFT・TPOTへの影響はノイズ程度（±1%以内）。
4. **Swapは発動しない。** このスケジューラはメモリが足りないときに新しいプリフィルの受け入れを止める（admission control）。実行中リクエストのプリエンプションは、デコード1トークン分も入らないときにしか起きない。

### 6.2 公平性の注意点（未解決）

現状の「再利用Prefixは到着時点でGPUに無償で配置済み」という前提は、Local Onlyに有利。
HBMが逼迫した実環境では、前回のターンのKVはHBMから追い出されていることが多く、Local Onlyは再計算、CPU OffloadはGraceからの読み戻しになるはず。CPUオフロード本来の利点はここに現れる。
CPUオフロードの効果の上限を示すために、「Prefixの事前配置をCPUのみにする」条件（CPU tierのないLocal Onlyは再計算になる）を追加することを提案する。追加の実装は小規模。

## 7. 未実装・近似している機能

- CPU→GPUの読み戻しは、バッチ全体の計算をブロックする。LMCacheのような層単位の非同期ロードと計算のオーバーラップはモデル化していないため、読み戻しの多い条件ではCPUオフロードに悲観的な結果になる
- C2Cは「ノードごと・方向ごとに1つのFIFOキュー」としてモデル化している。PP=2ではGH200 2台が1つのキューを共有するため、実機（GPUごとに独立したC2C）に比べてCPUオフロード＋PPには不利になる
- 帯域とレイテンシは、全ノードで先頭ノードの `cpu_mem` の値が使われる（既存の仕様）
- CPU側のルックアップやハッシュ計算のオーバーヘッドは含めていない
- LRUの順序はシミュレーション時刻ではなく実時間（`time.monotonic`）で決まる（既存の仕様）
- 地域間KV移送のステージング時間（297.8 GB/s）は、引き続きPython側で解析的に計算している。CPUオフロードの転送とはC2C帯域を共有しない（同時に使った場合は競合を過小評価する）
- ルータの容量判定はHBMだけを見ていて、CPU tierは考慮しない
- 転送時間の推定値（`h2d_est_ns` / `d2h_est_ns`）は「レイテンシ＋バイト数÷帯域」の解析値で、キュー待ちを含まない。実際の待ち時間はASTRA-Sim内でTTFTに反映されている
- TTFTの内訳に、読み戻し時間の専用の成分はまだない（GPU計算以外の残差に含まれる）
- legacyモードで知られている問題（読み戻しの重複課金など）は、回帰を避けるため修正していない

## 8. 600件の本評価のコマンド（未実行）

`scripts/run_q11_worker.sh <method> <peak 1-6> [c2c 450|150|50]`

| method | 内容 |
|---|---|
| `local_only` | PP=1, NEAREST_KV |
| `cpu_offload` | PP=1, + CPU Prefix tier |
| `cpu_offload_swap` | PP=1, + CPU Prefix tier + Swap |
| `pp_only` | PP=2, NEAREST_KV |
| `kv_redirect_pp` | PP=2, NEAREST_CAPACITY_MULTI_PRESSURE_KV_RESERVE（提案方式） |
| `cpu_offload_pp` | PP=2, + CPU tier + Swap（参考） |

全方式が `--kv-transfer-accounting physical` で実行されるので、既存の600件の結果（legacy）とは直接比較せず、全方式を再実行する前提。

実行例（シミュレータコンテナ内、リポジトリルートで実行）:

```bash
experiments/2026-10-11-q11-cpu-offload/scripts/run_q11_worker.sh local_only 5
```

```bash
experiments/2026-10-11-q11-cpu-offload/scripts/run_q11_worker.sh cpu_offload 5
```

```bash
experiments/2026-10-11-q11-cpu-offload/scripts/run_q11_worker.sh pp_only 5
```

```bash
experiments/2026-10-11-q11-cpu-offload/scripts/run_q11_worker.sh kv_redirect_pp 5
```

注意: PP=2 + physical モード（`pp_only` / `kv_redirect_pp`）と、提案方式のポリシーとの組み合わせは、まだ小規模テストを行っていない。本評価の前に、少数のリクエストでの動作確認が必要。

## 9. 次のステップ（案）

1. 「Prefixの事前配置をCPUのみ」とする条件を実装して、A/Bを実行する（CPUオフロードの効果の上限）
2. 帯域 150 / 50 GB/s での感度実験
3. PP=2 + physical、提案方式 + physical の小規模な動作確認
4. 600件の本評価

## 10. ファイル一覧

- `configs/` — GH200 C2C構成（PP1/PP2 × 450/150/50）
- `scripts/smoke.sh` — 小規模実行（`CONFIG`・`POLICY`・`DATASET` を環境変数で上書き可能。peakは `5:tok4x` 形式にも対応）
- `scripts/run_parallel.sh` — ジョブ指定ファイルに従って並列実行
- `scripts/spec_*.txt` — 実行したジョブの定義
- `scripts/summarize.py` — 指標の集計
- `scripts/compare_csv.py` — 回帰テスト用のCSV比較
- `scripts/run_q11_worker.sh` — 600件本評価用のワーカー
- `results_smoke/`, `logs_smoke/` — 実行結果とログ
- `analysis/` — 集計CSV
