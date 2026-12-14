# TTFT予測に基づくサーバ・ユーザマッチング

更新日: 2026-12-14 / 状態: match09b外部PP1予測器を実装、既存16件の再分析完了（Simulator未変更）

最新の作業記録は [PROGRESS.md](PROGRESS.md)、作業規則は [AGENTS.md](AGENTS.md)、
match09bの修正案・予測器設計は [MATCH09B_DESIGN.md](phase2-matching/MATCH09B_DESIGN.md) を参照。
実装・3方式比較・適用限界は [MATCH09B_RESULTS.md](phase2-matching/MATCH09B_RESULTS.md) に記録。

最新の進捗・実験番号は [Phase 2ロードマップ](phase2-matching/FOLLOWUP_EVALUATION.md) を参照。以下の2026-12-01初期計画は履歴として維持する。Strong queuingとEvictionの関係、およびmatch06cからmatch10への拡張方針は [トレードオフ整理](phase2-matching/EVICTION_QUEUEING_TRADEOFF.md) に記載。

## 研究目的

広域分散LLMサービングにおいて、GPU性能、KV Cache容量、PP構成、リクエストの状態からTTFTを事前予測し、ユーザに適した推論インスタンスを選択する。Phase 1では予測モデルの適用範囲・精度を独立したシミュレーションで検証し、Phase 2でそのモデルを用いたマッチングの有効性を評価する。

実機検証の正本:
- [TTFTモデル総括](https://github.com/kondotaichi/pp_realmachine_check/blob/main/TTFT_MODEL_REPORT.md)
- [STEP04 固定モデルと評価](https://github.com/kondotaichi/pp_realmachine_check/blob/main/STEP_04_TTFT_MODEL_VALIDATION/README.md)
- [旧STEP05 計画](https://github.com/kondotaichi/pp_realmachine_check/blob/main/STEP_05_SIMULATION_VALIDATION/README.md)

旧STEP05の管理方針を更新し、今後の計画・ToDo・実装・結果は本ディレクトリに集約する。実機側の既存成果物は変更しない。

## 基準モデル v1（固定）

等長・孤立同時到着、空の初期状態、TP=1、P=1/2、LがBを割り切り、L+OがKV blockに整合、prefix再利用・KV移送なし、非preemptionを主対象とする。単位はms。

- P: PP段数、B: 論理インスタンスごとのバッチトークン予算、K: 論理KV容量(tokens)
- C: 当該インスタンスへの同時到着数、L/O: 入力/期待出力長、i: 名目順位(1..C)

```
j_i = ceil(i*L/B)
b_i = min(B, C*L-(j_i-1)*B)
M = floor(K/(L+O))
T_prefill,i = alpha*b_i
T_weak,i = alpha*B/P*(j_i-1)
T_strong,i = gamma_P*(O-1)*floor((i-1)/M)
T_TTFT,i = T_prefill,i + T_weak,i + T_strong,i
```

alpha=0.0998899368393022、gamma_1=18.71322924878857、gamma_2=19.40387620230504 (ms/token)。M=0はモデル適用外として明示的に扱う。Mは名目収容数であり動的KV予約数ではない。

| 実機評価（STEP04） | PP1 R² | PP2 R² |
|---|---:|---:|
| Prefill makespan | 0.9913 | 0.9739 |
| 弱いQueueing（完全名目） | 0.6194 | 0.8461 |
| 強いQueueing（clean paired） | 0.9934 | 0.9716 |
| 総Server TTFT（clean） | 0.9836 | 0.8883 |

総Server TTFT MAEは149.00/374.49 ms。独立成分校正であり、総TTFTへの再fitなし。異種GPU、P>=4、連続到着、異長、既存KV占有への転用は未検証。弱い待ちとprefillの二重計上を避ける（stream makespanは個別prefillではない）。

## 既存リポジトリ調査（GitHub上のスナップショット）

基準: `experiment/sim-hack` @ `1e910194cd4ee68038a498425c92dea275aa64ab`（2026-12-01）。既存ブランチを保護するため本計画は `experiment/matching-system` に分離。Mac上のHEAD、未コミット差分、Docker/ASTRA-Sim実行可否は現時点で未確認。

| 既存資産 | 再利用方針 |
|---|---|
| `serving/__main__.py`, `serving/core/{scheduler,memory_model,router}.py` | 実行・スケジューリング・割当・容量の独立した比較対象 |
| `serving/core/{trace_generator,config_builder,graph_generator,controller}.py`, `astra-sim/` | プロファイルとトポロジを使う性能シミュレーション |
| `serving/core/request.py` | TTFT、到着時刻、preempt_count、e2e_ttft_ns等の計測元。CSV列とタイムスタンプ定義を要照合 |
| `serving/core/ttft_formula.py` | 2026-07-16の回帰ベースOfflineTtftFormula。今回のv1とは別物。変更しない |
| `configs/{cluster,model}/`, `workloads/` | 設定・入力形式を参照 |
| `scripts/docker-sim.sh`, `scripts/compile.sh` | 既存Docker/ASTRA-Simの起動・ビルド |
| `experiments/2026-10-11-q8-sim-validation/` | 既存PP1/PP2・実機照合のprepare/run/analyze設計を参考にする。校正条件は再利用前に確認 |
| `experiments/2026-11-13-experiment-check/re-evaluation/` | GH200×8のPP1/2・配置・CSV出力・run分離の参考 |
| 同上の `additional_evaluation_cpu_offload_and_fp8/` | 既存の追加評価。変更・再実行しない |

GPUプロファイル:
- GH200: `profiler/perf/GH200/meta-llama/Llama-3.1-8B-Instruct/bf16/tp1/` に attention/dense/per_sequence/skew/skew_fit CSVが存在。初期候補。
- 同モデルの `bf16-kvfp8/` も存在するが初期は使わない。
- RTX4090とRTXPRO6000には `meta-llama/Llama-3.1-8B`（Instructとは別のパス）が存在。variant/TP/モデル差を確認してから追加。
- RTX5090プロファイルはGitHubの `profiler/perf/` 直下には確認できない。実機係数をGH200へ適用した結果と独立再校正の結果を分離する。
- CSVはus、シミュレータ内部時刻はns、予測はms。プロファイルのmeta.yaml・sweep範囲と外挿警告を記録する。

## ディレクトリ構成（README以外は必要になった時点で作成）

```
experiments/2026-12-matching-system/
  README.md                  # 研究計画と進捗の正本
  model/                     # 外部予測器v1、校正係数、テスト
  phase1-validation/
    configs/                 # GPU/PP/ネットワーク/容量設定
    workloads/               # 等長バースト・固定割当・連続到着
    scripts/                 # prepare/run/calibrate/evaluate/plot
    provenance/              # SHA、submodule、環境、設定・入力ハッシュ
    results/                 # run_idごとのraw CSV/ログ/manifest
    analysis/                # 予測対照表、誤差、除外理由
    figures/
  phase2-matching/
    configs/
    workloads/
    scripts/                 # 選択アルゴリズム・候補別比較
    provenance/
    results/
    analysis/
    figures/
```

既存実験と同じ出力先を使わない。ASTRA-Sim生成入力も固有run_idで分離。大容量raw/traceはGitに登録せず、manifestと集計を保存する。既存ソース・プロファイルのコピーや絶対パス依存を避ける。

## 外部予測器の実装

`model/ttft_v1.py` の `predict_burst()` は各名目順位の3成分と総TTFT（ms）を返す。既定値は実機固定係数。独立校正値は引数で指定し、シミュレータ本体には依存しない。未対応PPやM=0、非整合入力は明示的に拒否する。

リポジトリルートからテスト:

```bash
python3 -m unittest discover -s experiments/2026-12-matching-system/model -v
```

Python 3.12環境で6テスト成功。これは式の実装検証であり、シミュレーション精度評価ではない。

## Phase 1: 予測精度の検証

初期8ケースの実行手順は [Phase 1A smoke README](phase1-validation/README.md) を参照。生成・実行・比較スクリプトは準備済みだが、実環境での実行は未実施。

### 1A 実行環境・単一論理インスタンス（最優先）

- [x] GitHub上で既存コード構成、基準ブランチ、プロファイルと既存実験を確認。
- [ ] Macの作業ツリー、Dockerマウント、ASTRA-Simビルド、submodule、未追跡ファイルを確認し、実行時の版を記録。
- [x] 外部予測器v1と境界テストを作る。i=1、CL=B/C>M、部分バッチ、M=0、P未校正を確認。
- [ ] 固定割当と空状態、prefix caching/KV移送/CPU offload無効、十分なmax_num_seqs、block=16、BF16/TP1の実行設定を作る。実効B/K、KV bytes/tokenとPP各段の容量制約を照合。シミュレータの出力からKを復元する場合は事前取得可能な初期容量のみ使う。
- [ ] C=1のP1/P2 smokeから開始。例: B=4096,L=1024,O=64、次にC=4/5でB境界、M=2の容量設定でC=2/3/5を確認。実効Kが設定と一致しない場合はケースを修正し記録する。
- [ ] K十分な単独prefill sweepでalpha、独立した固定M=2の出力長sweep/容量十分な対照からgamma_Pを事前校正。評価対象のTTFT・実測TPOT・実際のバッチサイズから係数を調整しない。校正と評価のcase IDを分離し、係数固定後にheld-out B/L/O/C/Kを評価。
- [ ] B=4096/8192/16384、L=1024/2048/4096、O=64/128/256/512/1024から必要な組を選び、CL/BとC/M両境界周辺を評価（最初から全組合せを走らせない）。
- [ ] sim TTFTとv1予測を照合。サーバ側TTFTとE2E TTFTを区別し、観測不足は記録。容量十分対照とのpaired差分でstrongを評価し、weak/strongを実際の排他的時系列と断定しない。モデルがsimの計算経路や割当を変更していないことを確認。

完了条件: PP1/2の独立実行結果、設定/容量/件数/時間の整合、実機固定係数と独立校正係数の精度比較、失敗/除外理由を含む比較表・図。

### 1B GPU数・トポロジ・負荷偏在

- [ ] 総GPU数G=2/4/8、P=1/2、インスタンス数G/Pで資源総数を揃える。各インスタンスのC/B/K/Pを使い、全GPU合計のKやCを各インスタンスに重複代入しない。
- [ ] 等長同時到着で固定割当（均等→70:30等の偏在）を作成。同一総リクエスト・総GPU・GPU性能条件でPP1/2を比較。
- [ ] GPUごとのAI利用可能VRAM、ネットワーク帯域・遅延を段階的に変更。まず同一拠点・同一ネットワーク、次に複数拠点・帯域/遅延sweep。ASTRA-SimのPP通信とrouter側WAN/KV通信を区別する。
- [ ] 異種GPU・異なるプロファイルを検証。P>=4は独立校正後の別条件とする。
- [ ] 構成別に予測精度、PP1/2間のTTFT差の符号・大きさ、残差とボトルネックの関係を評価。通信・予約待ちが残差に含まれても欠けた成分へ推測で配分しない。

完了条件: G=2/4/8の構成別精度と適用範囲を示し、予測が構成選択に有用かを分析する。

### 1C 状態依存・連続到着への一般化

- [ ] 連続到着、異なるL/O、既存KV占有、残りdecode長、待機/実行中reqを段階的に導入。
- [ ] 割当時点で取得可能な状態量と予測仮定を明確化し、nominalバッチ形成・残余容量/解放時刻をモデル化。v1とは別バージョンとして評価。
- [ ] prefix再利用、移送、WAN、CPU offload、FP8は必要に応じ独立条件で追加。既存論文評価は上書きしない。

## Phase 2: サーバ・ユーザマッチング

- [ ] 各候補インスタンス/PP構成の性能、空きVRAM、待機/実行中要求、KV再利用、通信コストから事前予測。実行不能候補は除外し、最小予測TTFTを選択する。
- [ ] 固定初期状態を候補ごとに複製して独立simで反実仮想比較し、最短sim TTFTをoracleとする。同時割当に起因する状態変化を反映し、選択後の情報を利用しない。
- [ ] nearest/local、round-robin、least-load、容量ベース等と同一ワークロード・資源で比較。最適選択一致率（tie規則を定義）、regret=選択実測TTFT−oracle TTFT、平均/P90/P95 TTFT、2秒以内割合（参照値）、スループット/TBT、選択計算時間を報告。
- [ ] 拠点間偏在・異種GPU・状態更新遅延・通信条件への頑健性を評価。Phase 1が未達の条件は探索扱いとする。

## 評価・再現性

- 全段階で MAE/RMSE/R²/bias（予測−sim）、n、失敗/除外数を報告。r²が未定義な定数ケースはNA。PP/G/K/C別に層別し、予測vs比較値散布図、残差、境界周辺を示す。
- 要求IDで照合可能なときのみ個別誤差を算出。名目順位と実admissionが異なる場合、バースト平均・順位分布の比較を区別する。preemptionや測定不能は削除だけで済ませず別集計。
- runごとにコードSHA、git status/diff、submodule、Docker image、実行コマンド、モデル/プロファイル、入力・設定hash、seed、実効K/B、時刻定義を保存。既存の論文結果は触らない。
- 予測器をsim TTFT算出式へ組み込まない。シミュレータでの適用検証は新たな実機検証ではない。

## Macでの開始確認（未実行）

既存cloneのルートで以下を確認。re-evaluation READMEではMacのcloneをDocker内の /app/LLMServingSim にマウントしている。既存コンテナのマウントが実際に対象cloneを指すことを確認する。

```bash
git status --short --branch
git rev-parse HEAD
git remote -v
git submodule status --recursive
docker ps -a --filter name=llmservingsim_sim_local
```

未コミット変更がある場合は勝手にstash/checkoutせず、必要に応じ別worktreeを使う。実機側のrepoは変更不要。次の作業は1Aの環境確認とsmoke実験の準備であり、本README作成時点で実験は未実施。
