# Q8: シミュレータ妥当性検証（単一GPU / PP=2 / APN経由KV移送）

結果と解釈は [`report.md`](report.md) を参照。

## 構成

```
data/measured/
  pp2/pp2-benchmark.csv                      PP=2 正式実測（2026-10-11、リクエスト単位 450行）
  kv/                                        KV移送 正式実測（2026-10-11、110リクエスト）
  phase9-ba-tcp-settle1-v2-breakdown-20261008-213835/
                                             10/8の同一手順（測定再現性・LMCacheログ確認用）
  superseded/                                前版の手転記暫定値（集計には未使用）
scripts/
  prepare.py      ワークロード・クラスタ設定・ケース一覧（results/cases.csv）を生成
  run_case.sh     1ケースを実行（シミュレータコンテナ内）
  run_all.sh      全ケース実行（PP校正の2パスを含む）
  calibrate_pp.py c=1行だけでPP段間の実効遅延を校正
  analyze.py      誤差集計・表・図・整合性チェック
configs/ workloads/                          生成物
results/sim/{pp,kv}/*.csv                    シミュレータのリクエスト単位出力
results/tables.md, results/*.csv             比較表・誤差集計
results/integrity.md                         実測データの整合性チェック
figures/*.png                                散布図・誤差ヒートマップ・KVサイズ対転送時間
```

## 実行手順

すべてリポジトリルートで実行する。シミュレータは Linux 版 ASTRA-Sim を使うため、コンテナ内で実行する。

1. シミュレータコンテナを起動する（未起動の場合。対話シェルが開く）

```bash
./scripts/docker-sim.sh
```

2. 全ケースを実行する（ホスト側から実行。末尾の引数は並列数、約4分。PPは `max_num_seqs=8`、`max_num_batched_tokens=8192`、prefix caching 無効で実行される）

```bash
docker exec -w /app/LLMServingSim -e FORCE=1 llmservingsim_sim_local bash experiments/2026-10-11-q8-sim-validation/scripts/run_all.sh 10
```

3. 集計と作図を行う（ホスト側。Python 3 + pandas / matplotlib が必要）

```bash
python3 experiments/2026-10-11-q8-sim-validation/scripts/analyze.py
```

4. 単体テストを実行する（ファイル単位で実行すること。一括実行すると既存のスタブ干渉で収集エラーになる）

```bash
docker exec -w /app/LLMServingSim llmservingsim_sim_local python3 -m pytest -q tests/test_kv_source_staging.py
```

```bash
docker exec -w /app/LLMServingSim llmservingsim_sim_local python3 -m pytest -q tests/test_lookup_extrapolation.py
```

## 入力データを差し替える場合

既定では `data/measured/pp2/pp2-benchmark.csv` と `data/measured/kv/` を読む。別のデータを使う場合は、環境変数と引数で指定する（パスはリポジトリルートからの相対パスで、コンテナから見える場所に置くこと）。`<PP2_CSV>` と `<KV_DIR>` は実際のパスに置き換える。

PP CSVの必須列: `input_tokens, concurrency, repeat, request_index, ttft_ms, tpot_ms, e2e_ms, completion_tokens, status`。KVディレクトリには `all-requests.jsonl` が必要。

```bash
docker exec -w /app/LLMServingSim -e FORCE=1 -e PP_MEASURED=<PP2_CSV> -e Q8_KV_DIR=<KV_DIR> llmservingsim_sim_local bash experiments/2026-10-11-q8-sim-validation/scripts/run_all.sh 10
```

```bash
Q8_KV_DIR=<KV_DIR> python3 experiments/2026-10-11-q8-sim-validation/scripts/analyze.py --pp-measured <PP2_CSV>
```

## 個別ケースの直接実行例

KV移送の事前値ケースを1つ実行する例（コンテナ内、リポジトリルート）。`--no-kv-source-staging` は今回追加したフラグ。

```bash
python3 -m serving \
  --cluster-config experiments/2026-10-11-q8-sim-validation/configs/kv_pp1_rtx4090.json \
  --dataset experiments/2026-10-11-q8-sim-validation/workloads/kv_kv_apriori.jsonl \
  --num-reqs 22 \
  --max-num-seqs 4 \
  --max-num-batched-tokens 2048 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --apn-fixed-propagation-ns 294000 \
  --kv-staging-bandwidth-gbytes-per-s 24.03 \
  --kv-staging-latency-ns 0 \
  --no-kv-source-staging \
  --output /tmp/kv_apriori.csv
```
