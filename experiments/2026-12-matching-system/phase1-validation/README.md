# Phase 1A — single-instance smoke test

状態: 実行スクリプト準備済み、実シミュレーション未実行。

## 条件

GH200 / Llama-3.1-8B-Instruct / BF16 / TP1 / P=1,2 / B=4096 / L=1024 / O=64 / block=16 / max_num_seqs=128。各ケースは空の単一論理インスタンス、全要求時刻0、RR、prefix cache無効、KV移送なし、CPU prefix tier/active swap無効。PP通信は既存設定の16 GB/s, 20000 ns（両Pで同一の設定）。今回のネットワーク値は感度評価前の仮固定値であり、実機校正ではない。

| 名目条件 | C | M | K [tokens] |
|---|---:|---:|---:|
| none | 1 | 8 | 8704 |
| weak | 5 | 8 | 8704 |
| strong | 3 | 2 | 2176 |
| both | 5 | 2 | 2176 |

Pごとに4ケース、計8ケース。弱い／強いの分類は v1 の名目境界であり実際の発生を保証しない。Kは実効容量を固定する比較であり、同一物理VRAMでのPP比較ではない（Phase 1Bで実施）。容量調整には既存MemoryModelの初期weight/get_kvを利用し、シミュレーションTTFT・実行後の統計は使わない。重量＋KV容量からper-rank VRAMを決定し、再構築した初期allocatorでblock整合Kを照合する。

profile meta: vLLM 0.26.0, BF16 TP1, B sweep最大8192, max_num_seqs=128。samplerはvLLM 0.19.0由来の互換データという制約あり。

## Macで実行

既存cloneで専用ブランチを取得し、作業ツリーがcleanであることを確認してから切り替える。既存コンテナが対象cloneを /app/LLMServingSim にマウントしていることを確認する。

コンテナが起動済みの場合はホストのリポジトリルートで次を実行する。

```bash
docker exec -w /app/LLMServingSim llmservingsim_sim_local python3 experiments/2026-12-matching-system/phase1-validation/scripts/smoke.py prepare smoke01
docker exec -w /app/LLMServingSim llmservingsim_sim_local python3 experiments/2026-12-matching-system/phase1-validation/scripts/smoke.py run smoke01 --only pp1_none
docker exec -w /app/LLMServingSim llmservingsim_sim_local python3 experiments/2026-12-matching-system/phase1-validation/scripts/smoke.py run smoke01
docker exec -w /app/LLMServingSim llmservingsim_sim_local python3 experiments/2026-12-matching-system/phase1-validation/scripts/smoke.py analyze smoke01
```

最初の1ケースの完走とログを確認してから残りに進む。既存campaignを上書きしない。runで試行済みのケースはスキップし、失敗の再試行には新しいcampaign名を用いる。timeoutの既定値は600秒。ログ内の旧式CPU退避（schedule_baseのEviction of the request）はpreempt_countが増えないため別途検出する。preemption/swap疑いは診断扱い。CPU offloadを有効にするフラグは設定しないが旧式退避経路そのものを改変しない。

## 保存先

phase1-validation/results/<campaign>/ 内に cases.json、provenance/、ケース別の cluster.json、workload.jsonl、requests.csv、run.log、attempt.json。analysis/comparison.csv/json、metrics.json、failures.json。結果はrawのためgitignoreし、必要な要約を別途記録する。予測はsimulator_ttft_ns (GPU arrival to first-token-ready) と比較し、E2Eとは区別。TTFTのnsからmsへの変換、件数、ID重複、入力出力、到着、実効Bを検査。名目順位の比較は分布に限定する。R²は少数ケースの診断値でありこれだけで有効性を結論づけない。

## 校正について

smokeは実機固定alpha/gammaのみで実行する。GH200独立校正はこの8ケースを使用しない別campaignで行う。次に純prefill sweepからalpha、M=2で独立O sweepの容量十分対照との差（queue proxy）からgammaを求める。非preemptionでない場合は校正に使用しない。校正後にheld-out条件で比較し、総TTFTへのfitは行わない。

## テスト

```bash
python3 -m unittest discover -s experiments/2026-12-matching-system/model -v
python3 -m unittest discover -s experiments/2026-12-matching-system/phase1-validation/scripts -v
```

モデル6件、smokeのケース生成・FakeMemoryでの容量計算・合成CSV相当の比較テスト2件がPython 3.12で成功。実際のMemoryModel初期化・ASTRA-Sim実行はMac Dockerで要確認。

## smoke02 初期結果（2026-12-01、ユーザ実行報告）

8/8完走、失敗・preemption・swap・legacy evictionなし。RTX5090固定係数のGH200に対するMAEはPP1 497.78 ms、PP2 488.45 ms、R²は−24.20 / −23.28。全ケース過大評価。各Pでnone→weak→strong→bothの順序は一致。4ケースずつの探索結果であり一般化の根拠にはしない。

## GH200独立校正（calibrate.py）

smoke02は既に観測済みの探索・診断セット。独立校正の18ケースには含めず、校正後に再比較する。正式な未観測評価は次の別campaignで実施する。alphaはC=1、L=512/2048/4096、O=16の純prefill serviceに対し原点通過最小二乗でPP1/2共通係数を求める。P別係数も診断用に記録。gammaはC=4、L=1024、B=4096、O=128/256/512、M=2とM=8の対照差（平均queueing_before_ttft）を用い、平均波数0.5を掛けたO−1に対する原点通過fitをP別に行う。総TTFTにはfitしない。非clean・非正の校正観測はエラーとして扱う。

Docker内でリポジトリルートから:

```bash
python3 experiments/2026-12-matching-system/phase1-validation/scripts/calibrate.py prepare gh200cal01
python3 experiments/2026-12-matching-system/phase1-validation/scripts/calibrate.py run gh200cal01
python3 experiments/2026-12-matching-system/phase1-validation/scripts/calibrate.py fit gh200cal01
python3 experiments/2026-12-matching-system/phase1-validation/scripts/calibrate.py evaluate gh200cal01 --target smoke02
```

校正値・観測点は coefficients.json、再比較は evaluation_smoke02.json に保存。実機の固定係数は不変。校正スクリプトの構文と18ケース条件・fit関数・係数指定をPythonで確認済み、実シミュレーション未実行。

## GH200校正後のsmoke02結果（2026-12-01、ユーザ実行報告）

alpha=0.02032981640625、gamma1=5.651123858713064、gamma2=5.676767775784311 ms/token。O=512低容量条件は両PPでlegacy evictionが各1回発生したため、O=128/256の共通cleanペアだけでgammaを暫定校正。純prefillは6ケース全て採用。

| P | R² | MAE [ms] | RMSE [ms] | bias [ms] |
|---|---:|---:|---:|---:|
| 1 | 0.9799949234 | 12.0643 | 17.0925 | 12.0643 |
| 2 | 0.9877699697 | 11.1377 | 13.4732 | 7.1576 |

[校正後の散布図](figures/smoke02_calibrated_fit.png)・[比較データ](figures/smoke02_calibrated.csv)（ユーザの出力から転記、8バースト平均）。作図: python3 phase1-validation/scripts/plot_smoke.py（本実験ディレクトリから、Matplotlibが必要）。これは観測済み探索ケースであり、新規評価の代替ではない。

## 係数固定の未観測条件（heldout.py）

| B | L | O | 低KでのM | 高KでのM |
|---:|---:|---:|---:|---:|
| 2048 | 512 | 128 | 2 | 7 |
| 8192 | 2048 | 64 | 3 | 7 |
| 8192 | 1024 | 256 | 3 | 11 |

各条件でPP1/2×4名目領域、計24ケース。none/strongとweak/bothはそれぞれ同じCでKだけ変える対照。smoke02・校正ケースと同一条件なし。B=8192はGH200プロファイルのsweep上限以内。既存係数をコピーしてhash固定し、再fitせず、失敗・非cleanも別に集計する。

Docker内のrepo rootで:

```bash
python3 experiments/2026-12-matching-system/phase1-validation/scripts/heldout.py prepare gh200held01
python3 experiments/2026-12-matching-system/phase1-validation/scripts/heldout.py run gh200held01
python3 experiments/2026-12-matching-system/phase1-validation/scripts/heldout.py analyze gh200held01
```

24ケースの重複検査、名目Queueing領域と集計関数の確認済み。実シミュレーション未実行。

## GH200未観測24ケースの結果（2026-12-01、ユーザ実行報告）

全24ケース完走、非clean・失敗とも0。gh200cal01の係数固定、再fitなし。バースト平均の評価。

| PP | n | R² | MAE [ms] | RMSE [ms] | Bias [ms] |
|---|---:|---:|---:|---:|---:|
|1|12|0.9963349066|17.173482|23.875794|10.590668|
|2|12|0.9966136484|18.626862|23.058440|3.909794|

| Category | PP1 MAE | PP2 MAE | PP1 Bias | PP2 Bias |
|---|---:|---:|---:|---:|
|none|5.1023|6.7686|-4.5513|-6.7686|
|weak|8.6127|18.9509|-8.0650|-18.9509|
|strong|20.0871|18.4626|20.0871|18.4626|
|both|34.8918|30.3254|34.8918|22.8960|

各カテゴリn=3。高い全体R²は負荷範囲の広さにも依存する。単一GH200論理インスタンス・等長同時到着・同一通信条件に限定してv1を支持。強い待ちの正bias、弱い待ちの負biasを今後も観測する。O=512の非clean校正条件への適用や異種GPUは未検証。raw CSVはMacにあり、個々の点を推測せず下記で作図する。

Macのrepo root（Matplotlibが必要）:

```bash
python3 experiments/2026-12-matching-system/phase1-validation/scripts/plot_heldout.py gh200held01
```

次: Phase 1B。G=2/4/8、P=1/2のG/Pインスタンスに固定割当。各論理インスタンスの局所C/B/K/Pで予測し、同一総GPU数・同一per-GPU VRAM・同一総ワークロードで比較。先に均等、次に偏在。GPU台数効果と通信条件効果は分離する。なおG=2/P=2は1インスタンスの対照。予測式およびGH200係数は固定。

## Phase 1B-1: 均等割当 / 総GPU数固定

GH200 BF16 TP1、B=4096/L=1024/O=64、prefix reuse・移送なし。G=2/4/8、P=1/2、単一ノード内G/P論理インスタンス、RR固定。ノード内CPUメモリ128 GiB、297.8 GB/s、PPリンク16 GB/s/20usはPhase1Aと同じ。地理・WANは未導入。

各Gに対して総要求数 C=2G,4G,6G（全時刻0）。GPU当たりVRAMはPP1のM=3または8相当（重み+KV bytes）に設定し、PP2でも同一物理容量に維持。PP2の実効KはMemoryModelで再計算し、PP1と同じKを強制しない。G×P×容量×負荷の計36ケース（18比較ペア）。PP1局所C=2/4/6、PP2局所C=4/8/12。

予測器は各インスタンスの局所C/B/K/Pで計算。事前RR割当と出力ID/instance IDを照合し、全インスタンスの要求数で加重した平均（均等なのでインスタンス平均と同じ）を算出。legacy evictionの帰属が不明ならケース全体を非clean扱い。予測によるPP選択と独立simの最小平均TTFTの一致ならびにregretを18ペアで比較（両側cleanのみ、同値はPP1優先）。

Docker内:

```bash
python3 experiments/2026-12-matching-system/phase1-validation/scripts/multi.py prepare gh200multi01
python3 experiments/2026-12-matching-system/phase1-validation/scripts/multi.py run gh200multi01 --only g2_m3_c4_pp1
python3 experiments/2026-12-matching-system/phase1-validation/scripts/multi.py run gh200multi01
python3 experiments/2026-12-matching-system/phase1-validation/scripts/multi.py analyze gh200multi01
```

results/gh200multi01/analysis/ に comparison.csv / instances.csv / pp_pairs.csv / metrics.json を保存。固定係数・profile hashを検査。モデル本体と既存実験の出力は変更なし。ケース生成・mock memoryでの容量公平性・合成CSVでのRR割当検査は成功。実sim未実行。


## Phase 1B 結果（2026-12-01、ユーザ実行報告）

36/36完走、非clean/失敗0。固定係数でケース平均を評価。

| PP | n | R² | MAE [ms] | RMSE [ms] | Bias [ms] |
|---|---:|---:|---:|---:|---:|
|1|18|0.990935|5.778603|7.821504|-2.463764|
|2|18|0.902543|4.887533|5.805074|-4.887533|

PP選択18/18一致、mean regret 0 ms。ただし実際に両PPが選ばれたかは内訳を確認するまで未確定。集計値はユーザ報告に基づく。個別データはMacのresultsに存在。

Mac repo rootで（Matplotlibが必要、Dockerでも導入済みなら可）:

```bash
python3 experiments/2026-12-matching-system/phase1-validation/scripts/plot_multi.py gh200multi01
```

analysis/predicted_vs_simulated.png、pp_selection.pngを保存し、oracle/predictedのPP別選択数を出力する。

## Phase 1C: 固定負荷偏在

8 GPU、48要求、PP1/2、PP1換算M=3/8、B=4096/L=1024/O=64、固定係数。均等[6,6,6,6,6,6,6,6]、中[12,12,4,4,4,4,4,4]、強[18,18,2,2,2,2,2,2]をPP1のホームGPU負荷とし、PP2では隣接2GPUの負荷を合算する。全12ケース。NEARESTに事前指定IDを渡すだけで、リダイレクト・KV移送なし。予測に実測割当を流用せず、事前割当との一致を検査する。ケース平均は要求数加重。非cleanは別扱い。通信設定はPhase 1Bと同一。実sim未実行。

```bash
python3 experiments/2026-12-matching-system/phase1-validation/scripts/skew.py prepare gh200skew01
python3 experiments/2026-12-matching-system/phase1-validation/scripts/skew.py run gh200skew01 --only moderate_m3_pp1
python3 experiments/2026-12-matching-system/phase1-validation/scripts/skew.py run gh200skew01
python3 experiments/2026-12-matching-system/phase1-validation/scripts/skew.py analyze gh200skew01
python3 experiments/2026-12-matching-system/phase1-validation/scripts/plot_multi.py gh200skew01
```


## Phase 1C 結果（ユーザ実行報告）
12/12完了、非clean/失敗0。PP1 R²=0.997140、MAE=10.7848 ms、bias=-8.3373 ms。PP2 R²=0.800015、MAE=17.4724 ms、bias=-17.4724 ms。PP選択6/6、oracle PP1=1/PP2=5、regret=0。R²の比較は分布幅に依存。

## 成分別診断
既存ログの prefill_service_ns と queueing_before_ttft_ns は直接観測。弱/強の内訳は直接観測されない。最初に既存の各インスタンスで予測Prefill・弱/強合計と観測値を比較し、TTFTの加法閉包を確認する。次に各局所C・P・Kの重複を除いた単一インスタンスの対照実験を用意。同じB/L/O/C/PでKのみ変更し、referenceでは全要求の最終長を収容するK以上を確保する。reference queueを弱い待ちの操作的推定量、target queue - reference queueをKV容量制約による増分と定義。相互作用を含む差分であり、各リクエストの待ちの厳密な因果分解ではない。負の差分も保存。係数固定、非cleanペアは除外、Prefill差も出力。単一インスタンスのtargetと元の複数インスタンスの観測を比較可能。

```bash
python3 experiments/2026-12-matching-system/phase1-validation/scripts/components.py existing gh200skew01
python3 experiments/2026-12-matching-system/phase1-validation/scripts/components.py prepare gh200comp01 --source gh200skew01
python3 experiments/2026-12-matching-system/phase1-validation/scripts/components.py run gh200comp01
python3 experiments/2026-12-matching-system/phase1-validation/scripts/components.py analyze gh200comp01
```

既存のanalysis/components.csv・component_metrics.json、および対照実験のanalysis/control_components.csv・component_pairs.csv・component_metrics.jsonを生成。実sim未実行。


## 全キャンペーン・全ケースの結果レポート

Docker内（Python 3.10+、Matplotlib）:
```bash
python3 experiments/2026-12-matching-system/phase1-validation/scripts/report_phase1.py
```

任意のキャンペーンだけ指定することも可能（例: gh200skew01 gh200comp01）。
results/<campaign>/README.md と report_accuracy.png に条件、ケース平均散布図、cleanのみのMAE/RMSE/Bias/R²、ケース一覧を記録。各 case_id/README.md と report_accuracy.png に個別条件・順位分布・Prefill/Queueing比較を保存。校正点・PP選択・成分対照の追加図も対応。既存raw/analysisは変更せず、失敗や非cleanは明示。結果ディレクトリはgitignore済みのためローカル保存。実機係数の探索結果と校正データ自身への当てはまりは独立検証と区別する。個々の順位はID対応ではない。


## 実験結果フォルダの命名規則

完了したキャンペーンは「実験順序-campaign ID-得られた知見」とする。実行準備時は従来どおり campaign ID のみで作成し、評価後に命名する。既存スクリプトは安定した campaign ID で検索し、旧名と番号付き名称の双方に対応。重複時は停止する。raw結果のgitignoreは維持。

Macのリポジトリルート（Docker外）で:

```bash
python3 experiments/2026-12-matching-system/phase1-validation/scripts/campaign_paths.py
python3 experiments/2026-12-matching-system/phase1-validation/scripts/campaign_paths.py --apply
```

必要ならDocker内で report_phase1.py を再実行して見出しを更新し、Mac側で --apply --stage-reports を実行すると、README.md と report_*.png のみ明示的にステージする。コミット前に git status / git diff --cached --stat を確認する。raw CSV・ログ・係数等はローカル保存のまま。
