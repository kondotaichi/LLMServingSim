# Phase 1A — single-instance smoke test

状態: 実行スクリプト準備済み、実シミュレーション未実行。

## Phase 1で使用するTTFT定式化（STEP04 v1・床関数による等価表現）

2026-12-01：実機検証から引き継いだモデルを再整理する。以下は**既存の予測器の等価な書き直しであり、新しいfitやモデル変更ではない**。smoke02、gh200held01、gh200multi01、gh200skew01、gh200comp01の予測はすべて同じ v1 を使用している。gh200cal01 は独立成分校正であり、smoke02の初期評価とGH200校正後の評価では係数のみ異なる。

### 記号と適用条件

| 記号 | 意味 |
|---|---|
| $P$ | PPステージ数（現行実装は1、2） |
| $B$ | 1バッチのトークン予算 |
| $L,O$ | 1リクエストの入力長、期待出力長 |
| $C$ | 単一論理インスタンスへの同時到着要求数 |
| $i$ | インスタンス内の名目処理順位（1〜C） |
| $K$ | 論理KV Cache容量（tokens） |
| $\alpha,\gamma_P$ | 独立校正したPrefill、容量待ちの係数（ms/token） |

等長・同時到着・空のインスタンス、TP1、$L$ が $B$ を割り切る、KVブロック整合、非preemption、prefix再利用・KV移送なしを基本とする。

### 名目バッチと3成分

1バッチに収容できる名目要求数、先行バッチ数、自分のバッチのトークン数、KV収容数を以下で定義する。

$
H_B=\left\lfloor\frac{B}{L}\right\rfloor,\qquad
q_i=\left\lfloor\frac{i-1}{H_B}\right\rfloor,\qquad
b_i=\min(B,CL-q_iB),\qquad
M=\left\lfloor\frac{K}{L+O}\right\rfloor.
$

$
\boxed{
\begin{aligned}
T_{\mathrm{prefill},i}&\approx\alpha b_i,\\
T_{\mathrm{weak},i}&\approx\frac{\alpha B}{P}q_i,\\
T_{\mathrm{strong},i}&\approx\gamma_P(O-1)
\left\lfloor\frac{i-1}{M}\right\rfloor,\\
T_{\mathrm{TTFT},i}&\approx T_{\mathrm{prefill},i}+T_{\mathrm{weak},i}+T_{\mathrm{strong},i}.
\end{aligned}
}
$

床関数はバッチ境界とKV収容枠の境界を表す。特に順位 $i=1,\ldots,H_B$ の先行バッチ数は0であり、$i=H_B+1$ で初めて1となる。従来の $j_i=\lceil iL/B\rceil$ に対し、$L\mid B$ の条件下では $q_i=j_i-1$ が厳密に成立する。したがって、現行コードの ceiling 表現と上記 floor 表現は同じ予測値を返す。部分充填の最終バッチも $b_i$ で扱う。

### 成分の定義とPPの効果

- **Prefill**：自分の入力を処理するバッチの全ステージのサービス時間。理想的に均等分割されたPPでは各ステージの計算時間は $\alpha b_i/P$ だが、同じバッチは全 $P$ ステージを通過するため合計は $\alpha b_i$。このため現行式に明示的な $P$ は現れない。実際の通信・同期・ステージ不均衡により差が生じ得る。
- **弱いQueueing**：KV容量が確保可能な状態で計算・スケジューリングの順番を待つ時間。理想PPで後続バッチの開始間隔は $\alpha B/P$ となり、PPのスループット改善はこの項に反映される。
- **強いQueueing**：必要なKV容量を確保できないために待つ時間。実測の排反な分類では、処理中をPrefill、待機中にKV確保不能なら強いQueueing、その他の計算待ちを弱いQueueingとする（同時に制約が成立する場合は強い待ちを優先）。WANや独立した内部オーバーヘッドは別途扱う。現行の強い待ちの式は容量十分な対照からの追加Queueingで校正した近似であり、厳密な時刻別の排反計測とは異なる。

### 旧Prefill makespan式との同値性

実機STEP02Bの旧式は、満杯バッチが連続する場合のバースト全体のGPU Prefill makespanを予測するものだった。

$
T_{\mathrm{prefill,stream}}^{\mathrm{old}}
=\left(\frac{CL}{B}+P-1\right)\frac{\alpha B}{P}.
$

$CL/B$ が整数の場合、最後の名目順位 $i=C$ に対して $q_C=CL/B-1$、$b_C=B$ なので、

$
\begin{aligned}
T_{\mathrm{prefill,stream}}^{\mathrm{old}}
&=\alpha B+\left(\frac{CL}{B}-1\right)\frac{\alpha B}{P}\\
&=T_{\mathrm{prefill},C}+T_{\mathrm{weak},C}.
\end{aligned}
$

つまり旧式で観測したPPによるmakespan短縮は現行式のPrefill＋弱いQueueingに保存されている。一般の満杯バッチでは $T_{\mathrm{prefill},i}+T_{\mathrm{weak},i}=(q_i+P)\alpha B/P$。旧式を個別Prefill項としてさらに弱いQueueingを加えると先行バッチ待ちを二重計上する。旧式との同値性は満杯バッチ・理想PP条件での最後の順位についてのものであり、部分充填や実際のスケジューリングを含む任意条件での同値性、平均TTFTとの同値性、または各成分の個別同値性を意味しない。

実機で確認したPrefillの高いR²（PP1 0.9913 / PP2 0.9739）は旧stream makespanの評価であり、リクエスト単位のサービス時間のPP非依存性を直接保証しない。GH200独立校正の単一リクエストPrefillでは4096 tokensでPP1 82.444 ms、PP2 84.417 msだった。現行モデルは共通 $\alpha=0.02032981640625$ を使用し、$\gamma_1=5.651123858713064$、$\gamma_2=5.676767775784311$ を固定する。

### 現在の検証上の注意

シミュレータの prefill_service_ns はTTFTまでに参加したバッチのサービス時間を累積する。Decodeとの混在やChunked Prefillによる実際のバッチ分割は名目 $b_i$ と異なり得る。観測できる queueing_before_ttft_ns は弱・強の合計であり、既存のKV対照差分を厳密な排反時間として解釈しない。今後はまずKV十分・出力長1の純Prefill対照で、単一バッチのサービス時間、弱い待ち、全体makespanを区別して検証する。必要性が確認されるまで式・係数は変更しない。

参照：[実機TTFTモデル総括](https://github.com/kondotaichi/pp_realmachine_check/blob/main/TTFT_MODEL_REPORT.md)、[STEP04](https://github.com/kondotaichi/pp_realmachine_check/blob/main/STEP_04_TTFT_MODEL_VALIDATION/README.md)、[現行予測器](../model/ttft_v1.py)。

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

## Prefill誤差の切り分け（gh200prefill01）

PP1ではgh200comp01の平均Prefill biasが+7.606 ms、gh200skew01の要求数加重biasは−0.343 ms（uniformは−8.731 ms）。PP2ではそれぞれ−7.608 ms、−12.847 ms。正負が条件で変化するので、単純な係数再fitは行わない。

単一インスタンス、GH200、B4096/L1024、C=2/4/8/12/36、K=65536（両出力長で全系列のブロック丸め後容量を確保）、O=1/64。PP1とPP2の従来帯域16 GB/sに加え、PP2のみ160 GB/sを比較する。リンク遅延は20us固定。計30ケース。O=1は後続Decodeがなく、v1のL+Oブロック整合制約外なので、強いQueueingを使わずPrefill・弱いQueueingの等価式のみ外部予測する。Kは十分、alphaは独立校正済みの共通係数を固定。

観測するのは prefill_service_ns, gpu_inference_ns, pp_transfer_ns, queueing_before_ttft_ns、first-token-ready時刻、初回バッチのPrefill/Decode token数。service−GPU−PP通信は残差であり、bubbleの厳密な測定ではない。通信時間は予測入力ではなく診断用。初回バッチの混在は後続チャンクの全履歴を表さない。既存gh200comp01のログも再解析可能。

Docker内でリポジトリルートから:

```bash
D=experiments/2026-12-matching-system/phase1-validation/scripts
python3 "$D/prefill_diagnostic.py" existing gh200comp01
python3 "$D/prefill_diagnostic.py" prepare gh200prefill01
python3 "$D/prefill_diagnostic.py" run gh200prefill01 --only p1_bw16_o1_c2
python3 "$D/prefill_diagnostic.py" run gh200prefill01
python3 "$D/prefill_diagnostic.py" analyze gh200prefill01
```

新規campaignのREADME、report_prefill_diagnostic.png、各ケースのREADME・図、analysis/prefill_diagnostic.csv/jsonを保存する。非clean・失敗は明示。既存の結果は診断CSV/JSON追加のみ。構文・ケース生成・十分なK・合成データでの時間分解を確認済み、実sim未実行。実行完了後に結果に応じて07のフォルダ名を決める。

### gh200prefill01 結果（2026-12-01、ユーザ実行報告）

30/30完了、非clean・分析失敗とも0。各群5ケースの平均Bias（予測−観測、ms）:

| PP | 帯域 GB/s | O=1 | O=64 | O64−O1の観測Prefill増分 |
|---|---:|---:|---:|---:|
| 1 | 16 | +0.8730 | −5.1039 | 5.9769 |
| 2 | 16 | −1.6674 | −4.9396 | 3.2722 |
| 2 | 160 | −0.8080 | −4.0802 | 3.2722 |

PP2の帯域変更による平均service短縮は0.8594 ms（Oによらず同じ）。C=2/4/8/12/36でそれぞれ0.878906/1.757812/0.878906/0.585937/0.195312 ms。初回Decode混在率のケース平均はO=1では0、O=64ではPP1 0.411111、PP2 0.222222（両帯域）。この条件では出力長による影響が帯域変更の影響より大きい。ただし平均Biasは誤差相殺を含み、個別精度やChunked Prefillの因果分解は未確認。

重要：全ケースで pp_transfer_ns=0、gpu_inference_ns=prefill_service_ns、残差0。scheduler.pyには詳細GPU計算サイクルが無い場合batch_durをGPU計算として扱う互換経路が存在する。通信の無発生やbubbleゼロの根拠にはできず、帯域対照のservice差のみ使用する。既存gh200comp01の40ケース再診断も同じ計測制約（PP1 bias +1.9266 ms、PP2 −7.6084 ms、target/reference両方を平均するため旧targetのみの結果と区別）。

純Prefillの現行比例式は維持。次は個別ケース・要求の分布と初回Prefill/Decodeトークン数を照合し、計算特性と分割バッチへの参加を分けて確認する。通信の詳細計測が必要な場合はController/ASTRA-Sim経路を調査する。現時点では係数再fitや補正項追加を行わない。

## Step08: Decode混在を考慮するPrefill候補（gh200decode01）

Step07の知見を受け、v1の純Prefill比例係数を固定したまま、名目バッチ形成を変更する候補を追加する。既存v1は変更しない。

各名目スロット $j$ で、処理可能なDecode要求数を $D_j$ とし、各1 token生成する条件で、Prefill予算を

$$B_{\mathrm{prefill},j}=B-D_j$$

とする。残予算に順位順に未処理入力を詰め、入力が収まらなければ次の利用可能スロットに持ち越す。PPでは同じ要求は処理開始から理想的に $P$ スロット後に再び利用可能となる。出力長 $O$ に基づき、初回トークン後に最大 $O-1$ 回のDecodeを予定する。実測のDecode件数や完了時刻は使わない。

バッチ内のPrefillとDecodeの総予定トークン数を $b_j$、要求 $i$ のPrefill参加バッチ集合を $\mathcal{J}_i$ とすると、

$$T_{\mathrm{prefill},i}^{\mathrm{candidate}}=\alpha\sum_{j\in\mathcal{J}_i}b_j.$$

計算は名目トークンのパッキングのみであり、プロファイルベースのシミュレータは再実装しない。DecodeとPrefillの1 tokenあたりのサービスコストを同一とする近似、理想PPスロット、通信・実行時間差を無視する近似を置く。KV十分・等長・同時到着、PP1/2、C<=128かつC<Bが範囲。低KV、連続到着、混在長、弱/強Queueingと総TTFTは今回の変更対象外。O=1でBがLの整数倍なら既存Prefill式と等価となる。

モデル: [ttft_decode.py](../model/ttft_decode.py)。Step07の既存CSVに対する探索比較で、慣例の stable campaign ID は改名後も使用可能。追加シミュレーション不要。Docker内で:

```bash
python3 experiments/2026-12-matching-system/phase1-validation/scripts/decode_aware.py
```

results/gh200decode01 にREADME、比較CSV、metrics.json、report_decode_aware.pngを保存する。既存出力を上書きしない。正確な結果を見てから08の知見を含む名称に変更する。Step07を見て構築した候補の探索評価であるため、一般性の証明にはStep09の入力長（Decode用余裕）の対照実験が別途必要。

### Step08結果（ユーザ実行報告）

O=64のケース平均MAEはPP1/16 GB/sで5.872→1.224 ms、PP2/16 GB/sで4.965→2.637 ms、PP2/160 GB/sで4.701→2.374 ms。15ケース平均5.179→2.078 ms（59.9%削減）。O=1では従来モデルと一致。探索比較であるため未観測検証に進む。

## Step09: 未観測の入力長での検証（gh200boundary01）

GH200、B=4096、K=65536、PP1/2、C=12/36、O=1/64、16 GB/s・20us固定。L=960/1008の16ケースを独立実行し、Step07のL=1024の8ケースを参照としてのみ再利用する。係数・候補モデルはStep08から固定。LがBを割り切らないためv1の適用範囲外。対照予測は同じStep08パッキングモデルでDecodeを無視（O=1）し、候補は実際のOを入力する。Chunked Prefillは余剰予算に次の入力の一部を詰めるため、B−4Lは予約済みDecode予算ではない。O=1でも分割が生じ得る。この違いを含めて未観測評価する。ケース平均MAEに加え、ソート済み要求別サービス時間の分布MAEを比較する（同一ID対応ではない）。参照ケースは未観測指標から除外。

Docker内:

```bash
D=experiments/2026-12-matching-system/phase1-validation/scripts
python3 "$D/decode_boundary.py" prepare
python3 "$D/decode_boundary.py" run --only p1_bw16_l960_o1_c12
python3 "$D/decode_boundary.py" run
python3 "$D/decode_boundary.py" analyze
```

results/gh200boundary01 にケース別README/図、キャンペーンREADME/図、analysis/comparison.csv/metrics.jsonを保存。構文、16ケース生成、KV十分性、トークン保存・予算制約確認済み。実sim未実行。


## Step10: 理想環境とバッチ跨ぎの対照評価（gh200ideal01）

[Step09の方針](STEP09_IDEAL_ENVIRONMENT.md)に従い、まず単一論理インスタンスで探索軸を限定する。GH200 / TP1 / PP1,2 / B4096 / L512,1024 / O1,64 / K65536 / PP帯域16 GB/s・20us固定。H=B/LとしてC=H/2,H,3Hの24ケースを実行する。さらにO64、C=H、M=H/2の低KV対照4ケースを追加し、計28ケースとする。低KVは高KVの分割比較とは別集計する。

C=H/2,Hの高KVでは全入力が最初のバッチに収まる想定。C=3HかつO1は複数バッチだが要求単位の分割なしを想定し、O64ではDecode混在による分割が起こり得る。実際の分割有無は環境変数 MATCHING_TRACE_PREFILL=1 のときだけ出力されるschedulerの計測専用INFOログで、要求ごとのPrefillチャンク数と入力トークン総和を検査する。ログ欠落・不整合はunknownとして別集計。スケジューリングやTTFT計算には変更を加えない。分割有無を予測に入力しない。

予測は既存v1・固定GH200係数。O1ではブロック整合制約外のため十分なKVを確認し、等価なPrefill/弱いQueueing式に強いQueueing=0を加える。総TTFT・Prefill・Queueing合計のケース平均MAE、RMSE、R²、biasと順位分布MAEを評価する。誤差増大は仮説であり、結果に基づいて判断する。低KVの非clean例や失敗も記録する。複数GPUインスタンスのマッチングは次段階。

Docker内でリポジトリルートから:

```bash
D=experiments/2026-12-matching-system/phase1-validation/scripts
python3 "$D/ideal.py" prepare
python3 "$D/ideal.py" run --only p1_l512_o64_half
python3 "$D/ideal.py" run
python3 "$D/ideal.py" analyze
```

results/gh200ideal01 にREADME、report_ideal.png、report_load_error.png、ケース別README・図、analysis/comparison.csv、metrics.jsonを保存する。既存campaignは上書きしない。実simはMac側で実行する。


## Step11: KV容量によるPrefill補正（gh200capacity01）

Step10は28/28完走、非clean・分割ログ不明0。高KV非分割10ケース/PPのTTFT MAEは1.084/1.014 ms、分割2ケース/PPでは5.096/3.053 ms。低KV2ケース/PPではPrefillが42.695/41.698 ms過大評価。これを受け、既存v1を保存したまま候補 [ttft_capacity.py](../model/ttft_capacity.py) を追加する。

H=B/L、M=floor(K/(L+O))、H_eff=min(H,M)。M<HかつC>Mの場合のみ、名目KV波 w_i=floor((i-1)/M)、b_i=L*min(M,C-w_i*M) としてPrefill=alpha*b_iに置換する。最後の部分充填波も考慮する。その他の条件・弱いQueueing・強いQueueing・GH200係数はv1と同一。M>=Hで容量波とバッチ境界がずれる条件、連続到着、実際の逐次KV確保、Decode混在の詳細は未モデル化。M<HかつC>Hでは既存の弱い待ちとの相互作用が残りうるため、候補の総TTFTを必ず別評価し、改善を保証しない。

Step10の28ケース（仮説形成）と既存gh200held01の24ケース（追加条件、今回の修正に対する完全な新規未観測ではない）をraw CSVから再評価する。シミュレーション不要。予測には事前条件のみを入力し、実際のバッチ情報は診断専用。source別・PP別・補正対象/非対象別にMAE/RMSE/Bias/R²・順位分布MAEを比較する。非cleanと失敗は明示。O=1の十分なKV対照は従来同様等価式。

Docker内:

```bash
D=experiments/2026-12-matching-system/phase1-validation/scripts
python3 "$D/capacity.py"
```

results/gh200capacity01 にREADME、report_capacity.png、analysis/comparison.csv、metrics.json、source/ケース別README・図を保存。既存結果を変更しない。補正は候補であり、総TTFTの結果を確認してから採否を決める。


## Step11 final: 8軸の一変数対照評価（gh200axes01）

ゼミ報告用に、従来の複数因子が同時に変化する比較とは独立した53ケースを追加する。予測器はStep11の ttft_capacity.py、固定GH200係数。シミュレータは独立、fitなし。GPU種類はGH200固定（RTX5090は別実機検証）。新規環境への結果の外挿はしない。

| 軸 | 変化させる値 | その他の固定条件（各系列内） | ケース数 |
|---|---|---|---:|
| GPU台数 | 1/2/4/8 | PP1、総C8、L512、O64、B4096、論理K65536、均等 | 4 |
| PP数 | 1/2 | 単一インスタンス、論理K65536、L1024、B4096、O1/C8またはO64/C4 | 4 |
| B | 2048/4096/8192 | PP別、L1024、O1、C8、K65536 | 6 |
| L | 512/1024/2048 | PP別、B8192、O64、C4、K65536 | 6 |
| O | 1/64/128/256（高KV）; 64/128/256（低KV） | PP別、B4096、L512、高KV K65536/C4、低KV K2304/C8 | 14 |
| K | 1088/2176/4352/8704 | PP別、B4096、L1024、O64、C4 | 8 |
| 負荷分布 | 均等/中偏在/強偏在 | G8、PP1、総C16、L512、O64、B4096、K65536/instance | 3 |
| Queueing | none/weak/strong/both | PP別、B4096、L1024、O64、C3/8 × K2176/8704の2×2対照 | 8 |

全ケース同時到着、BF16、TP1、PP通信16 GB/s/20us、prefix再利用/移送なし。PP数による比較は同一論理KV容量・単一インスタンスを固定するため、GPU数と物理VRAM設定は従属的に変化する。総GPU数固定のPP選択比較はStep04/05の別評価。GPU台数比較は総要求数固定なので局所負荷が台数に従って変化する。負荷分布は [2]*8、[4,4,2,2,1,1,1,1]、[8,2,1,1,1,1,1,1]。Queueingカテゴリは独立変数ではなく名目分類であり、C/Kの2軸を組み合わせる。Bの比較は純Prefillを用いることでDecode混在を回避する（O64でのB効果を直接検証するものではない）。

予測は事前の各インスタンスC/Kを用い、全ユーザで加重平均。観測は独立simulator TTFT、同一ID対応ではなく局所順位分布MAEも保存する。バッチ分割をログで監査し、clean/unsplitのみの指標と全clean指標を併記。分割・非clean・失敗を隠さない。各軸のケース平均MAE/RMSE/Bias/R²を保存し、nが少ない場合や観測範囲が狭い場合はR²を主張の根拠にしない。各曲線は固定条件が異なる系列を別表示する。

Docker内:

```bash
D=experiments/2026-12-matching-system/phase1-validation/scripts
python3 "$D/axis_validation.py" prepare
python3 "$D/axis_validation.py" run --workers 4
python3 "$D/axis_validation.py" analyze
```

results/gh200axes01/figures/report_{gpu,pp,batch,input,output,kv,skew,queue}.{png,pdf} に8枚の図（軸ごとのTTFT推移＋予測vs観測）を保存。README.md、analysis/comparison.csv、metrics.jsonに条件・誤差・分割有無を記録。図中の空マーカーは分割/不明/非cleanの注意点。実sim実行待ち。53ケース生成・一変数性・ブロック整合・割当件数を確認済み。

並列実行: `--workers 4` で最大4ケース同時実行（省略時1）。run ID・出力先はケースごとに独立。prepare時のcommit整合性を維持するため、更新前にprepare済みなら新しいcampaign IDを使用する。4並列・一意run ID・試行済みスキップをmock subprocessで確認。実機Dockerでの並列動作は未確認。
