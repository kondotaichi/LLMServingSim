# Phase 2: TTFT予測に基づくサーバ・ユーザマッチング

更新日: 2026-12-08 / 状態: 2A-1実装済み、実sim未実行

## 目的

Phase 1の定式化が、TTFTの絶対値の予測だけでなく、最適な推論インスタンスの選択にも有効かを検証する。最初は同種GPU 8台（独立した8インスタンス、TP1/PP1）を想定し、空きKV容量最大の選択と予測TTFT最小の選択を独立シミュレーションのoracleに対して比較する。

## Phase 2A: 基本的なサーバ選択

- GH200、Llama-3.1-8B-Instruct、BF16、TP1/PP1、B=4096を初期設定とする。WAN、prefix再利用、KV migration、CPU offload、量子化は無効。
- Phase 1のStep11予測器 [ttft_capacity.py](../model/ttft_capacity.py) と独立校正済みGH200係数を固定する。既存モデルを変更せず、校正値とprofile hashを照合して記録する。
- 各試行で8候補の状態と1つの評価対象リクエストを生成する。背景要求数、KV容量、入力/出力長を制御し、seed・入力・候補IDを保存する。
- 候補ごとに同一の初期条件を再現し、評価対象リクエストを当該候補にだけ投入する。8通りの独立した反実仮想シミュレーションから対象リクエスト自身のTTFTを取得する。背景要求の平均TTFTで代用しない。同時に8物理GPUを確保する必要はない。
- 同じ状態・候補集合を全手法に与え、予測入力は割当前に利用できる状態量に限定する。実測TTFT、実際の完了時刻、実行後のバッチ情報を選択に利用しない。

### 2A-1: Phase 1の適用範囲内の静的比較

空の初期状態、等長・同時到着、非preemptionを維持。L=512/1024、O=64/128、L+Oはblock=16に整合。各候補に固定割当された背景バーストと評価対象を同時到着させる。対象の名目順位は背景要求の直後と事前定義し、実際の要求ID・到着順・admission順を監査する。順位不一致は別集計し、事後的な順位差し替えは禁止。

初期の候補生成案:

- 背景要求数 C_bg in {0,1,2,4,8,12,16,32}
- 論理KV容量 K in {2,4,8,16} × (L+O)
- 8候補の組を複数seedで生成し、均等容量/異なる容量、軽負荷/高負荷、負荷と容量の相関・逆相関を比較する。
- 最初は8候補×10試行のsmoke、その後100試行程度を目安に拡張する。最終条件数はsmokeの実行費用に基づき決定する。

この段階では割当前の使用済みKVがゼロなので、空きKV容量は実効総KV容量Kに等しい。同一Kでは容量ベース選択が同点になるため、同点率を明示する。Kの異なる条件は容量制限のあるGPUを模擬する静的対照であり、稼働中の実際の空き容量測定ではない。

### 2A-2: 稼働中GPUへの新規到着（探索）

同一総KV容量の8候補に異なる背景負荷を与え、prefill待機・decode中の状態が異なる時点に対象要求を投入する。割当前の実際の空きKVブロック、待機トークン、実行中要求、残り出力長の推定値を記録する。

Phase 1の予測器は既存KV占有・連続到着を直接扱わないため、状態を予測式の変数に変換する近似を事前に明文化し、静的実験とは区別して評価する。必要な一般化は失敗ケース分析後に別モデルとして追加する。実測の残り出力長を使用する理想条件と、予測残り出力長を使用する実運用想定も区別する。

## 選択手法

| 手法 | 選択規則 |
|---|---|
| Max-free-KV (baseline) | 割当前の空きKV容量が最大の候補 |
| Min-predicted-TTFT (proposed) | 固定定式化による対象要求の予測TTFTが最小の候補 |
| Oracle | 独立simで測定した対象要求のTTFTが最小の候補 |

候補がモデルを保持できない、または対象要求単体を収容できないなどの実行不能条件は両手法で同じ規則により除外する。一時的な容量不足で待てば実行可能な候補は除外しない。候補が同点の場合は同じ事前固定seedによる候補順で選択する。厳密なoracle一致に加えて、実測最小TTFTとの差が1 ms以内の選択率も記録する。

## 評価指標

- Top-1 accuracy: oracleの最小TTFT候補集合に含まれる選択の割合。
- Regret: 選択した候補の観測TTFT − oracleの観測TTFT。平均、median、p90、p99、CDF。
- TTFT: 選択候補の観測TTFTの平均、p90、p95、p99、2秒超過率。平均TTFT削減率は 1 − mean(proposed)/mean(baseline)。
- 候補8台の予測vs観測TTFTのMAE/RMSE/bias、Spearman順位相関（同順位と未定義を明示）。
- 予測選択と容量選択が異なる試行の割合、当該部分集合でのTTFT・regret、oracleとの一致率。
- seed単位のpaired差分と信頼区間。失敗、欠測、preemption、分割の有無を全件記録し、全条件とclean条件を区別する。
- 分析用に予測Prefill/Weak/Strong各成分と観測Prefill/Queueingを保存する。弱/強の厳密な実測分解とはみなさない。

## 後続ステップ

| Step | 条件 |
|---|---|
| 2A | 同種GPU 8台、静的比較→稼働中への到着 |
| 2B | GPUごとのAI利用可能VRAM容量差を系統的にsweep |
| 2C | PP1/2の候補混在（総GPU資源を固定） |
| 2D | 異なる入出力長・連続到着への一般化 |
| 2E | 異種GPU・ネットワーク条件・KV migration |

各ステップの独立選択評価を終えてから、複数の新規要求を順次割り当てる動的ルーティング評価へ進む。Phase 2Aの結果が悪い場合は、誤選択の原因を分析し、必要な定式化の一般化に絞る。

## 実装・成果物（予定）

Phase 1のprepare/run/analyze、固定割当、provenance、結果管理を再利用する。シミュレータのTTFT算出経路に予測器を組み込まない。

```
phase2-matching/
  README.md
  scripts/                 # prepare / run / analyze（今後追加）
  results/<campaign>/
    provenance/
    analysis/candidates.csv
    analysis/selections.csv
    analysis/metrics.json
    figures/
    README.md
```

candidate CSVには試行ID、候補ID、割当前の状態、予測3成分、実測TTFT、対象req ID、clean/分割/失敗情報を保存。selection CSVには各手法の選択、oracle、regretを保存。コードSHA、設定・入力hash、seed、実効KV容量、固定係数・profile hashを記録する。raw CSV・ログ・traceはコミットせず、既存Phase 1の結果も変更しない。

## 2A-1 実行手順

Phase 1のsimulate用Docker環境で、リポジトリルートから実行する。gh200cal01の係数ファイル（改名済みフォルダも可）がローカルに必要。最初は80ケースを準備し、1ケースのsmokeを済ませてから残りを実行する。

```bash
D=experiments/2026-12-matching-system/phase2-matching/scripts
python3 "$D/static_matching.py" prepare gh200match01 --trials 10
python3 "$D/static_matching.py" run gh200match01 --only t0000_g0
python3 "$D/static_matching.py" run gh200match01 --workers 4
python3 "$D/static_matching.py" analyze gh200match01
```

既定seed=20261208。負荷は試行によって全域の8水準から並べ替えるか、非ゼロの水準から復元抽出する（全試行にidle候補を含めない）。容量は均等・混在・負荷との正相関・逆相関を巡回する。対象は各ケースの最後の入力行（request ID=C_bg、名目順位=C_bg+1）。既存のread_caseで実行状態・件数・入出力長・固定割当を検査し、first_schedule_time_nsから最後の名目順位と矛盾しないかを監査（同バッチの同時刻は許容）。traceのfirst occurrence順も別列に保存するがadmission順そのものとは断定しない。

予測をprepare段階で保存し、run/analyze前に固定係数とmanifestを照合する。対象のTTFTは要求IDで取得し、8候補全てが完了した試行だけ選択評価に用いる。clean/unsplit/rank整合、容量同点、手法不一致、条件別の集計を別途保存する。信頼区間は試行単位のpaired bootstrap（同じseed内の探索的指標）であり、独立seed間の信頼区間ではない。

結果: results/gh200match01/analysis/{candidates.csv,selections.csv,metrics.json}、figures/report_matching.{png,pdf}。図はclean・8候補完了試行のTop-1 accuracy、TTFT CDF、Regret CDF。全条件はCSV/JSONで確認する。resultsはgitignore済み。prepare後はコードcommitを変えずにrunする。

検証済み: 構文、既存Phase 1モジュールのimport、80ケースの再現性・ID・KV整合、逆順の合成CSVで対象ID抽出、同点・順位相関、欠測試行除外、集計と図生成。実simは未実行で、合成データは性能評価ではない。2A-2以降は未実装。


## Step 2A-1 extended: stronger baselines and distinct capacity

gh200match01の実行報告（2026-12-08）: 80/80、10/10試行。全試行で予測TTFT最小選択はoracle一致、Max-free-KVは3/10、平均TTFT 680.776→77.294 ms（88.65%削減）。clean 7試行では3/7対7/7。容量選択同点率80%であるため探索結果に留める。

追加の評価は既存80ケースのraw結果を変更せず再利用する。新規gh200match02では全候補のKを相異なる値とし、Max-free-KVの同点をなくす。20試行×8候補、GH200/TP1/PP1、全候補に背景負荷あり、B=2048/4096/8192、L=512/1024/2048、O=64/128（事前固定した5組）。KV収容数を3,4,5,6,8,10,12,16,20,24から重複なしで選択。負荷と容量の混在・正相関・逆相関・交差条件を巡回する。交差条件は容量不足と計算待ちのトレードオフを調べるための対照であり、実運用分布ではない。静的同時到着のままであり、稼働中の空き容量評価は別段階。

追加Baseline: least-requests、Max-free-KV（同点時にleast-requests）、(C_bg+1)(L+O)/K 最小、floor(C_bg/floor(K/(L+O))) 最小（同点時にleast-requests）の4手法。全手法は同じ固定tie priorityを使用し、oracleは実測最小集合。元の定式化・校正値は変更しない。全候補完了試行、clean、clean/unsplit/rank、容量最大一意、カテゴリ別を分ける。

Macで更新を取得してからDocker内で以下を実行:

```bash
D=experiments/2026-12-matching-system/phase2-matching/scripts
python3 "$D/extended_matching.py" analyze gh200match01
python3 "$D/extended_matching.py" prepare gh200match02 --trials 20 --seed 20261209
python3 "$D/extended_matching.py" run gh200match02 --only t0000_g0
python3 "$D/extended_matching.py" run gh200match02 --workers 2
python3 "$D/extended_matching.py" analyze gh200match02
```

analyzeは再シミュレーション不要。各campaignのextended_analysis/に candidates.csv、selections.csv、metrics.json、figures/{all_complete,clean,clean_unsplit_rank}/{selection_summary,selection_cdf,prediction_accuracy}.{png,pdf}を出力。空の部分集合は図を生成しない。既存のanalysis/やfigures/は上書きしない。信頼区間は試行単位bootstrapの探索的指標。独立seedは新campaign IDを使う。prepare後のcommit変更は禁止。

構文、既存モジュールimport、新旧各160候補の条件生成・再現性、容量同点なし、欠測除外、合成CSVによる6手法比較とPNG/PDF生成を確認。新規実simは未実行。

## Follow-up evaluations

[現行ロードマップと旧計画](FOLLOWUP_EVALUATION.md) を参照。match01–06bは評価済み。次はmatch06cでWait/Evictionの機構比較を行い、match07–09でPPと非同期到着へ拡張、match10で未知出力長とWait/Eviction決定を統合する。

## match03: Weak / Strong Queueing inversion

既存の `extended_matching.py` に `weak_strong_v1` を追加。既存の match01/02 の設計・分析は変更しない。
最初の8試行は固定A/B機構対照（g0=容量待ちなしで負荷をsweep、g1=容量待ち1回）。
残りは独立seedに従うランダム条件。固定対照とランダム条件は別集計する。
予測上のA/B逆転は選択結果・実simで確認するまでは仮説に留まる。

```bash
D=experiments/2026-12-matching-system/phase2-matching/scripts
python3 "$D/extended_matching.py" prepare gh200match03 --design weak_strong_v1 --trials 28 --seed 20261210
python3 "$D/extended_matching.py" run gh200match03 --only t0000_g0
python3 "$D/extended_matching.py" run gh200match03 --only t0000_g1
python3 "$D/extended_matching.py" analyze gh200match03
python3 "$D/extended_matching.py" run gh200match03 --workers 4
python3 "$D/extended_matching.py" analyze gh200match03
```

計224候補。最初の2ケースだけでも mechanism_pairs.csv にA/Bの予測・観測を出力する（8候補の選択精度は試行完了後のみ）。
追加出力は extended_analysis/{mechanism_pairs.csv,mechanism_metrics.json,waves_vs_proposed.csv,figures/weak_strong_mechanism.{png,pdf}}。
中断時は既存runのprovenance規則に従う。prepareからrun完了まではgit pullしない。

## BEA-inspired baseline (探索的な再実装)

参考: Patel et al., [Mind the Delay](https://arxiv.org/abs/2607.18253v2), Section 4.1。
公式実装の再現ではなく、BEAのバッチ進展方式と4特徴の実行時間回帰をLLMServingSimのPP1・等長同時到着条件に適応したもの。
KVブロック単位の増分確保、decode優先、chunked prefillをモデル化する。
evictionが必要なケースは非対応と記録し、完全な8候補予測が揃う試行のみ直接比較する。カバレッジを報告する。
実際の出力長を知る理想情報条件であり、実運用の出力長予測・動的arrival、PP2、WANには未対応。
評価ケースの観測時間を係数推定へ用いない。独立36ケース（入力長256/1536で学習、768でholdout）を使う。

```bash
python3 "$D/bea_matching.py" prepare gh200bea01
python3 "$D/bea_matching.py" run gh200bea01 --workers 4
python3 "$D/bea_matching.py" fit gh200bea01
python3 "$D/bea_matching.py" compare gh200match03 --calibration gh200bea01
```

fit は全校正ケース完了かつcleanを要求する。バッチ特徴と時刻は校正でのみ環境変数 MATCHING_TRACE_BEA を有効にして収集。
校正の holdout MAE、非正の予測数を確認してから比較結果を解釈する。
評価の出力先は bea_analysis/{candidates.csv,selections.csv,metrics.json}。予測経路では評価ログを使わず、観測TTFTは後から比較する。
現時点の検証は Python 構文、既存モジュールimport、224候補の再現性、合成データでの図生成、静的replay smoke のみ。実sim・実係数fit・論文の数値再現は未検証。


## match06: Strong Queueing の修正（Dynamic KV Budget）

更新日: 2026-12-08。実装: [dynamic_kv_matching.py](scripts/dynamic_kv_matching.py)。
Phase 2 の性能予測器を一般化するための変更であり、モデル重み・PP構成を動的に移動する研究ではない。
将来的には固定PP構成が異なる推論インスタンス間のWAN-aware matchingに利用する。

### 変更前: Capacity Wave Model

等長リクエストの同時到着に対して、KV収容数と強いQueuingを

$$
M=\left\lfloor\frac{K}{L+O}\right\rfloor,\qquad
T_{\mathrm{strong},i}=\gamma_P(O-1)
\left\lfloor\frac{i-1}{M}\right\rfloor
$$

と近似していた。$K$ は実効KV予算（token単位）、$L,O$ は入出力長、$i$ は1始まりの要求順位、$\gamma_P$ はPP構成別のdecode時間係数（ms/iteration）。
match05では異長要求をFIFOで全系列予約容量 $b\lceil(L_j+O_j)/b\rceil$ の和が $K$ 以下となるWaveに分割し、先行Waveの最大出力長から $\gamma_1\sum_w(\max_{j\in w}O_j-1)$ を計算した。

問題は、推論開始前に全出力長分まで予約する近似と、Wave単位で待機させる近似である。実際にはKVは処理済みtokenに応じて増加し、完了した要求から個別に解放されるため、遅い要求の完了を待たず次の要求を開始できる。

### 変更後: Dynamic KV Budget Model

$ n $ をスケジューリングiteration（decode-onlyまたはprefillを含む）とし、$p_j(n)$ を処理済みtoken数、$\mathcal A(n)$ を未完了要求の集合とする。未開始要求は $p_j=0$ とする。
KV block size $b=16$ のとき、block丸め関数と占有量は

$$
R_b(p)=b\left\lceil\frac{p}{b}\right\rceil,
\qquad
k_j(n)=
\begin{cases}
R_b(p_j(n)) & j\in\mathcal A(n),\\
0 & \text{completed}.
\end{cases}
$$

$$
\boxed{K_{\mathrm{free}}(n)=K-\sum_{j\in\mathcal A(n)} k_j(n)}
$$

decode中は $p_j(n)=L_j+d_j(n)$（$d_j$ はprefill後に実行したdecode iteration数）。Chunked Prefill中は処理済み入力token数をそのまま用いる。
prefill完了時に最初の出力tokenが生成される実装のため、$p_j\ge L_j+O_j-1$ に達したiterationの終了時にKVを解放する。

#### スケジューリングと容量制約

各iterationでdecode要求を優先し、その後にprefill要求を順に処理する。予定処理token数 $q_j(n)$ はdecodeなら1、prefillなら残り入力長と残りbatch budgetの最小値。候補を順に取り、以下の制約を満たす連続prefix $\mathcal S(n)$ を選択する（入らない候補が出たら後続も切り捨て）。

$$
\Delta k_j(n)=R_b(p_j(n)+q_j(n))-R_b(p_j(n))
$$

$$
\sum_{j\in\mathcal S(n)}q_j(n)\le B,\qquad
\sum_{j\in\mathcal S(n)}\Delta k_j(n)\le K_{\mathrm{free}}(n).
$$

iteration終了後に各選択要求の進捗を $p_j(n+1)=p_j(n)+q_j(n)$ と更新し、完了要求を除去する。未選択要求の進捗は変化しない。現実装は最大128 sequences、同時到着・PP1のみ。

#### 実時間への変換

$$
\Delta t(n)=\alpha\sum_{j\in\mathcal S_{\mathrm{prefill}}(n)}q_j(n)
+\gamma_1\mathbf 1[\mathcal S_{\mathrm{decode}}(n)\ne\varnothing].
$$

GH200のPhase 1固定校正値（$\alpha=0.02032981640625$ ms/token、$\gamma_1\simeq5.6511$ ms/iteration）を再利用する。混合batchの時間を加算近似しており、batch compositionやcontext length依存のdecode時間は未モデル化。

対象要求 $i$ のprefill完了iterationを $n_i^\star$ として、

$$
\widehat T_{\mathrm{TTFT},i}=\sum_{n=0}^{n_i^\star}\Delta t(n).
$$

現実装では対象が選択されたiterationをPrefill、対象が選択されずprefill処理があるiterationをWeak、対象が選択されずdecodeのみのiterationをStrongとして計上する。したがって3成分の和はTTFTに一致するが、これは**計上規則であってKV制約に起因する因果的・厳密なWeak/Strong分離ではない**。混合batch内にも容量待ちがあり得るため、Strong単独の観測精度を主張しない。

### match05の失敗例: t0014_g1

- $K=3856,\ B=8192,\ L_j=1024$、出力長は順に512, 256, 256, 512, 128（最後が対象）。
- 旧モデル: [0,1], [2,3], [4] の3 Wave、予測TTFT約5796.27 ms。
- 新モデル: 初回に0,1,2を処理、255 decode iteration後に1,2が完了・KV解放、続いて0のdecodeと3,4のprefillを同時実施。
- 新モデルのTTFTは $5120\alpha+256\gamma_1\simeq1550.77$ ms（単体テスト）、既報の観測TTFTは1523.355 ms。相対誤差は旧約280.5%、新約1.8%。
- 既知失敗例に基づく修正であり、独立したholdout評価ではない。

### 評価手順（既存match05の観測を再利用）

~~~bash
D=experiments/2026-12-matching-system/phase2-matching/scripts
python3 "$D/dynamic_kv_matching.py" self-test
python3 "$D/dynamic_kv_matching.py" analyze gh200match05 --output gh200match06
~~~

シミュレーションを再実行せず、入力・固定係数・既存予測を検証後に同じ384ケースで旧モデルと比較する。出力は results/gh200match06/ の metrics.json、candidates.csv、selections.csv、event_traces.json、old_vs_dynamic.{png,pdf}、figures/。元のmatch05は変更しない。

MAE/RMSE/MAPE/bias/R²、Queueing MAE、Top-1 accuracy、regret、選択TTFTを全件・カテゴリ別・対応可能部分集合で確認する。試行内の候補が全て観測済みの場合だけ選択を評価する。全長既知という理想情報条件であり実運用での出力長予測ではない。

### 制約・今後の拡張

Eviction/Reloadの時間は未実装。進行不能時は旧予測にフォールバックし、カバレッジを別に報告する。既定seedの入力384ケースに対する予測のみの検査では288件対応、96件フォールバック。これは実測による精度評価ではない。その後の観測結果はmatch06b節と関連資料を参照。

次は非preemption領域とeviction発生領域を区別して評価し、必要に応じてEviction/Reload、非同期到着、残り出力長の不確実性を扱う。PP拡張ではstage別のKV予算（byte単位）と1 token当たりKV量 $\kappa_s$ を使う。

$$
K^{\mathrm{free}}_s(n)=K_s-\sum_j k_{j,s}(n),\qquad
K^{\mathrm{effective}}(n)=\min_{s=1,\ldots,P}\left\lfloor
\frac{K^{\mathrm{free}}_s(n)}{\kappa_s}\right\rfloor.
$$

上式はblock丸めを省いた概念式。実際は各stageのblock単位の追加容量制約を満たす必要がある。PPのactivation転送・compute overlap・pipeline進行を時間モデルに反映する必要があり、match06では未実装。固定PP1/PP2混在サーバ間の選択、WAN到着時点の状態予測、動的負荷へのオンラインmatchingへ段階的に拡張する。

KV予算の時間変化自体は既存研究（[Online Scheduling for LLM Inference with KV Cache Constraints](https://arxiv.org/abs/2502.07115)、[PKAS](https://doi.org/10.1145/3806645.3807819)、[Beyond Accuracy and Cost / Mind the Delay](https://arxiv.org/abs/2607.18253)）と重複する。match06は研究の基盤となる予測器の修正であり、単独で新規性を主張しない。


## match06b: Evictionリスクによる適用領域の事前判定

詳細なEviction/Reload/Recompute時間のモデル化は後続課題とする。現段階では、match06の動的KVモデルが対象リクエストのprefill完了まで進行可能なら predicted-safe、追加KV確保不能等によって進行できない場合は predicted-risk とする。新規リクエストが待機しても既存decodeが進む場合はStrong queuingであり、riskとは判定しない。これは既知出力長・PP1・バースト到着の暫定的なリスク判定で、実装固有のEviction発生を保証するものではない。

実測ラベルは (1) 対象TTFT以前の明示的Eviction、(2) 全runの明示的Eviction、(3) 従来のnon-clean（preemption/swap/eviction）の3種を別に集計する。対象のMATCHING_PREFILLログの最終chunk完了位置をTTFT境界とし、ログの壁時計時刻ではなくイベント順序で判定する。chunk合計が入力長と一致しない場合は前後ラベルをunknownとする。明示的Evictionログのないpreemptionは別扱いとする。

~~~bash
D=experiments/2026-12-matching-system/phase2-matching/scripts
python3 "$D/eviction_matching.py" self-test
python3 "$D/eviction_matching.py" analyze gh200match05 --output gh200match06b
~~~

改名済みの実測ディレクトリを直接指定する場合は --source-dir PATH も使用可能。既存match05の再分析であり再シミュレーション・再校正は不要。出力は results/gh200match06b/ の metrics.json、candidates.csv、selections.csv、eviction_screening.{png,pdf}。

評価: confusion matrix、precision/recall、predicted-safe全件のTTFT誤差（実測cleanで事後フィルタしない）、候補残存率、全候補riskの試行数、選択精度・regret・選択先のEviction率。risk_screenedはsafe候補を優先して推定TTFT最小を選び、全候補riskなら旧wave推定にフォールバックする。これは比較用の暫定方針で、Eviction-aware遅延推定ではない。Oracleは除外前の全8候補から選ぶ。欠損試行は選択評価から除外し件数を記録する。

match05の再利用なので独立検証ではなく、将来のPP2・非同期到着・未知出力長の実験で適用領域を再評価する。Evictionが常に起きないとは仮定しない。

### match06b結果と今後の方針（2026-12-08）

384/384完了。対象TTFT以前の明示的Evictionは96件、predicted-safeは288件で判定accuracy/precision/recallは100%。全runでは追加17件がTTFT以降に発生。safeのTTFT MAE=12.32 ms、MAPE=3.46%、R²=0.99931。48試行でrisk-screenedとdynamic-fallbackはともにoracle一致48/48、選択先のEviction 0/48。したがって事前判定の妥当性は確認したが、導入による追加のEviction削減は未実証。既知長・PP1・同時到着、同一データ再分析の制約あり。

[Strong queuingとEvictionのトレードオフ](EVICTION_QUEUEING_TRADEOFF.md) に現時点の機構、数式、評価結果、match06cの対照実験とmatch10の意思決定集合を整理した。次はmatch06c、PP2拡張はmatch07。詳細な方針選択はmatch10で統合する。最新の実験順は [FOLLOWUP_EVALUATION.md](FOLLOWUP_EVALUATION.md) に従う。


## match06c: Wait / Reactive / Proactive Eviction (実装済み・実sim未実行)

PP1/GH200、背景2件（各入力1536、出力64/256/512）が時刻0に到着、対象1件（入力1536、出力64）は100msに到着。K=4096/4736/6144、B=8192、9条件×3方針=27ケース。背景2件は単独で最終KVまで収容できる。対象到着後の最初のscheduler境界で背景が両方resident decodeであることを検査する。

- wait: 対象を含む最終KV予約量がK内に収まるまで対象は待機。既存2件は自然完了できる設計。
- reactive: 既存legacy schedulerの挙動を維持。
- proactive: 同じ予約条件で不足時のみ背景ID1をCPUに退避し、対象ID2の完了までID1を保持。その後既存reload経路で復元する。固定victimの機構対照で最適victim選択ではない。既存のbatch evict/load bytes経路を使用する。
- 実験専用MATCHING_06C_POLICYを子プロセス単位に設定。未設定で既定挙動を維持。PP1・prefix cachingなし・chunked prefillのみ対応。CPU–GPU帯域は初期対照では固定（感度分析は後続）。
- initial state（sim時刻、背景ID、処理済みtoken、全長）を比較し、一致しないpair、失敗/欠損は除外理由を記録。ITL列からTBTを算出し、対象TTFT改善と背景TBT/E2E増加を比較する。TTFT 2s/TBT 200msは参照閾値。

~~~bash
D=experiments/2026-12-matching-system/phase2-matching/scripts
python3 "$D/eviction_tradeoff.py" self-test
python3 "$D/eviction_tradeoff.py" prepare gh200match06c
python3 "$D/eviction_tradeoff.py" run gh200match06c --only p00_wait
python3 "$D/eviction_tradeoff.py" run gh200match06c --only p00_reactive
python3 "$D/eviction_tradeoff.py" run gh200match06c --only p00_proactive
python3 "$D/eviction_tradeoff.py" analyze gh200match06c
python3 "$D/eviction_tradeoff.py" run gh200match06c --workers 4
python3 "$D/eviction_tradeoff.py" analyze gh200match06c
~~~

既存runは変更しない。prepare以降はHEAD・tracked diff・submoduleを固定する。出力は results/gh200match06c/analysis/{metrics.json,candidates.csv,paired.csv,tradeoff.png,tradeoff.pdf}。self-testと構文・合成hookテストは成功、実simの挙動・転送時間・観測結果は未確認。match10まで詳細なEviction-aware予測器をfitしない。

## match09a: Asynchronous Snapshot Validation

2026-12-14 follow-up: [match09b investigation/design](MATCH09B_DESIGN.md),
[PP1 predictor results](MATCH09B_RESULTS.md), and [progress record](../PROGRESS.md).
The external snapshot predictor and 16-case reanalysis are complete;
arrival-aware simulator routing remains unimplemented.

Completed: 2026-12-10
Archived: 2026-12-13

Results: `results/gh200match09a/`

- Completed cases: 16/16
- Active state observed: 16/16
- In-flight state observed: 16/16
- Decode state observed: 12/16
- Nonzero KV usage observed: 16/16
- Mean routing lag: 10.286 ms
- Median routing lag: 4.769 ms
- Mean observed TTFT: 106.393 ms
- Eviction cases: 0/16

This experiment validates router-visible state acquisition
under asynchronous arrivals. TTFT prediction and server
selection have not yet been evaluated.

The next prediction target is decision-to-first-token latency,
rather than arrival-to-first-token latency, because the
snapshot is acquired at the actual routing decision.

### Reproducibility

- Simulation preparation HEAD: f5c63ed
- Snapshot validation fix: 41e7231
- ASTRA-sim base: f82fb3d
- Chakra local commit: cae648b
- The original run used a dirty working tree.
- The original provenance diff is archived as diff.txt.gz.
- Current simulator patches are preserved in ../patches/.
- Exact equivalence between the archived patches and the
  simulator working tree at execution time is not verified.

### Next steps

- match09b: Snapshot-based asynchronous TTFT prediction.
- match09c: Asynchronous multi-server matching evaluation.
- match10: Unknown output lengths and joint server selection
  and Wait/Evict decisions.
