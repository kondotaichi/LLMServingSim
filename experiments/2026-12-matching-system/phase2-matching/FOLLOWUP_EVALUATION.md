# Phase 2 follow-up: when are KV waves insufficient?

最新更新（2026-12-14）: match09bの外部Snapshot adapter/PP1予測器を実装し、
32単体テストと既存16件の3方式再分析を完了。Simulator本体・校正係数・既存結果は未変更。
詳細は [PROGRESS.md](../PROGRESS.md)、[MATCH09B_RESULTS.md](MATCH09B_RESULTS.md)、
[MATCH09B_DESIGN.md](MATCH09B_DESIGN.md)。以下の過去計画・結果は履歴として維持する。

2026-12-08 / 改訂版。現行ロードマップを優先し、初期計画は履歴として下部に保存する。

## 現行ロードマップ（2026-12-08改訂、旧計画に優先）

| Campaign | 検証内容 | 状態 |
|---|---|---|
| match01/02 | 静的8候補選択・容量/負荷の対照 | 評価済み |
| match03 | Weak/Strong queuingの競合 | 評価済み |
| match04 | 不均一な入力長・バッチ境界 | 評価済み |
| match05 | 入出力長の不均一性、固定Waveの限界 | 384ケース評価済み |
| match06 | 動的KV予算、個別完了解放 | match05再分析済み |
| match06b | 対象TTFT以前のEviction判定とsafe TTFT推定 | 384ケース評価済み |
| match06c | Wait / Reactive / Proactive Evictionのpaired機構比較 | 27/27完了、9有効対照（ユーザ報告） |
| match07 | 動的KV・Eviction判定をPP2へ拡張、2段pipeline近似 | 48/48完了、24対照（ユーザ報告） |
| match08 | 固定PP1/PP2混在候補から選択 | 144/144完了、24試行 |
| match09 | 非同期到着、実行中要求・残存長・状態更新 | 計画 |
| match10 | 未知出力長＋サーバとWait/Evict方針の同時選択 | 計画 |
| Phase 3 | WAN-aware matching、拠点間負荷偏在 | 計画 |
| Phase 4 | 大規模動的評価、SLO、比較・ablation | 計画 |

異種GPUは独立校正・同一モデルのprofile整備後に追加する別軸とし、必須のmatch番号には割り当てない。PP混在時は論理インスタンス数と物理GPU総数を区別する。PP1/PP2混在例はPP1×4、PP2×2（物理8台、論理6候補）。match06cではEvictionが有利な条件が存在するかを先に実測し、詳細予測器と決定集合の統合はmatch10で行う。match10の未知出力長検証は維持し、既知長条件から段階的に拡張する。

機構・定式化・match06b数値・match06c/10評価計画は [EVICTION_QUEUEING_TRADEOFF.md](EVICTION_QUEUEING_TRADEOFF.md) を参照。match06cではEvictionを伴う受入でTTFT改善を確認したが、マッチングの性能改善は未検証。match06d（早期復元の最適化）は必須とせず、match07へ進む。詳細は下記。


## match06c結果・match07 pilot（2026-12-09）

match06c: `gh200match06c_retry01` のユーザ報告では27/27完了、全9対照有効。既知長・PP1、背景2件、対象100ms到着。ReactiveのWait比TTFT短縮は全9条件平均493.744ms（改善3/9、3/3で背景最大TBT<=200ms）。Proactiveは987.003ms（改善6/9、0/6で背景最大TBT<=200ms）。K=4096でReactiveはEvictionなし、Proactiveは1回の退避・復元。K=4736で両者1回ずつ退避・復元するが最大TBTはそれぞれ33.157ms、約386ms。K=6144では全手法同一。実際のEvictionの前後時刻は未確認。Proactiveの対象完了まで復元を禁止する設計は機構対照であり最適方針ではない。今回はEviction自体の最適化に進まず、match10で意思決定集合への統合を検討する。

match07: `scripts/pipeline_matching.py`。4固定workload×B={2048,4096}×論理K={3072,4096,8192}×PP={1,2}、24組48ケース。同じ論理Kの対照であり同じ物理GPU数・VRAM量の公平比較ではない。全件同時到着、既知入出力長、GH200/BF16/TP1、prefix cachingなし、基準16 GB/s・20us。PP1はmatch06予測器を変更せず使用。PP2は各段同一時間の近似、最大2 in-flight、段ごとに処理を直列化、バッチ投入時に論理KVを確保、最終段完了後にtoken進捗・個別完了解放を反映。alphaとgamma1/2は既存校正値を固定。段別実測時間・非対称容量・明示的activation転送時間は未モデル化。PP2のPrefill serviceは対象バッチの投入から完了までの時間（pipeline内待ち込み）、残りをqueueとする。Evictionリスクは予測が進行不能となった場合であり、発生の保証ではない。対象TTFT前のログラベルと比較し、unsupportedにTTFTを捏造しない。Phase1の既存条件やmatch05の一部workloadと重複するため完全独立評価とは呼ばない。match08に先立つpilotとしてPP2の誤差・リスク判定・不足モデル要素を評価する。


## match07結果（2026-12-10、ユーザ提供の実行出力）

gh200match07: 48/48完了、24対照。対象TTFT以前のEviction判定はPP1 TP8/TN16/FP0/FN0、PP2 TP15/TN9/FP0/FN0。PP1 supported 16/24、MAE 33.8406ms、MAPE 5.6547%、RMSE 51.9173ms、bias +33.8406ms、R² .997907。PP2 supported 9/24、MAE 4.2614ms、MAPE 2.4683%、RMSE 7.1727ms、bias +2.1888ms、R² .999012。clean supported PP1 15件 MAE 34.6057ms、PP2 8件 MAE 2.2609ms。推定対象集合が異なるためPP別MAEの直接優劣比較は不可。post_ttft_riskは予測の時間範囲外であり主評価に用いない。

[ユーザ提供のpaired.csv](reported-results/match07_paired.csv) から再集計: 両方supportedの9/24対照（PP1勝1、PP2勝8）でTTFT差の符号9/9一致、差のMAE 8.1851ms。少なくとも片方supportedの16対照に限定し、safe優先→予測TTFT最小の規則を適用すると観測TTFT oracleとの一致13/16、平均regret 108.8816ms。残り8対照は両方unsupportedで選択不能（fallback未評価）。片方safeでもrisk側が速い対照が3件（pair 1,12,18）存在し、Eviction回避がTTFT最小化と同義ではない。match06cと整合し、match10でQoSとの同時評価を行う動機となる。なおこの2候補対照は同一論理Kであり、物理資源を公平化したmatch08のルーティング評価ではない。

次: match08はPP1×4、PP2×2の固定6論理候補（計8GPU）で、物理GPUあたりVRAM制約を揃えた条件を主評価とし、論理Kが構成により変わることを明示する。既存係数・予測器を維持し、safe優先の選択・全候補oracle・単純ベースラインを比較する。all-risk試行、safe限定oracle、全候補oracleへのregret、PP別の選択率を別報告する。モデルやEviction手法の再調整はこの段階では行わない。

結果保存: 上記CSVはチャットに提供された実行出力の転記であり、ローカルの完全なcampaign（candidates.csv、metrics.json、manifest、provenance、ログ等）は未取得。生成されたASTRA-Sim中間ファイルをGitに一括追加せず、集計・再現用の小さいファイルを選択してコミットする。


## match08 implementation (2026-12-10)

`scripts/mixed_pp_matching.py`: default 24 trials, six independent single-instance counterfactuals per trial (144 cases), fixed PP1×4 + PP2×2 placement (8 GPUs conceptually). Shared physical VRAM per rank derives from PP1 logical K anchors 4096/8192/16384, with actual PP-specific logical capacity obtained from MemoryModel. Four load categories balanced/pp2_busy/pp1_busy/random; candidate-specific B=2048/4096, heterogeneous known lengths, common target per trial, frozen match07 predictor. Baselines: free KV, least requests, KV then load, load ratio, FIFO capacity waves, least pending input tokens, PP-normalized pending input. Proposed chooses minimum predicted TTFT among supported candidates; all-risk fallback is FIFO capacity waves, not an eviction-aware timing predictor. Report all-candidate oracle regret, supported-candidate oracle regret, all-risk coverage, PP selection fraction, pre-TTFT eviction labels and PP-specific supported errors. No online multi-user routing claim. Self-test and simulator runs must be executed in the local simulator environment; no results claimed yet.


## match08 results (2026-12-10)

gh200match08: 144/144 candidates, 24/24 trials, fixed 4 PP1 + 2 PP2. [Selections](reported-results/match08_selections.csv) (216 rows) and [recomputed summary](reported-results/match08_summary.json) archived from user-provided console output. Proposed: 23/24 correct, mean TTFT 105.5457 ms, mean regret 0.4006 ms. Oracle: 105.1451 ms. PP-normalized pending: 22/24, 107.5095 ms, regret 2.3644 ms; only 1.83% mean TTFT reduction against this strong baseline. Three differing selections (trials 1,9,20), proposed gains -9.6141,+36.2141,+20.5321 ms. Capacity waves: 21/24, 110.0962 ms. No all-risk trials, no pre-TTFT eviction in proposed or oracle choices. PP1 candidate eviction classification TP51 TN45 FP0 FN0; PP2 TN48, no positive events so PP2 recall undefined. Supported TTFT MAE PP1 23.0536 ms, PP2 5.9228 ms. Single seed and simultaneous arrivals; no statistical superiority claim. Full local campaign not retrieved; preserve it separately. Move to asynchronous arrivals and measured pre-decision state, with no coefficient refit.

## 初期計画（履歴・旧番号、現行実験とは対応しない場合がある）

以下はmatch03準備時の仮説と旧計画を保存したもの。実施状況・番号は上記の現行ロードマップを参照。

### 背景と研究仮説

gh200match01/02では固定TTFT予測器がそれぞれ10/10、20/20でoracleに一致した。match02ではKV waves then loadも20/20で一致したため、定式化の追加成分が必要になる条件を分離して検証する。目的は提案手法の優位性を前提とせず、簡易指標で十分な範囲と、時間成分を考慮する必要がある範囲を明らかにすること。

match02（ユーザ報告、全20試行）:

| Method | Accuracy | Mean TTFT (ms) | Mean regret (ms) |
|---|---:|---:|---:|
| Max-free-KV | 30% | 460.32 | 356.97 |
| Least-requests | 75% | 220.67 | 117.32 |
| KV then load | 30% | 460.32 | 356.97 |
| Load/KV ratio | 65% | 149.23 | 45.88 |
| KV waves then load | 100% | 103.35 | 0.00 |
| Proposed | 100% | 103.35 | 0.00 |

Clean 11試行では両手法とも11/11、90.22 ms、regret 0。実測ではなく独立simulator上の観測値である。

## 検証項目一覧

| Campaign | 主な変数 | 検証仮説 | 予測器 | 状態 |
|---|---|---|---|---|
| gh200match03 | Weak vs Strong Queueing、候補別B | KV待ち回数の少ない候補が遅いことがある | 固定Step11 | 実装済み・実sim未実行 |
| gh200match04 | PP1/PP2、論理KV容量 | 同じGPU資源でもPPの違いで順位が変わる | 固定Step11、PP別係数 | 計画 |
| gh200match05 | GPU計算性能 | KV待ち回数・要求数が同じでも時間が異なる | GPU別独立校正 | 計画 |
| gh200match06 | 異長要求、残りDecode長、到着時刻 | 同じKV待ち回数でも実際の解放待ち時間が異なる | 状態依存の新モデル | 計画 |
| gh200match07 | RTT、帯域、KV移送量 | サーバ側TTFT最小の候補がE2E最小とは限らない | 通信成分追加 | 計画 |

順序は03→04→05→06→07。独立した一変数・対照実験を先行し、複合環境はその後に検証する。

## 共通評価規則

- 8物理GPUを想定する。match03/05/06/07のPP1対照は8論理候補、match04は4 PP1 + 2 PP2の6論理候補（計8物理GPU）。
- 同じ対象リクエストを各候補に投入する独立反実仮想を作成。候補ごとに背景状態と資源を固定し、対象req IDの観測TTFTを取得。選択後の実測情報を予測入力にしない。
- 既存の6手法（Max-free-KV、Least-requests、KV then load、Load/KV ratio、KV waves then load、Proposed）を維持。Oracleは全実行可能候補の最小観測TTFT集合。
- KV wavesの定義: 等長同時到着時に C_bg を背景要求数、M=floor(K/(L+O)) として W=floor(C_bg/M)。同点時は背景要求数、さらに固定seedの候補順。同点時にoracleを参照しない。
- 候補の容量は論理KV tokens（PPでは全段共通に収容できる系列容量）。物理バイト数、PP各段の重み/KV予算と論理容量の換算を保存。稼働中の空きKVとは区別する。
- Top-1 accuracy、1ms以内正解率、Regret平均/CDF、TTFT平均/p90/p95/p99/CDF、Spearman、候補ごとのMAE/RMSE/bias、2秒超過率を報告。
- ProposedとKV wavesの選択不一致率、不一致時の両手法の勝敗・paired TTFT差も報告する。予測上の不一致を選ぶ探索対照と、事前固定したランダム条件を別集計する。
- All complete、clean、clean/unsplit/rank適合、シナリオ別を報告。非cleanや欠測を隠さない。十分な独立seedを取る前は統計的な一般化をしない。
- 評価予測器はPhase 1の係数を固定。新係数や新モデルは独立校正・開発条件で決定し、評価データで再fitしない。
- 各campaignは別ディレクトリ、独立seed、manifestと設定/入力/profile hash、コードSHA、実効K/B、対象req ID、run logを記録。既存match01/02の成果を上書きしない。
- 初期smokeは下記の固定対照を中心に実行。ランダム確認は20試行/seedを目安（match04は120候補/seed、他は160候補/seed）。実行費用と非clean率を確認後に独立seedを追加する。

## match03: Weak Queueing vs Strong Queueing

### 仮説
Wが1小さいことによる待ち時間の減少より、Prefill + Weak Queueingの増大が大きい場合、Wだけの辞書順選択は逆転する。PP1でBのみを変更しても、非分割・十分なKVという基本式では最後の名目順位のPrefill + Weak Queueingがalpha*C*Lとなり相殺される場合がある。よってB変化だけで差が出るとは仮定しない。

### 条件
GH200、TP1/PP1、Llama-3.1-8B-Instruct、BF16、同時到着・等長、通信差なし。初期固定対照:

| Candidate | C_bg | M | B | L | O | W | Predicted TTFT (ms, approx.) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 32 | 40 | 4096 | 1024 | 64 | 0 | 687.0 |
| B | 2 | 2 | 4096 | 1024 | 64 | 1 | 376.8 |

K=M*(L+O)。計算は既存Step11、alpha=0.02032981640625、gamma1=5.651123858713064。A/Bは事前予測上の順位逆転仮説であり未観測。まず2候補を独立実行してFIFO/rank、preemption、split、KV実効容量を監査する。成功した場合も、他候補を追加して8候補試行を構成する際はoracleを事後的に作らない。

- C_bg: 1/2/4/8/16/24/32、M: 2/4/8/16/32/40、L: 512/1024/2048、O: 64/128、B: 2048/4096/8192（LがBを割り切る条件のみ）。
- W=0 vs W=1の逆転境界、W同点のB/C差、Wが支配する対照を作る。
- AのC_bgを段階的に変化させ、Bを固定した予測差・観測差の符号と交差点を比較する。
- 工程: 2候補smoke→境界対照→8候補ランダム確認（20試行）。
- 追加図: 横軸C_bg、縦軸TTFT、A/Bの予測/観測線、各候補のPrefill/Weak/Strong予測積み上げと観測総TTFT点。実測弱/強の直接分解とはしない。

## match04: PP1/PP2 mixed candidates

### 仮説
Wや要求数が同じでもPPによって弱い待ちの係数が変化し、通信やpipeline bubbleも実測に影響する。

- 物理GPU8台: PP1の4インスタンス、PP2の2インスタンス。候補選択はGPU番号ではなく論理インスタンスID。
- GH200、TP1、同じモデル、同じ物理VRAM制限の対照を作成し、Phase 1 multi_configの幾何換算を再利用。PP間の論理Kが変化するケースと、論理Kを意図的に揃えた機構対照は別集計。
- 初期対照: L=512、O=64、B=2048、PP1 C_bg=8、PP2 C_bg=9、両候補W=0になるK。固定Step11はPPを考慮するため、KV wavesの要求数優先とは異なる選択を予測し得る。
- PP帯域16 GB/s・20usを基準とし、通信感度は後続match07の別軸。固定GH200 alpha、gamma1/2を使用。
- Baselineは論理Kを比較する既存規則を維持し、補足としてPP考慮版の簡易wavesを別記。
- 追加図: PP別の予測vs観測、構成選択内訳、W同点のTTFT差。PP1/2候補数が異なることを明記。

## match05: heterogeneous GPU performance

### 仮説
同じW、または少ない要求数でも、GPUが遅ければ最小TTFTではない。

- GH200と、同一モデル・BF16・TP1のプロファイルが利用可能な別GPUを4台ずつ想定。RTX4090等は現時点で候補にすぎず、モデル名・variant・profile範囲を照合して決定。
- まず同一B/L/O/K/CでGPUのみ変更。その後W同点かつ背景要求数の交差（低速4件、高速6件など）を比較。GPUごとの余剰VRAM差を入れる条件は別集計。
- GPUごとのalpha（純Prefill）とgamma（容量待ち）をPhase 1と同じ独立実験で校正。評価対象からの再fit禁止。プロファイル不足・校正不能ならそのGPUを使用せず理由を記録。
- 追加Baseline: least-requestsを独立校正された処理性能で正規化したもの、Wをgamma*(O-1)で重み付けしたもの。
- 追加図: GPU種類別予測誤差、W同点での選択精度、計算性能比とregretの関係。

## match06: unequal lengths and staggered arrivals

### 仮説
Wは均一なKV解放波を仮定するため、残りDecode長や到着時刻が異なると容量解放時間を表せない。

- まずPP1/GH200のまま、同一Lで背景Oを64/128/256/512の混合とする。次にL=512/1024/2048の混合、最後に連続到着・既存KV占有へ進む。各段階で単一変更と全等長の対照を作る。
- 初期機構対照: Aは名目W=1、残りDecode長512、Bは名目W=2、残りDecode長32。Wは説明用で、異長の場合の算出規則を実装前に固定する。
- ルータ判断時点で利用できる空きKVブロック、待機入力トークン、実行中要求、生成済みトークン、期待出力長を採取。真の未来完了時刻と真の残り出力長はoracle診断にのみ利用する。既知の人工workload長を使う場合は理想情報条件と別記。
- 現行Step11を直接一般化できないため、新しい状態依存モデルに分離する。まずモデル外近似を明記して比較し、独立校正後にheld-out評価。異長向けの容量ベース手法は必要KV tokens基準、Wの等長近似は事前固定した代表長基準とする。
- 追加図: 残りDecode長・到着時刻に対するTTFT差、予測容量解放時刻の誤差、各手法regret。

## match07: communication-aware matching

### 仮説
サーバ側TTFTが小さくても、ネットワーク遅延や必要なKV transferが大きければE2E TTFTは最小ではない。

- まずGH200/PP1、同一計算性能と静的背景条件で、候補別のRTT（例: 0.1/1/5/10/20 ms）の差のみを導入。E2E計測に含める片道/往復を実際のリクエスト経路から確認する。
- 次に帯域（例: 1/10/25/100 Gbps）と既存KV移送量を変更する。cold requestに不要なKV移送を課さない。移送あり/再計算あり/なしの比較は同一prefix・入力条件で独立実行。
- PP内部通信とWANの要求・KV移送通信は区別。オーバーラップや二重計上に注意し、KV移送時間は転送量と帯域を事前入力とする。通信モデルはStep11とは別版。
- server-side TTFTのoracleとE2E TTFTのoracleを分離。Baselineにはnearest/RTT最小、既存KV保有量最大、通信時間付きwavesを追加。
- 追加図: RTT・帯域・移送量別のE2E TTFTとregret、通信成分付きTTFT breakdown、server-sideとE2Eの選択差。

## 実装・完了条件

各campaignでprepare/run/analyzeを作成し、既存Phase 2のprovenanceと測定・可視化を再利用する。新規シミュレーションの生成物はgitignoreし、READMEにケース数・コマンド・完了数・除外理由・結果を記載。特にmatch03/04は現行係数のまま進め、match05/06/07は先行条件整備を行う。

全手法の比較図（accuracy/mean TTFT/mean regret、TTFT/Regret CDF、予測vs観測）と、KV wavesとの差に特化したpaired delta図をPNG/PDFで保存。予測手法が優位でない場合も結果を報告する。

match03の実行コマンドは [README](README.md) に記載した。8候補×28試行で、最初の2候補だけのsmokeも機構比較として分析できる。match04–07については引き続き計画段階。BEA-inspired校正・比較スクリプトもREADMEを参照。

## Status update: 2026-12-13

| Experiment | Purpose | Status |
|---|---|---|
| match08 | Static mixed-PP matching | Completed |
| match09a | Asynchronous snapshot validation | Completed, 16/16 |
| match09b | Snapshot-based TTFT prediction | Planned |
| match09c | Asynchronous server matching | Planned |
| match10 | Unknown output length and joint Wait/Evict decisions | Planned |

match09a confirms that router-visible state can be acquired
before target insertion. Routing lag must be separated from
decision-to-first-token latency.

Reuse existing calibration coefficients initially, without
refitting on the match09a evaluation cases.

The simulator patches and compressed experiment provenance
are archived with the matching-system experiments.

## Status update: 2026-12-14

- match09b preparation: investigation/design complete; predictor and arrival-aware
  routing implementation pending. match09c/match10 remain planned.
- Reanalysis of all 16 archived match09a cases reproduced mean routing lag
  10.28645075ms. The 10ms burst target routes at 40.576389ms (lag 30.576389ms).
- Source-extracted main-loop replay with mocked IPC reproduced the delay and
  boundary behavior. This is not a new full simulator experiment.
- Routing follows backend event reception and precedes add_done. Snapshot
  normalization must explicitly handle this pre-completion state boundary.
- Proposed fix: causal arrival/completion event coordination with a backend
  horizon contract. A reader thread alone is insufficient.
- See [design and acceptance gates](MATCH09B_DESIGN.md); archived campaigns and
  frozen coefficients remain unchanged. No prediction-accuracy claim yet.

## Status update: 2026-12-14 implementation follow-up

The subsequent implementation task completed the external PP1 snapshot adapter,
three controlled prediction variants, 32 unit tests, and read-only reanalysis of
16 match09a cases. Coverage: 16/16 each. Decision-latency MAE: Static 79.4416ms,
Progress-aware 23.6965ms, Full asynchronous 7.9715ms. Results are newly saved under
`reported-results/match09b_snapshot_v1/`; see [full report](MATCH09B_RESULTS.md).

All snapshots require observed-completion boundary adaptation; none measures
residual-time accuracy inside a running batch. Full batch sequences align in
16/16 cases; mixed-batch additive timing dominates remaining positive bias.
Calibration stays frozen. This is development-data reuse, not independent
holdout or evidence of online matching/routing improvement. Arrival-aware
simulator integration and match09c remain pending.
