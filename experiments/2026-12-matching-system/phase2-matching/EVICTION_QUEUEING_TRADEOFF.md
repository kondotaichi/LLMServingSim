# Strong queuing と Active KV Eviction のトレードオフ

更新日: 2026-12-08
対象: Phase 2 / match05–06c、今後の match10

## 1. 現時点の理解

旧 capacity-wave モデルは出力終了までのKV容量を予約する近似で、等長の場合の収容数は $M=\lfloor K/(L+O)\rfloor$ だった。これはエンジンが実際に全出力分を予約していたという意味ではない。保守的な admission を仮定するため、待機（Strong queuing）が増え得る一方、収容済み要求の容量不足は避けやすい。

match06 の動的KV予算モデルでは、block単位で処理済みtokenに応じてKVを確保し、要求ごとに完了時に解放する。未使用の将来出力分を予約しないため、旧モデルより早く後続要求を開始できる場合がある。その反面、先行要求の完了前に追加KVの確保が不能になる可能性が顕在化する。

**定式化の変更が実際のEvictionを新たに発生させたわけではない。** match05の同じ実行結果を再分析して、旧近似が表現しなかった現象を新モデルが識別できるようになった。Strong queuingを緩和するための積極的な受入がEvictionを増やすか、またどの程度TTFTを改善するかは、方針を介入して比較するmatch06cの仮説である。

本資料のEvictionは実行中要求のactive KVを退避・破棄するPreemptionを指し、未使用prefix cacheの置換とは区別する。

## 2. 容量制約と発生条件

block幅 $b$、処理済みtoken数 $p_j(n)$、iteration $n$ における予定処理token数 $q_j(n)$ とする。

$$
R_b(p)=b\lceil p/b\rceil,\quad
F(n)=K-\sum_{j\in\mathcal A(n)}R_b(p_j(n)),\quad
\Delta k_j(n)=R_b(p_j(n)+q_j(n))-R_b(p_j(n)).
$$

完了済み要求は集合から取り除く。未開始要求の占有は0。Decode優先の候補列をバッチ上限 $B$、sequence上限、KV制約を満たす最大の連続prefixに縮める。

$$
m^*(n)=\max\left\{m:\ \sum_{j=1}^m q_j(n)\le B,\ 
\sum_{j=1}^m\Delta k_j(n)\le F(n)\right\}.
$$

- Strong queuing: 新規要求がKV制約により待機するが、既存要求は進行でき、自然な完了・解放を待てる。
- Eviction: 対象のlegacy LLMServingSim schedulerでは、実行可能なprefixが空（$m^*=0$）になり、退避可能なdecode要求が存在すると退避を試みる。復元時にはreload容量も必要。任意の部分集合の実行不能とは同義でない。
- Weak queuing: 計算・バッチ予算等による待機。現行のweak/strong時間の計上は近似であり、混合batchを因果的に分離できるとは主張しない。

同じKV容量不足を原因とするが、Strong queuingとEvictionは同一のトリガーではない。単純な $\sum_j(L_j+O_j)>K$ はEvictionの十分条件でもない。

## 3. match06b: 観測済み結果

ユーザ報告（2026-12-08）、GH200 / PP1 / burst / 既知入出力長、match05の384ケースの独立simulator観測を再利用。manifest SHA256: 2202c462518bd37d7991b46a8feeb4079b00114be599d2ef7dd3fab00ac98689。評価データからの再fitなし。ただし開発時に同一データを参照しており独立holdoutではない。

| ラベル | TP | FP | FN | TN | Accuracy |
|---|---:|---:|---:|---:|---:|
| 対象TTFT以前の明示的Eviction | 96 | 0 | 0 | 288 | 100% |
| 全runの明示的Eviction | 96 | 0 | 17 | 271 | 95.57% |

17件は対象TTFT以降にのみEvictionが発生。前後判定はログイベント順序で行い、simulator時刻差ではない。384件全ての前後ラベルが有効だった。

predicted-safe（288件）: MAE 12.32 ms、RMSE 22.24 ms、MAPE 3.46%、R² 0.99931。実測clean（271件）: MAE 11.91 ms、MAPE 3.44%。safeの事後選別なしで評価可能だった。

8候補×48試行: risk-screened、dynamic-fallback、least-pending-tokensはいずれも48/48 oracle一致、平均54.45 ms、選択先のTTFT以前のEvictionは0/48。Free KVは2/48でEviction、平均351.27 ms。平均safe候補6/8、全risk試行0。したがって予測可能性は示せたが、risk-screeningによる追加の発生率削減やEviction許容によるTTFT改善はまだ示していない。

## 4. Wait vs Eviction の仮説

例（説明用、未測定）: K=4096 tokens、既存A/BのKVが各1536、残存Decodeが各256、対象Cの入力1536、空き1024。新規Prefill全体が入らないが既存Decodeは完了まで進行できる容量がある。Waitは自然な解放を待つ。Proactive EvictionはBを退避させることでCを優先できる可能性がある（バッチ・復元・以後の容量も満たすことが必要）。

$$
\Delta T_{\rm target}=\widehat T_{\rm wait}-\widehat T_{\rm evict}.
$$

$\Delta T_{\rm target}>0$ なら対象TTFTはEvictが有利。しかし被退避要求のTBT、完了時間、再計算/転送、後続要求の待機、スループットが悪化し得るため、対象TTFTのみで判断しない。逆に既存decodeが進行不能な状態では単なるWaitは実行可能でない。Eviction禁止は事前admissionと組み合わせる。

## 5. match06c: 小規模な反実仮想対照

- 同一GPU、KV予算、背景要求・進捗、対象arrival、入出力長、Bを固定し、Wait / Reactive Eviction（既存scheduler）/ Proactive Eviction（明示的な退避と対象優先）を比較する。
- Waitは事前admissionにより将来decodeの容量を確保する方針。単に既存Evictionを無効化してdeadlockを起こす実験にしない。事前admissionが必要な条件と、同じ判断時点から純粋に待機可能な条件を分ける。
- 初期はPP1、既知出力長、少数の既存要求。KV余裕・残存出力長・対象入力長・同時数・CPU GPU帯域を段階的に変え、短い残存長対長い残存長、余裕あり対逼迫を比較。
- Proactiveは実際に退避時刻・対象・KV量・復元時刻を制御する。Reactiveと混同しない。engineに必要なhookは実装時に分離し既定挙動を変えない。
- router待ちを含むarrival起点のTTFT、全要求のTTFT、被退避/全要求のTBT（最大gap/P99）、E2E、throughput、SLO達成率、退避・復元回数/bytes、完了数を報告。真の出力長・観測結果によるoracleは診断用。
- 同じ初期状態・方針の実行可能性を確認し、失敗/deadlockも記録。対象TTFT改善と既存ユーザへの悪影響のpaired差、Pareto境界、SLO制約下の勝者を可視化。最初からEviction-aware予測器の精度を主張しない。
- 終了条件: 方針による差を実測でき、Evictが有利/不利/実行不能となる条件を整理できたらPP拡張へ進む。詳細モデルの統合はmatch10。利益が見られなければ理由と負の結果を残す。

## 6. match10: Wait/Evictionを決定集合に追加

match07でPP2モデル、match08で固定PP混在選択、match09で非同期到着・進捗、match10で未知出力長の扱いと方針選択を統合する。既知長oracleと推定長（過去分布/分位点等）を比較し、過去・現在の観測だけで予測する。

サーバ集合 $\mathcal S$、行動集合 $\mathcal E=\{\mathrm{wait},\mathrm{evict}\}$。実行可能な組の集合 $\mathcal F(t)\subseteq\mathcal S\times\mathcal E$ は容量、受入、当該engineの退避/復元制御能力、既存要求のSLOを反映する。evictは必要時に許容する方針であり、常に強制退避する意味ではない。victim選択はまず事前固定方針とし、必要なら別の変数へ拡張する。

$$
(s^*,e^*)=\arg\min_{(s,e)\in\mathcal F(t)}
\left[T_{\rm WAN}(u,s)+\widehat T_{\rm server}(s,e)+
\lambda\,\widehat C_{\rm impact}(s,e)\right].
$$

$C_{\rm impact}$ は既存要求への追加遅延等をms換算したコスト。二重計上を避ける。Phase 2ではWANを0または固定し、Phase 3で時変WANを追加する。代替として既存要求の最大TBT / SLO違反率制約のもと、対象TTFTを最小化する。どちらも全候補riskなら無条件に退避するのではなく実行可能な待機/別サーバ/受付制御fallbackを定義する。

Eviction側のKV状態は $z_j(n)\in\{0,1\}$ （GPU resident）として

$$
F(n)=K-\sum_j z_j(n)R_b(p_j(n)).
$$

退避/復元（または再計算）・待機・転送帯域・CPU空き容量・状態遷移を追加する。転送の基本近似は $T_{\rm out}=D_{\rm KV}/BW_{\rm out}$、$T_{\rm in}=D_{\rm KV}/BW_{\rm in}$（単位整合、固定latency・競合・overlapを別扱い）。対象TTFT後の復元は対象TTFTに加算せず既存要求への影響に含める。校正/holdoutを分離する。

比較: server-only dynamic/risk-screened、Wait-only、Reactive-only、Evict方針固定、joint server/action、oracle。予測器の誤差、実行可能率、方針一致、regret、TBT/E2E/SLO、制御時間を計測。最終的なWAN・PP構成・動的負荷との統合はPhase 3/4。

## 7. 関連研究と位置づけ

- [vLLM optimization](https://docs.vllm.ai/en/stable/configuration/optimization/): 頻繁なPreemptionは性能上の問題、V1の既定はrecompute。
- [PKAS (HPDC 2026)](https://doi.org/10.1145/3806645.3807819): 将来KV使用量予測に基づくadmission。
- [FastServe (NSDI 2026)](https://www.usenix.org/conference/nsdi26/presentation/wu-bingyang): iteration-level preemptive scheduling。
- [MC²](https://ieeexplore.ieee.org/abstract/document/11662646/): TTFT/TBTを考慮したKV管理。
- [Stint](https://arxiv.org/abs/2611.20106): 長出力のPreemptionとCPU退避・復元（preprint）。

Eviction予測、Preemption、予測admission単体は新規性を主張しない。固定PPインスタンスが広域分散し、AI-and-RAN由来のKV制約・WAN・時変需要が存在する条件における推論先と受入/退避方針の同時選択を主たる貢献候補とする。先行研究との差分検証が必要。
