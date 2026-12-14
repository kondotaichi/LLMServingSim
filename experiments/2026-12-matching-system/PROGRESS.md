# Matching-system progress

更新日: 2026-12-14。ブランチ: `experiment/matching-system`。
今回の範囲は調査・再現・設計。Simulator本体と予測器の実装は行っていない。

## 研究経緯と現在地

README、Phase 1/2 README、FOLLOWUP_EVALUATIONを確認した。初期計画の
「未実行」記載と旧match番号は履歴であり、日付の新しい結果を優先する。

- Phase 1: 実機v1からGH200独立校正へ。元の実機係数とGH200係数を区別。
- match01–04: 静的候補選択、容量・負荷・Weak/Strong競合と入力長境界を検証。
- match05–06b: 固定Waveの限界から増分KV確保・個別完了解放へ。384ケースの
  再分析でsafe 288件、risk 96件。独立holdoutではない。
- match06c: Wait/Reactive/Proactiveの機構対照。Evictionは対象TTFTを改善する
  場合があるが背景TBTとのトレードオフがあり、safe選択と最短TTFTは同義でない。
- match07: PP2近似へ拡張。48ケース、24対照。PP別supported集合が違う。
- match08: 固定PP1×4+PP2×2、物理8GPU・論理6候補。24試行、提案23/24一致、
  regret平均0.4006ms。強い単純baselineとの差は小さく、単一seedの静的評価。
- match09a: 非同期到着下の事前snapshot取得16/16。予測・サーバ選択は未評価。
  当時はdirty treeで、準備HEAD=f5c63ed、検証修正=41e7231。
  保存patchと実行時ツリーの完全同一性は未検証という制約を維持する。
- 次: match09bでsnapshot予測、match09cで非同期matching、match10で未知出力長と
  Wait/Evict選択。今回はmatch09bの設計まで。

## Routing Lag調査結果

調査基準HEAD: `971a416e6f1b63ad3e5f589550e404c8be1394af`。
`serving/__main__.py`のread_wait→current更新→routing→add_doneの順序を確認。
到着チェック自体ではなく、GPUイベントの受信までroutingを呼ばない構造が原因。
`Controller.read_wait`はWaitingまで同期読取する。壁時計の処理時間とsim時刻の
遅れを混同しない。

`k4096_t10_burst_background/run.log`の40–44行では40.576389msの完了通知後に
snapshotが出ており、背景のcomputed_tokens=0、scheduled_tokens=1536/512。
その後にadd_doneで進捗を反映している。従ってsnapshotの時刻と完了反映フェーズを
セットで扱う必要がある。10ms到着との差は **30.576389ms**。

| 保存ログ16件の再集計 | ms |
|---|---:|
| Routing Lag 平均 | 10.28645075 |
| 中央値 | 4.769096 |
| 最大 | 30.576389 |
| Arrival-to-first-token 平均 | 106.3932619375 |
| Decision-to-first-token 平均 | 96.1068111875 |

最小再現は現行main-loop先頭をAST抽出し、IPC・router出力をmockして実行した。
10ms到着→40.576389ms判断を再現。完了の1ns前・同時・1ns後も確認し、1ns後の
到着は次の61.902430msまで待つ。これは呼出しタイミングの再現であり、ASTRA-Simの
新規フル実行や修正後の性能検証ではない。保存ログ16件の再分析と併せて原因を確認した。

追加のコード上の懸念: idle時刻ジャンプ分岐は全instance idleを検査していない。
複数instanceでの因果順序・時刻逆行は今後の再現対象であり、本16件では未検証。

## 修正案と予測器設計

詳細: [MATCH09B_DESIGN.md](phase2-matching/MATCH09B_DESIGN.md)。

- GPU完了と到着を統合するイベント管理を提案。GPUがbusyでも到着時にqueueへ
  追加し、GPUの実行開始は従来の空きslot・容量制約に従う。
- 同時刻はcompletion反映→依存要求release→安定順routing→scheduleとする新契約。
  既存route-before-doneとの差を明記し、legacy再現モードと分けて評価する。
- 現行IPCではidle GPUへの過去時刻投入を一般に扱えない。backendのadvance-until/
  arrival wakeup契約が必要。別thread化のみでは解決しない。今回コード変更なし。
- 外部の純粋関数予測器を設計。immutable snapshotからcommitted進捗とin-flight予約を
  分離し、残余処理、個別KV解放、chunked prefillをforward simulationする。
- match09aのpre-add_done snapshotは、その時点で受信済みのcompletionだけを使う
  adapterで明示的に正規化。未来の実測完了時刻・TTFTは予測器に渡さない。
- v1 target output_tokensが全系列長である点を補正（背景は生成長、v2は補正不要）。
  PP1から開始し、PP2はstage状態不足時にunsupportedとする。
- GH200 alpha=0.02032981640625、gamma1=5.651123858713064、
  gamma2=5.676767775784311を固定。過大経過時間のin-flight、Eviction、未知長等は
  無理にTTFTを出さず理由とcoverageを報告する。再fitしない。

## 実行した検証・成果物

リポジトリルートで実行（標準ライブラリのみ、出力先は既存campaign外）:

```bash
python3 experiments/2026-12-matching-system/phase2-matching/scripts/investigate_routing_lag.py > /tmp/match09b-routing-lag.json
git diff --check
```

結果: 16件のattempt完了、対象ID/到着時刻、snapshot直前のbackend cycle、
first token>=decision>=arrival、保存集計との一致、6境界ケースのassertが成功。
小さい証跡を [match09b_routing_lag_audit.json](phase2-matching/reported-results/match09b_routing_lag_audit.json)
に保存。各ケースの時刻・ログ行・入力/ログ/ソースSHA256を含む。再実行時の
source_headは現在のHEADになるため、保存証跡との比較は時刻・hash等の項目別に行う。

変更対象はこの研究配下のAGENTS/PROGRESS、READMEの導線、FOLLOWUPの追記、設計書、
調査スクリプト、小さい監査JSONのみ。既存のresults/model配下9,650ファイルを
SHA256で保全確認済み（9,650/9,650一致）。研究配下以外のtracked diffも作業開始時の
binary diffと完全一致し、監査入力/ソースhashと新規文書リンクの検証も成功した。
過去実験の未コミット変更・未追跡ファイル・dirty submoduleを
維持し、明示した関連ファイルのみstageする。

## 次の実装タスク（今回未実施）

1. Snapshot adapterとPP1予測器を別モジュールで実装し、schema/予約/進捗の単体検証。
2. 既存16件を新campaignへ再分析。境界adapter利用率、unsupported理由、decision
   latency誤差を報告。開発用再利用でありholdout扱いしない。
3. 到着イベント対応は独立のSimulator改修として実装。busy/idle混在、同時刻、
   session、容量retry、PP/DP/PD、analytical/ns3の因果順序と終了条件を検証。
4. 係数を固定した新規到着offset・長さ・seedによる独立評価後にmatch09cへ進む。

未達事項: 修正後のフルsim、TTFT予測精度、matching精度、backend protocol実装。
今回の結果からTTFT改善率・予測精度は主張しない。
