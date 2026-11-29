# STEP 02A / 02B functional verification (2026-11-28)

## 判定

STEP 02AはPASS。STEP 02Bでは**単一GPU・TP1・PP1・BF16のActive Swap発動、D2H/H2D、4/4完走、転送ノードから演算への依存関係を確認**した。ただし、fallbackの進行停止、部分ブロックの会計、転送完了時刻とallocator解放の対応に残課題があり、02B全体の合格とはしない。性能の優劣の評価、STEP 02C、PP2、FP8は実施していない。

## 既存実装の保全と範囲

`preservation/before/`に変更前の全serving Pythonソース、root/submoduleのworking/index差分、HEAD、status、SHA-256を保存。`preservation/preflight.log`に実行結果を保存。ローカルにはphysical・CPU prefix tier・Active Swap実装が存在し、構文と必須マーカー検査を通過した。HEADだけでは実行コードを再現できないため、保存済み差分/ソースを併用すること。

**今回の変更はこのSTEP 02フォルダ内だけ**。serving実装の保存時SHA-256との一致を再検査済み。他の再検証、Q11 worker、FP8、docs、submoduleの既存変更を編集・reset・stash・commitしていない。`preservation/validation_versions.json`に利用profileのハッシュを記録。

実行環境は既存Docker image `llmservingsim-sim:local`（Linux、Python 3.10、既存ASTRA-Sim binary）。ホストはDarwin/Python 3.9。Dockerではrepoをread-only、STEP 02のみread-writeでマウントし、networkを無効にした。依存ライブラリやビルドの更新なし。ローカルの機能テストはPython 3.9でも動作するようRequestを直接構築する。CLI経路はDockerの実行で別途検証。

## 決定的な入力

`configs/decode_growth.jsonl`: 独立prefixの4件、同時到着0 ns、各input=16、output=80。生成IDはrequest間で重ならない。prefixによる容量節約に依存しない。

`prepare.py`は実際のMemoryModelから容量を導出する。モデルは`meta-llama/Llama-3.1-8B-Instruct`、GH200 BF16 profile、block size=16、token budget=64、max sequences=4、chunked prefill/prefix caching有効。

| 項目 | 値 |
|---|---:|
| 重み | 16,060,522,496 bytes |
| KV 1 block / rank | 2,097,152 bytes |
| GPU KV予算 | 33,554,432 bytes = 16 blocks |
| GPU総予算 | 16,094,076,928 bytes |
| 全件Prefill | 4 blocks |
| 各request単体の最大 | 6 blocks |
| 全件の最終需要 | 24 blocks |
| CPU容量（通常） | 1 GiB |
| 転送設定（固定） | 450 GB/s、2650 ns |

到着負荷を増やす方式ではなく、DecodeのKV成長で満杯にする。需要は設定上のblock丸め上限であり、後述のpartial-block counter問題を隠さない。

## 結果

| 条件 | CLI終了 | 完走 | Active Swap | 結果 |
|---|---|---:|---|---|
| no_swap | timeout 124 | 0/4 | 0 | 全active KVをGPUに保持したまま進行停止 |
| prefix_only | timeout 124 | 0/4 | 0 | CPU tierへの非同期storeは発生するがActive Swapではない。進行停止 |
| active_swap | 0 | 4/4 | out=1, in=1 | D2H/H2D各8 MiB、preempt=1 |
| cpu_small (2 MiB) | timeout 124 | 0/4 | fallback=4（bounded scheduler test） | 8 MiB victimをCPUに置けずresident-deferが進行停止 |
| cpu_zero | 1 | 0/4 | fallback=4（bounded scheduler test） | 進行停止後のCPU利用率表示でZeroDivisionError |

CLIのタイムアウトはwall time 30秒。`exit_status.txt`とrun.logを各条件に保存した。失敗条件のCSV/最終summaryは生成されない。timeoutを成功として扱わない。`run.sh`自体は各条件のstatusを保存して続行するため、各exit_statusを確認すること。

Active Swapの根拠:

- `results/active_swap/requests.csv`: unique request 0–3が正常終了。preempt_count=1、swap_out_count=1、swap_out_bytes=swap_in_bytes=8,388,608。
- request #3をbatch49で退避、batch80で復元。`results/functional/active_swap.json`にbatchごとのrequest/computed tokens、転送量、GPU/CPU counter変更を記録。初回batchでは4件のPrefillを同時収容し、退避はDecode中に発生した。
- CPU peak=8 MiB、終了時0。GPU peakは総予算16,094,076,928 bytes以下。GPU cache evictionは144 tokens / 4 calls。swap_outのunlockによりLRU対象となり、eviction/free後に他requestのKVに再利用される。cache treeはfinished prefixを保持できるため、終了時のGPU KVが0になることは要求しない。
- GPU残存prefixの専用テスト: 16 tokensを退避後、GPU evictionを行わず復元。D2H=2 MiB、H2D=0、再lock成功、CPU使用量は元に戻る。
- バイト数はblock alignmentを検査。1 GPUなのでper-rank bytes=instance合計。複数rankへの一般化は未検証。

## 転送時間と依存関係

`kv_offload.json`の推定時間は各方向 `2650 + 8388608 / 450 = 21291.351111 ns`（21.291351 µs）。D2H/H2Dを各1回課金し、prefix load/storeはいずれも0。これはqueueingを含まない既存summaryの解析式であり、独立した転送実測時間ではない。

`results/graph_checks.json`と保存済み`.et`を検査した結果:

- batch49: `MEM_STORE_NODE_kv_evict_0_WEIGHT`、tensor_size=8,388,608。
- batch80: `MEM_LOAD_NODE_kv_load_0_WEIGHT`、tensor_size=8,388,608。
- それぞれのバッチ内292個のCOMP_NODEすべてが転送ノードに推移的に依存。D2H/H2D完了前の演算開始を禁止する依存辺を確認。
- PP1は同時inflight上限1。次batchは現在batchの完了後に送られるため、このケースの次batch演算にも完了順序が付く。

ただしPython allocatorはschedule中にswap_outでunlockし、evict_prefix_cacheでfreeする。swap_inもH2D完了前にCPU counterをfreeする。これらはtrace送信前の論理会計で、転送完了callbackに紐づく物理block owner/予約管理ではない。**「実メモリ解放そのものがD2H完了後」という厳密な条件は未達/未立証**。演算依存が正しいことと混同しない。D2HとH2Dが同じbatchに同居するケースの相互依存、転送中のCPU tier再利用、PP2 overlapもこの結果では保証しない。

## 検出した残課題

1. resident-defer fallbackは全requestが新blockを必要とすると進行できない。no_swap/prefix_only/CPU不足で再現。bounded testは49回目のDecode境界でNoneを検出して停止し、CLIは30秒で打ち切る。既存CLIにはこのdeadlockの終了判定がない。
2. 部分block会計: 単独requestでcomputed=17のとき、block丸め需要4 MiBに対しGPU counterは2 MiB。`partial_block_accounting_audit`で記録。admissionのceil計算とcache-tree由来の実使用counterに差があり、block容量の厳密な検証は未合格。Swap byte alignmentが正しくても容量会計全体の正しさは証明しない。
3. 上記の転送完了に対応したallocator解放/再利用イベントがない。今後はpending D2H/H2D ownershipを実装・計測し、実転送完了と比較する必要がある。
4. CPU容量0ではmainの利用率表示にゼロ除算がある。CPU不足自体の検証は非ゼロ2 MiB条件で切り分けた。
5. `prefill_requested_tokens`集計はこのcache-miss workloadで0となり、request数/Prefill完了の証拠として使用できない。

本作業では共有serving/submoduleの修正を行わず、再現入力と証拠を保全した。これらを解消する前に02Bを全面PASSにしたり、02Cの性能比較へ進めたりしない。

## 再現コマンド

リポジトリルートで実行。Docker imageは既存のものを使用する。`run.sh`はLinux/Python 3.10以上のsim環境向け。

```bash
STEP=experiments/2026-11-13-experiment-check/additional_evaluation_cpu_offload_and_fp8/STEP_02_ACTIVE_KV_SWAP_CHECK
python3 "$STEP/scripts/preflight.py"
python3 "$STEP/scripts/prepare.py"
python3 "$STEP/scripts/test_functional.py"
bash "$STEP/scripts/run_docker.sh"
python3 "$STEP/scripts/check_swaps.py" "$STEP/results/active_swap/requests.csv" --expected-requests 4 --expect swap
```

Active Swapのみ再実行する場合:

```bash
bash "$STEP/scripts/run_docker.sh" active_swap
```

保存済みgraph検査（ホストのprotobuf 6.33.5 / generated 7.35.1のversion guardのみ既存の環境変数で回避。依存packageは変更しない）:

```bash
TEMPORARILY_DISABLE_PROTOBUF_VERSION_CHECK=true python3 "$STEP/scripts/check_graphs.py"
```

完全なLinux sim環境内で実行する場合:

```bash
bash "$STEP/scripts/run.sh"
python3 "$STEP/scripts/check_graphs.py"
```

`results/functional/*.json`は実Scheduler/MemoryModelを使うが、batch完了時刻は人工clock（各100000 ns）。性能・実転送時間の測定には使用しない。CLI/ASTRA-Sim結果とは明確に区別する。既存成果物を消さず、再実行時は同一条件のSTEP 02内出力のみ更新する。
