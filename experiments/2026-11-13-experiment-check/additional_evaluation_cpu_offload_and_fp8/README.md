# CPUオフロード・FP8追加評価計画

更新日: 2026-11-30

## 方針
CPUオフロードを主評価（RQ1: VRAM空き待ちと転送コスト、RQ2: 地域間KV移送・拠点内PPとの比較・併用効果）、FP8は補足評価（RQ3: 量子化後の容量制約と提案手法の適用条件）とする。性能向上は仮説であり結果を先取りしない。

## 進行中の作業との分担
- CPU追加評価は今回の範囲で一区切り（ユーザー報告のSTEP05主要8手法×3 seeds、STEP06 workload sensitivity seed1）。全13手法や混在条件の評価完了を意味しない。今後はFP8 KVのSTEP08を優先。
- 既存評価の再検証は [re-evaluation](../re-evaluation/) で進行中。STEP 00は成果の受入・回帰基準の記録に限定し、同じ18 runを再実行しない。
- FP8プロファイル取得は別チャットで進行中。STEP 06/07は成果物の受入・互換性確認・不足分の調整を担当し、重複ジョブや同時編集を避ける。
- STEP 02の主要修正は e0964ca に反映済み。CPU Prefix tierとActive Swapの混在は未解決のため主評価から除外。実機E2E検証は別途必要。

## 既存再検証の基準条件
Peak 6x、RAN VRAM 75%固定、GH200 8台（東京4・鹿児島4）、各GPU AI予算23.89425 GiB、Llama-3.1-8B-Instruct、TP1、PP1/2、各600件、seed 1/2/3、需要70:30、BF16、B=8192、max_num_seqs=1024。6手法: local_only, pp_only, redirect_cold, redirect_cold_pp, kv_redirect_only, kv_redirect_pp。PPは拠点内。詳細は既存再検証の設定を正とする。

## 進捗
| 状態 | STEP | 目的 | 依存 |
|---|---|---|---|
| 既存作業進行中 | [STEP 00: 既存結果の確認](STEP_00_EXISTING_RESULTS_CHECK/README.md) | 既存再検証と重複させず、比較基準を固定する。 | なし（既存再検証は別作業で進行中） |
| 実測済み | [STEP 01: CPU–GPU転送性能](STEP_01_C2C_PROFILE/README.md) | CPU転送モデルの実効帯域・固定遅延を実測する。 | なし |
| 主要検証済み（混在条件等は残課題） | [STEP 02: Active KV Swap機能検証](STEP_02_ACTIVE_KV_SWAP_CHECK/README.md) | 性能比較前に退避・復元とメモリ収支を検証する。 | なし（STEP 01と並行） |
| 実施済み | [STEP 03: 同時処理件数スイープ](STEP_03_CONCURRENCY_SWEEP/README.md) | GPU常駐・Recompute・Active Swapを比較し容量境界を確認。 | STEP 01,02 |
| 実施済み（Swap/CPU read未発動） | [STEP 04: Peak 6x予備比較](STEP_04_CPU_OFFLOAD_VALIDATION/README.md) | seed 1の8手法とCPU Prefix tier追加2条件で比較可能性を確認。 | STEP 03 |
| ローカル実行・機構確認済み | [STEP 04B: Active KV Swap](STEP_04B_ACTIVE_KV_SWAP/README.md) | Localの将来KV予約を緩和した条件でSwapとRecomputeを比較。 | STEP 04 |
| ローカル実行・機構確認済み | [STEP 04C: CPU Prefix Offload](STEP_04C_CPU_PREFIX_OFFLOAD/README.md) | 事前生成済みPrefixのGPU/CPU配置を比較し、実H2Dを課金。 | STEP 04 |
| 主要8手法×3 seeds完了（ユーザー報告） | [STEP 05: Peak 6x本評価](STEP_05_CPU_OFFLOAD_SIMULATION/README.md) | 既存6手法＋CPU Prefix配置＋厳格/緩和Swap・再計算の13手法×3 seeds（39 run）。最大4並列。PP2オフロード併用は追加検証。 | STEP 04B,04C |
| seed1実施済み（ユーザー報告） | [STEP 06: Workload sensitivity](STEP_06_WORKLOAD_SENSITIVITY/README.md) | 到着負荷・到着間隔を変えた3条件×5手法。追加4x/5xは保留。 | STEP 05 |
| 任意・後回し | [STEP 05B: Weight Offload](STEP_05B_WEIGHT_OFFLOAD/README.md) | 重みオフロードは別機構として検討。 | STEP 01 |
| 実測bundle受入済み・実環境check待ち | [STEP 06: BF16＋FP8 KVプロファイル受入](STEP_06_FP8_KV_PROFILE/README.md) | 別チャットで進行中のFP8プロファイルを受け入れ、利用可能性を検証する。 | なし（外部作業の成果待ち） |
| 別チャット進行中 | [STEP 07: W8A8プロファイル受入・整備](STEP_07_FP8_W8A8_PROFILE/README.md) | 別チャットのFP8作業と連携し、W8A8構成を正しく扱う。 | 外部FP8作業（STEP 06とは独立に進行可） |
| 実行準備済み | [STEP 08: FP8環境の容量制約評価](STEP_08_FP8_EVALUATION/README.md) | 量子化後も提案手法が有効となり得る条件を定量化する。 | STEP 00,06,07（取得済み構成から段階的に開始可） |
| 未着手 | [STEP 09: 結果統合](STEP_09_FINAL_ANALYSIS/README.md) | RQ1〜RQ3の回答と研究発表用の図表を整理する。 | STEP 05,08 |

## 運用
- STEP 03→04→04B/04C→05の順に実行する。04B/Cは独立して最大4並列で実行可能。STEP 05Bは必須依存ではない。FP8系は別作業と同期して STEP 08へ進む。
- 各STEPのREADMEに目的・作業・完了条件を記載。実行時にscripts/、configs/、REPORT.mdを追加する。空ディレクトリや未実行の結果は作らない。
- 実施ごとに正確なコマンド、設定、コードSHA、submodule SHA、profile variant、出力パス、誤差・制約を記録。大容量生成物はコミットしない。
- 実験完了ごとに進捗を更新し、論理的に分離したコミットを作る。
