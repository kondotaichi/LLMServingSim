# CPUオフロード・FP8追加評価計画

更新日: 2026-11-28

## 方針
CPUオフロードを主評価（RQ1: VRAM空き待ちと転送コスト、RQ2: 地域間KV移送・拠点内PPとの比較・併用効果）、FP8は補足評価（RQ3: 量子化後の容量制約と提案手法の適用条件）とする。性能向上は仮説であり結果を先取りしない。

## 進行中の作業との分担
- 既存評価の再検証は [re-evaluation](../re-evaluation/) で進行中。STEP 00は成果の受入・回帰基準の記録に限定し、同じ18 runを再実行しない。
- FP8プロファイル取得は別チャットで進行中。STEP 06/07は成果物の受入・互換性確認・不足分の調整を担当し、重複ジョブや同時編集を避ける。
- CPUオフロードの未コミット実装は別作業ツリーに存在する可能性がある。変更を保全してから統合する。本コミットは計画文書のみ。

## 既存再検証の基準条件
Peak 6x、RAN VRAM 75%固定、GH200 8台（東京4・鹿児島4）、各GPU AI予算23.89425 GiB、Llama-3.1-8B-Instruct、TP1、PP1/2、各600件、seed 1/2/3、需要70:30、BF16、B=8192、max_num_seqs=1024。6手法: local_only, pp_only, redirect_cold, redirect_cold_pp, kv_redirect_only, kv_redirect_pp。PPは拠点内。詳細は既存再検証の設定を正とする。

## 進捗
| 状態 | STEP | 目的 | 依存 |
|---|---|---|---|
| 既存作業進行中 | [STEP 00: 既存結果の確認](STEP_00_EXISTING_RESULTS_CHECK/README.md) | 既存再検証と重複させず、比較基準を固定する。 | なし（既存再検証は別作業で進行中） |
| 未着手 | [STEP 01: CPU–GPU転送性能](STEP_01_C2C_PROFILE/README.md) | CPU転送モデルの実効帯域・固定遅延を実測する。 | なし |
| 未着手 | [STEP 02: Active KV Swap機能検証](STEP_02_ACTIVE_KV_SWAP_CHECK/README.md) | 性能比較前に退避・復元とメモリ収支を検証する。 | なし（STEP 01と並行） |
| 未着手 | [STEP 03: Weight Offload](STEP_03_WEIGHT_OFFLOAD/README.md) | CPU配置でGPU重み占有を減らし、転送コストを評価可能にする。 | STEP 01（機能改修は先行可） |
| 未着手 | [STEP 04: CPU Offload妥当性検証](STEP_04_CPU_OFFLOAD_VALIDATION/README.md) | シミュレータのオフロード動作と実機を比較する。 | STEP 00,01,02,03 |
| 未着手 | [STEP 05: CPU Offload本評価](STEP_05_CPU_OFFLOAD_SIMULATION/README.md) | 提案手法に対するCPUオフロードの性能・併用効果を比較する。 | STEP 04 |
| 別チャット進行中 | [STEP 06: BF16＋FP8 KVプロファイル受入](STEP_06_FP8_KV_PROFILE/README.md) | 別チャットで進行中のFP8プロファイルを受け入れ、利用可能性を検証する。 | なし（外部作業の成果待ち） |
| 別チャット進行中 | [STEP 07: W8A8プロファイル受入・整備](STEP_07_FP8_W8A8_PROFILE/README.md) | 別チャットのFP8作業と連携し、W8A8構成を正しく扱う。 | 外部FP8作業（STEP 06とは独立に進行可） |
| 未着手 | [STEP 08: FP8環境の容量制約評価](STEP_08_FP8_EVALUATION/README.md) | 量子化後も提案手法が有効となり得る条件を定量化する。 | STEP 00,06,07（取得済み構成から段階的に開始可） |
| 未着手 | [STEP 09: 結果統合](STEP_09_FINAL_ANALYSIS/README.md) | RQ1〜RQ3の回答と研究発表用の図表を整理する。 | STEP 05,08 |

## 運用
- STEP 01/02は並行着手可能。STEP 03の実装は先行可能。STEP 04→05は妥当性確認後に進める。FP8系は別作業と同期して STEP 08へ進む。
- 各STEPのREADMEに目的・作業・完了条件を記載。実行時にscripts/、configs/、REPORT.mdを追加する。空ディレクトリや未実行の結果は作らない。
- 実施ごとに正確なコマンド、設定、コードSHA、submodule SHA、profile variant、出力パス、誤差・制約を記録。大容量生成物はコミットしない。
- 実験完了ごとに進捗を更新し、論理的に分離したコミットを作る。
