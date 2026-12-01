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
