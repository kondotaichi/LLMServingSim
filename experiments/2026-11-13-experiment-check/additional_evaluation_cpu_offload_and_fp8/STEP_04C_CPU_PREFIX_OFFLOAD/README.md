# STEP 04C: Precomputed CPU Prefix Offload under Peak 6x

## 目的

STEP 04の従来CPU tierはGPUに無償seedされた約50%のPrefixをCPUにも保持していたため、CPU hit/H2Dが発生しなかった。同じ事前生成済みKVの配置先をGPUまたはCPUに変え、リクエスト処理で実際に必要になるCPU→GPU転送の影響を比較する。

## 条件

- Peak 6x、seed1、PP1、600件、Local、AI VRAM 23.89425 GiB/GPU、BF16、同じ厳格なNEAREST_KV Admission。
- local_gpu_seed: 従来のGPU seed（CPU tierなし）。
- local_cpu_seed: 同じreuse_prefix_toks（block切り捨て）のprecomputed KVをCPUだけにseed。GPUにはseedしない。GPU未ヒット分を通常のScheduler H2DとGPU予約で読み戻す。
- 既存実験のoracleと対称に、各requestがAdmissionされる時点で事前生成KVを提供する。全600件分を時刻0から常駐させる実験ではない。seed準備コストは両手法とも測定外。
- CPUはread-only warm-prefix bank。通常のwrite-throughを停止し、同バンクの書き換え・evictionも行わない。容量不足なら明示的に失敗。CPUバンクの容量とpeakを確認。
- Active Swapは両条件とも無効。CPUにあるKVを地域間移送する経路は今回対象外。STEP 04と同じC2C等価350.5 GB/s・2650 ns。

## 実行

```bash
BASE=experiments/2026-11-13-experiment-check/additional_evaluation_cpu_offload_and_fp8
python3 "$BASE/scripts/check_step04bc.py"
python3 "$BASE/scripts/run_step04bc.py" --step c --dry-run
python3 "$BASE/scripts/run_step04bc.py" --step c --max-parallel 2
python3 "$BASE/scripts/analyze_step04bc.py" --step c
```

04B/Cの4条件を同時に行う場合は `--step both --max-parallel 4`。既存結果は上書きしない。

## 合格条件・解釈

- 600件完走、同一ID、GPU/CPU容量内、GPU seedのCPU H2D=0、CPU seedのprefix_load_bytes > 0、cpu_tier_seeded_tokens > 0、両条件Swap/CPU write-backなし。
- 実GPU/CPU hitの合計と事前配置token数を確認。実際のhit総量が異なる場合は、転送コストのみの差とは主張しない。
- TTFT/TBT/SLO/throughput、Router待ちと実バッチ構成、H2D volume/回数、GPU/CPU peakを比較。既存のkv_migration metadataはprecomputed seedの量であり、実際の地域間転送ではない。H2Dはkv_offload.jsonで判定。
- 既存のRouterは最終KV需要を基準に待たせるので、CPU配置だけではAdmissionの緩和効果は測れない。ここでは事前配置KVの取得コストを分離する。
- 同時多発時のCPU→GPU帯域競合はシミュレータの既存FIFO近似。PP2・地域間移送との統合はこのペアを確認してから行う。
