# STEP 01 — CPU–GPU転送性能

## 目的
GH200の明示的なCPU↔GPUコピーを測定し、既存ASTRA-Simの T = L + S/BW に与える実効帯域・固定遅延の候補を求める。FP8プロファイルとは独立で、モデル・HF tokenは不要。

## Phase A: 基礎測定
- H2D/D2H、同時双方向（別バッファ・ストリーム）、pinned/pageable、4 KiB〜1 GiB、warmup 5、30反復。
- ホスト壁時計（コピー発行・同期を含む）を測定。これはCUDA kernel時間や純粋なC2C物理遅延ではない。小サイズの実測とfit残差も確認する。
- duplexのbytesは片方向あたり。両方向合計帯域と区別する。
- 転送元・先を事前確保、初期化し、結果を端点でチェック。帯域はdecimal GB/s、時間ns。
- 本測定はアイドルGPUで行う。FP8ジョブとは別GPU/別PBSジョブで実行し、同じGPUを共用しない。

## 実行（Miyabi、リポジトリルート）
```bash
STEP=experiments/2026-11-13-experiment-check/additional_evaluation_cpu_offload_and_fp8/STEP_01_C2C_PROFILE
qsub "$STEP/scripts/measure.pbs"
```
既存のMiyabi PBS設定を参考にした。SIFが異なる場合は C2C_SIF を qsub -v で指定。デフォルトのgroupはgj26、queueはdebug-g。実際の利用可能設定に合わせる。
pinnedのみ先行する場合:
```bash
qsub -v C2C_MEMORY=pinned "$STEP/scripts/measure.pbs"
```

結果は results/<PBS_JOBID>/ に保存。samples.csv、summary.csv、fits.json、meta.json、commit.txtを確認する。再実行は別job IDを使う。
fitは方向・メモリ種別ごとに行う。全サイズへの単一線形回帰が適切か、summaryと残差を確認してから採用値を決める。片方向の帯域をduplex合計帯域で置き換えない。

## Phase B: 追加検証（未着手）
- 実際のKVブロックコピー経路でのAPI/パッキング等の追加コスト。
- Prefill/Decode同時実行による競合・overlap、PP2の各GPU、必要ならサイズ帯別fit。
- ASTRA-Simに設定可能な単位・方向別パラメータを確認し、候補値と近似限界をREPORT.mdに記録。

## 完了条件
Phase A/Bの実測とfit誤差に基づき cpu_mem.mem_bw / mem_latency の候補を定める。現時点ではコードのみ準備、GPU実行未検証。

## Phase B: CUDA Event / synthetic compute overlap
Phase A results: [REPORT.md](REPORT.md). Phase B measures one-copy and repeated-copy idle CUDA Event time, repeated copies concurrent with BF16 GEMMs (prefill-like M=1024 and decode-like M=16, K=N=8192), plus compute-only baselines. Each sample measures wall time, per-stream event duration and interval intersection using a shared anchor. These are synthetic compute proxies, not actual vLLM attention/decoding; stream interval overlap is not proof of hardware-level concurrency. Compare paired baseline/contended copy and compute slowdown, only interpreting cases with measured interval overlap. Repeated copies help cover longer compute intervals. Phase B uses separate job and output directory, without changing FP8 or Phase A.

```bash
qsub "$STEP/scripts/measure_overlap.pbs"
``

Results: results/overlap-<jobid>/samples.csv, summary.csv, meta.json and provenance. GPU execution has not yet been verified.
