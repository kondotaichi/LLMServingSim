# STEP 04 — Peak 6x予備比較

STEP03後、実際の論文条件で seed1 の local_only / local_only_swap / kv_redirect_pp / kv_redirect_pp_swap を同じ修正版で比較。STEP02の機能確認は実機E2E精度の保証ではない。CPU Prefix tierは無効。既存再検証の入力をそのまま使い、ルータ方針・配置・ネットワーク・VRAMを保持。CPU転送はSTEP02Cと同じ350.5 GB/s・2650 ns。地域間stagingは従来値。

```bash
S=experiments/2026-11-13-experiment-check/additional_evaluation_cpu_offload_and_fp8/STEP_04_CPU_OFFLOAD_VALIDATION
python3 "$S/../STEP_05_CPU_OFFLOAD_SIMULATION/scripts/run.py" --pilot
python3 "$S/../scripts/summarize.py" "$S/results" --expected 4 --requests 600
````

各600件完走、同一ID、転送統計、TTFT/TBT、VRAM待ち、Swap発動有無を確認。Routerの将来容量予約によりSwapが0回でも、その事実を報告し、設定を勝手に緩めない。必要なら実験条件を追加して別結果として扱う。未実行。
