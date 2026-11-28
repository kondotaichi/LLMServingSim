# Peak 6x 再検証用実行セット

対象：RAN VRAM 75%固定、GH200 8台（東京4・鹿児島4）、Llama-3.1-8B-Instruct、6手法 × seeds 1/2/3 = 18 run、各600件。TP=1、PP=1/2。AI VRAMは各GPU 23.89425 GiB。需要配分70:30。

**準備用スクリプトのみ作成済み。シミュレーション・結果検証は未実行。**

## 実験の目的と比較手法

AIに利用できるGPUメモリが限られる状況で、2段パイプライン並列化（PP=2）によってモデルを分割し、KVキャッシュに利用できる容量を増やすことで、VRAM空き待ちとTTFTを改善できるかを確認する。同時に、PPの通信・実行によってTBTが増加するトレードオフを調べる。

**元の実験は「東京―鹿児島間にPPの2段を配置する実験」ではない。** PPの組は同一拠点内で構成する。WAN/APNを含む地理的サービング環境において、拠点内PPとリダイレクトを組み合わせる有効性を評価している。東京―鹿児島間をまたぐPPの有効性を主張するには、別の配置・通信条件での実験が必要になる。

PPだけの効果と、リダイレクトとの組み合わせの効果を分けるため、次の対応で比較する。

| PPなし | PPあり | 比較で確認する内容 |
|---|---|---|
| `local_only` | `pp_only` | リダイレクトなしでのPPの効果 |
| `redirect_cold` | `redirect_cold_pp` | KVを再計算するリダイレクトでのPPの効果 |
| `kv_redirect_only` | `kv_redirect_pp` | KVを移送するリダイレクトでのPPの効果 |

`local_only` と `kv_redirect_pp` の比較だけでは、PPとKV移送の効果を切り分けられない。上記3組の比較を主に用いる。

## 固定する条件

| 項目 | 条件 |
|---|---|
| モデル | `meta-llama/Llama-3.1-8B-Instruct` |
| GPU性能プロファイル | GH200 |
| GPU台数 | 合計8台、東京4台・鹿児島4台 |
| PP=1 | 1 GPUのモデルインスタンス8個 |
| PP=2 | 2 GPUのモデルインスタンス4個、TP=1 |
| PPの組 | 東京 `(0,1)`、`(2,3)`、鹿児島 `(4,5)`、`(6,7)` |
| 物理VRAMの想定 | 1 GPUあたり95.577 GiB |
| RANによるVRAM占有 | 全GPUで75%固定 |
| AI利用可能VRAM | 1 GPUあたり23.894250 GiB |
| リクエスト | 各手法・各seed 600件、seed 1/2/3 |
| 地理的需要配分 | 東京420件・鹿児島180件 |
| 入力・出力 | 平均入力3,860 tokens、平均出力279.59 tokens |
| 負荷 | Peak 6x。リクエスト数を増やすのではなく到着時刻を圧縮 |
| 最大同時系列数 | 1,024 |
| バッチのトークン上限 | 8,192 |
| KVブロック | 16 tokens |
| 重み精度 / KV精度 | bfloat16 / auto |
| Chunked prefill / Prefix caching | ともに有効 |

両拠点とも到着負荷を増やすが、需要配分は70:30である。両拠点が同じ混雑度になることや、同時に飽和することを意味しない。

PP=2のワークロードは、PP=1と同じリクエスト・到着時刻・トークン数・prefix reuseを用い、GPUの割当IDをPPグループIDへ変換する。GPUを増設する比較ではない。

### 通信パラメータは2種類に分けて確認する

| 用途 | 設定元 | 元の値 |
|---|---|---|
| ASTRA-SimのGPU間通信（PP層間通信） | クラスタJSON | `link_bw=16` GB/s、`link_latency=20000` ns |
| ルータ側のバックボーン帯域 | workerのCLI | `--gpu-backbone-bandwidth-gbps 10.7` |
| APN固定伝搬遅延 | workerのCLI | `--apn-fixed-propagation-ns 300500` |
| 拠点内KV伝搬遅延 | workerのCLI | `--intra-site-kv-propagation-ns 50000` |
| 拠点間KV伝搬遅延 | workerのCLI | `--inter-site-kv-propagation-ns 5000000` |
| KV staging | workerのCLI | 297.8 GB/s、2,650 ns |

**10.7 Gbps・300.5 usを、そのままPP層間通信の設定値として説明しない。** ルータのCLI設定とASTRA-Simのクラスタ設定は別である。元の実験の再現では両方を保持する。

## 実行環境とコード状態の保存

ホストのMacでDocker Desktop等を起動し、次を実行する。

```bash
cd /Users/taichikondo/LLMServingsim-NS3/LLMServingSim
bash scripts/docker-sim.sh
```

既存コンテナには再接続し、なければイメージ・コンテナを作成する。以降のシミュレーションはLinuxコンテナ内で行う。MacホストではLinux用ASTRA-Simバイナリを直接実行できない。

```bash
cd /app/LLMServingSim
```

ASTRA-Simが未ビルドの場合は次を実行する。

```bash
bash scripts/compile.sh
```

使用するのはanalytical backendと保存済みGH200プロファイル。実GPU8台やvLLMの再プロファイルは不要。ns-3による実測ではない。

実行前のコード状態を本フォルダ配下へ保存する。

```bash
mkdir -p experiments/2026-11-13-experiment-check/re-evaluation/provenance
git rev-parse HEAD > experiments/2026-11-13-experiment-check/re-evaluation/provenance/commit.txt
git status --short > experiments/2026-11-13-experiment-check/re-evaluation/provenance/worktree_status.txt
git diff > experiments/2026-11-13-experiment-check/re-evaluation/provenance/worktree.diff
git submodule status > experiments/2026-11-13-experiment-check/re-evaluation/provenance/submodules.txt
git -C astra-sim diff > experiments/2026-11-13-experiment-check/re-evaluation/provenance/astra_sim.diff
```

未追跡ファイルは `git diff` に含まれないため、使用するものは別途保存する。モデル設定・GH200プロファイルも版を記録・保存する。実行スクリプトをコピーしてもシミュレータ本体の版は固定されない。

## 入力の確認

```bash
ls configs/model/meta-llama/Llama-3.1-8B-Instruct.json
ls profiler/perf/GH200/meta-llama/Llama-3.1-8B-Instruct/bf16/meta.yaml
ls profiler/perf/GH200/meta-llama/Llama-3.1-8B-Instruct/bf16/tp1
ls experiments/2026-08-25-storyline/03_geographical_offload_merit/configs/airan_hongo_imbalanced_active20_pp1.json
ls experiments/2026-08-25-storyline/03_geographical_offload_merit/workloads_ai_70_30/hongo_peak_6x_repeat600_seed1_ai70_30.jsonl
ls experiments/2026-08-21-local-hongo-workload-gh200-test/placements/hongo_users_8gpu.csv
ls experiments/2026-08-21-local-hongo-workload-gh200-test/placements/hongo_gh200_gpus.csv
```

本フォルダの準備スクリプトはPeak 6xだけを読み込む。旧 `prepare_ran75_fixed.py` のようにPeak 1〜6x一式は必要ない。元入力が欠けている場合は別ワークロードで代用しない。

## 実行コマンド

以下は将来実行するコマンド。コンテナ内のリポジトリルートで順番に実行する。

```bash
cd /app/LLMServingSim
python3 experiments/2026-11-13-experiment-check/re-evaluation/scripts/prepare.py && \
bash experiments/2026-11-13-experiment-check/re-evaluation/run.sh && \
bash experiments/2026-11-13-experiment-check/re-evaluation/analyze.sh
```

`prepare.py` は元のPP=1設定とPeak 6x seed 1のワークロードを読み、固定75%のPP=1/2設定、seed 1/2/3のワークロード、配置CSVを本フォルダへ保存する。既に `inputs/` があれば上書きせず停止する。seed 2/3の到着間隔・セッション拠点割当の生成は元スクリプトの実装をコピーしている。

`run.sh` は各seedの6手法を並列実行し、seed 1・2・3を順番に実行する。1 runのみ実行する例：

```bash
PEAK6_REPRO_SEED=1 bash experiments/2026-11-13-experiment-check/re-evaluation/scripts/run_worker.sh kv_redirect_pp 6
```

各runは正常終了時に `complete` を表示する。`skip complete` は既存結果の再利用であり、新たな完走確認ではない。600行かつ内訳列を持つ既存CSVはスキップされる。再計算する場合は対象runを退避する。実行中のrunは移動しない。

## 保存先

すべて本フォルダを基準とする。

| パス | 内容 |
|---|---|
| `inputs/configs/pp1.json`, `pp2.json` | 固定75%のクラスタ設定 |
| `inputs/workloads/seedN/pp1.jsonl`, `pp2.jsonl` | seed別入力 |
| `inputs/placements/` | ユーザー・GPU配置 |
| `results/seedN/<method>/` | requests.csv、metadata.json、users.csv、gpus.csv |
| `logs/seedN/<method>.log` | シミュレーションログ |
| `astra_inputs/seedN/<method>/` | ASTRA-Sim用生成入力・トレース |
| `analysis/` | 18 runの指標・ペア比較CSV |
| `figures/peak_6x/` | エラーバー付き図、TTFT内訳、CDF（PNG/PDF） |

元の03/04の結果には書き込まない。集計は本フォルダの結果だけを読む。作図は同名画像を上書きする。

## 3 seedsの集計・エラーバー付き図

`analyze.sh` は `summarize_peak6_repro.py`、`plot_peak6_repro.py`、`plot_peak6_breakdown_seed_ranges.py` をこの順に実行する。18 runがそろってから実行する。

- `analysis/peak_6x_repro_by_seed.csv`：6手法 × 3 seeds = 18行のTTFT指標。
- `analysis/peak_6x_repro_paired_improvements.csv`：seedを対応させた提案手法と各baselineの比較。
- `figures/peak_6x/repro_mean_sd_errorbars.{png,pdf}`：各seedのP95 TTFT・2秒達成率の平均 ± 標本標準偏差（ddof=1）。seed別の点も表示。
- `figures/peak_6x/08_all_methods_ttft_breakdown.{png,pdf}`：全6手法の平均TTFT内訳とseed別平均TTFTの最小〜最大。
- `04_kv_migration_pp_ablation`：6手法比較、`03_intra_site_pp_effect`：local_onlyとpp_only、`06_pp_effect_with_kv_recomputation`：Cold redirectを含むPP有無、`02_kv_cache_migration_effect`：Cold redirectとKV redirect。

内訳とCDFは各seed 600件、計1,800件を結合する。内訳のエラーバーはseed間の最小〜最大であり、標準偏差付き図とは定義が異なる。いずれも95%信頼区間ではない。内訳作図では各seedの600件と集計CSVの平均値の一致を検査する。

seed 2/3は到着間隔とセッション単位の拠点割当を再生成する。トークン内容・600件・東京420件/鹿児島180件・最終送信時刻を維持する。モデル推論の乱数だけを変更する実験ではない。

作図にはNumPy・pandas・Matplotlibと日本語フォントが必要。MacはHiragino Sans、LinuxはNoto Sans CJK JP等を使用する。Macで作図する場合はホスト側リポジトリルートから `analyze.sh` を実行できる。

旧フォルダのTBT CDF・横結合/縦結合図・Peak 1x/6x比較を作る専用スクリプトは、本実行セットには移植していない。それらは旧出力先や他負荷のCSVを参照するため、そのまま実行すると本フォルダの再検証結果を描かない。TBT統計は次節のローカルCSVを読むコマンドで確認する。

## 完了確認とseed 1のTTFT・TBT集計

以下は本フォルダで再実行したseed 1の結果を読み込み、`analysis/pp_effect_seed1_statistics.csv` を保存する。シミュレーション結果自体は変更しない。NumPyが必要になる。

```bash
python3 - <<'PY'
import ast
import csv
from pathlib import Path
import numpy as np

target = Path('experiments/2026-11-13-experiment-check/re-evaluation/analysis')
results = target.parent / 'results/seed1'
methods = ('local_only', 'redirect_cold', 'kv_redirect_only', 'pp_only',
           'redirect_cold_pp', 'kv_redirect_pp')
summary = []
for method in methods:
    path = results / method / 'requests.csv'
    with path.open(newline='') as stream:
        requests = list(csv.DictReader(stream))
    assert len(requests) == 600, (path, len(requests))
    ttft = np.asarray([float(r['e2e_ttft_ns']) for r in requests]) / 1e6
    tbt = np.asarray([x for r in requests for x in ast.literal_eval(r['ITL'])]) / 1e6
    assert len(tbt) == 167154, (path, len(tbt))
    for metric, values, slo in (('TTFT', ttft, 2000), ('TBT', tbt, 200)):
        assert np.isfinite(values).all() and (values >= 0).all(), (path, metric)
        row = dict(method=method, seed=1, metric=metric, n=len(values),
                   mean_ms=float(values.mean()), median_ms=float(np.median(values)),
                   p95_ms=float(np.quantile(values, .95)),
                   p99_ms=float(np.quantile(values, .99)), max_ms=float(values.max()),
                   slo_ms=slo, slo_attainment_percent=float(100 * (values <= slo).mean()),
                   mean_router_capacity_wait_ms=float(np.mean(
                       [float(r['router_capacity_wait_ns']) for r in requests])) / 1e6,
                   mean_pp_transfer_ms=float(np.mean(
                       [float(r['pp_transfer_ns']) for r in requests])) / 1e6)
        summary.append(row)
        print(method, metric, f"mean={row['mean_ms']:.2f} ms",
              f"max={row['max_ms']:.2f} ms",
              f"SLO={row['slo_attainment_percent']:.3f}%")
target.mkdir(parents=True, exist_ok=True)
with (target / 'pp_effect_seed1_statistics.csv').open('w', newline='', encoding='utf-8-sig') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
PY
```

`mean_pp_transfer_ms` はリクエストに記録された累積PP通信時間の平均であり、1回の層間転送の遅延ではない。TTFTの内訳を積み上げる際は、既存解析スクリプトの定義を用いる。

### 指標の読み方

- TTFT：`e2e_ttft_ns` をmsに変換し、600リクエストを集計する。2,000 ms以下を達成とする。
- TBT：`ITL` に含まれる全トークン間隔をmsに変換して集計する。200 ms以下を達成とする。
- TBT達成率：トークン間隔単位の割合。全間隔が200 ms以下となるリクエストの割合とは異なる。
- TPOT：リクエスト内の平均生成間隔。最大TBTや全トークン間隔の分布の代用にはしない。
- VRAM空き待ち：`router_capacity_wait_ns`。PPによる改善要因を確認する。
- PP通信：`pp_transfer_ns`。PPの追加コストを確認する。

## 保存済みseed 1結果との照合

以下は元実験の保存済み統計であり、本書の作成に伴う新規実行値ではない。

| 手法 | 平均TTFT [ms] | TTFT 2秒達成率 | 平均TBT [ms] | 最大TBT [ms] |
|---|---:|---:|---:|---:|
| ローカル処理のみ | 1,550.63 | 65.33% | 9.21 | 121.54 |
| ローカル処理＋PP=2 | 1,042.56 | 77.67% | 13.98 | 174.12 |
| KV再計算リダイレクト | 853.37 | 85.67% | 10.64 | 184.65 |
| KV再計算リダイレクト＋PP=2 | 435.91 | 94.67% | 16.64 | 220.11 |
| KV移送リダイレクト | 636.69 | 98.67% | 9.42 | 199.71 |
| KV移送リダイレクト＋PP=2 | 170.41 | 100.00% | 14.25 | 174.12 |

対応するPPなしの方式と比較すると、平均TTFTの低下率はローカル処理で約32.8%、KV再計算リダイレクトで約48.9%、KV移送リダイレクトで約73.2%となる。一方、平均TBTはいずれも増加する。PPはすべての遅延を一律に短縮する方式ではなく、メモリ容量の制約を緩和して初回応答を改善する代わりに、生成中の間隔が増える場合がある。

KV移送＋PP=2ではseed 1の最大TBTが174.12 msとなり、全167,154間隔が200 ms以下となる。ただし、この結論を他seedへ一般化しない。KV再計算＋PP=2は最大220.11 msであり、全トークン間隔が200 ms以下という条件を満たさない。

## 解釈上の注意

1. 結果は実機WAN上で計測した性能ではなく、GH200プロファイルを使うシミュレーションである。
2. PPの段は同一拠点内にあり、拠点間WANをまたぐPP配置の検証ではない。
3. `link_bw` のGB/sと、ルータCLIのGbpsを混同しない。
4. 旧設定の可変RAN負荷、29.2%条件、Peak 5x、seed結合結果を混在させない。
5. 再実行時に `skip complete` が出た場合は、既存CSVの再利用として記録する。
6. 保存済み値と異なる場合は、コード差分・プロファイル・入力・設定・seedを先に確認する。旧結果に合わせるためのパラメータ調整は再現とは分ける。
7. 2026-10-11のRTX 4090実機検証は、上記GH200・高負荷・地理的構成の精度を直接保証するものではない。そこで得た平均TTFTの約5〜7%という誤差を、本実験の最大TBTやSLO達成率の誤差として用いない。

## 元実験の参照元

以下は由来・照合用。再検証の実行には上記のローカルスクリプトを使用する。

- [固定75%の設定・ワークロード生成](../../2026-08-25-storyline/04_proposed_method/scripts/prepare_ran75_fixed.py)
- [各手法の実行条件と出力先](../../2026-08-25-storyline/04_proposed_method/scripts/run_ran75_fixed_worker.sh)
- [PP=2のクラスタ設定](../../2026-08-25-storyline/04_proposed_method/configs/airan_ran75_fixed_pp2.json)
- [TTFT解析・比較グループ](../../2026-08-25-storyline/04_proposed_method/scripts/analyze_peak5.py)
- [TBTのseed 1解析](../../2026-08-25-storyline/04_proposed_method/scripts/plot_peak6_all_methods_tbt_cdf.py)
- [保存済みseed 1統計](../../2026-08-25-storyline/04_proposed_method/analysis_ran75_fixed_timing_split/peak_6x_ttft_tbt_statistics_seed1.csv)
- [元実験のワークロード説明](../../2026-08-25-storyline/04_proposed_method/WORKLOAD.md)
- [RTX 4090実機比較の検証レポート](../../2026-10-11-q8-sim-validation/report.md)

## 入力準備後に実行が失敗した場合の再開

`inputs/` が作成済みなら `prepare.py` を再実行せず、次で再開する。`&&` によりシミュレーション失敗時には解析を開始しない。workerは失敗ログのパスと末尾を表示する。

```bash
cd /app/LLMServingSim
bash experiments/2026-11-13-experiment-check/re-evaluation/run.sh && \
bash experiments/2026-11-13-experiment-check/re-evaluation/analyze.sh
```

設定とデータセットはシミュレータ内部で `../` が付加されるため、workerからはリポジトリ相対パスで渡す。出力先は絶対パスを維持する。

## 6手法の並列実行

`run.sh` は同時に6手法を起動し、そのseedの全手法が終了した後に次のseedへ進む。各runのASTRA-Sim入力・結果・ログは分離される。失敗したseedでは全workerの終了を待って停止し、解析には進まない。

既に逐次版を実行中なら、起動したターミナルでCtrl+Cを押し、元のシェルプロンプトへ戻ったことを確認してから再開する。同一runを二重起動しない。完了済みCSVはスキップし、未完了runは再実行する。再実行時に未完了runのログは上書きされる。
