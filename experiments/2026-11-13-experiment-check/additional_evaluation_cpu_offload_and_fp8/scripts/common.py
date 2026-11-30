import csv, hashlib, json, os, shlex, subprocess, sys
from pathlib import Path
BASE = Path(__file__).resolve().parents[1]
ROOT = next(p for p in BASE.parents if (p / "serving").is_dir())
def rel(p): return str(p.resolve().relative_to(ROOT))
def run(dest, config, dataset, count, extra, swap, sources=(), cpu_prefix_tier=False, kv_cache_dtype="auto"):
    if kv_cache_dtype not in ("auto", "fp8"):
        raise ValueError(f"Unsupported KV dtype: {kv_cache_dtype}")
    dest = dest.resolve()
    if dest.exists(): raise FileExistsError(f"Preserve or move existing run: {dest}")
    for p in [dataset, *sources]:
        if not p.is_file(): raise FileNotFoundError(p)
    dest.mkdir(parents=True)
    for node in config["nodes"]:
        node["cpu_mem"].update(mem_bw=350.5, mem_latency=2650)
    cfg = dest / "cluster.json"
    cfg.write_text(json.dumps(config, indent=2))
    cmd = [sys.executable, "-m", "serving", "--cluster-config", rel(cfg),
           "--dataset", rel(dataset), "--num-reqs", str(count),
           "--max-num-batched-tokens", "8192", "--block-size", "16",
           "--dtype", "bfloat16", "--kv-cache-dtype", kv_cache_dtype,
           "--enable-chunked-prefill", "--enable-prefix-caching",
           "--kv-transfer-accounting", "physical",
           "--inputs-root", str(dest/"inputs"), "--output", str(dest/"requests.csv"),
           "--kv-offload-summary-output", str(dest/"kv_offload.json"), "--log-level", "WARNING"]
    cmd += extra
    if cpu_prefix_tier:
        cmd += ["--cpu-prefix-tier"]
    if swap:
        cmd += ["--cpu-kv-swap"]
    (dest/"command.txt").write_text(shlex.join(cmd)+"\n")
    profile = ROOT/"profiler/perf/GH200/meta-llama/Llama-3.1-8B-Instruct"/("bf16-kvfp8" if kv_cache_dtype == "fp8" else "bf16")
    files = [cfg, dataset, *sources, *profile.rglob("*.csv"), *profile.rglob("*.yaml"), ROOT/"configs/model/meta-llama/Llama-3.1-8B-Instruct.json"]
    if not (profile/"meta.yaml").is_file(): raise FileNotFoundError(profile)
    (dest/"sha256.json").write_text(json.dumps({rel(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
    for name,args in {"commit":["rev-parse","HEAD"],"status":["status","--short"],"submodules":["submodule","status","--recursive"],"diff":["diff","HEAD","--binary"]}.items():
        (dest/(name+".txt")).write_bytes(subprocess.check_output(["git",*args],cwd=ROOT))
    with (dest/"run.log").open("w") as log:
        r = subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,TEMPORARILY_DISABLE_PROTOBUF_VERSION_CHECK="true"))
    (dest/"exit_code.txt").write_text(str(r.returncode))
    if r.returncode: raise RuntimeError(f"Failed: {dest}")
    with (dest/"requests.csv").open() as stream:
        rows=list(csv.DictReader(stream))
    if len(rows)!=count: raise RuntimeError(f"Incomplete: {dest}")
    if not (dest/"kv_offload.json").is_file(): raise RuntimeError(f"Missing swap stats: {dest}")
