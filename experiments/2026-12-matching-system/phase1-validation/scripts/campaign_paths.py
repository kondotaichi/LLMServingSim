"""Resolve stable campaign IDs independently of human-readable result directory names."""
import argparse
import json
import re
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]/"results"
LABELS={
    "smoke02":"01-smoke02-GPUごとの係数校正が必要",
    "gh200cal01":"02-gh200cal01-GH200向け係数校正",
    "gh200held01":"03-gh200held01-未観測条件でも高精度",
    "gh200multi01":"04-gh200multi01-複数GPUでも有効",
    "gh200skew01":"05-gh200skew01-負荷偏在時にPP2の精度低下",
    "gh200comp01":"06-gh200comp01-PP2の主な誤差要因はPrefill",
}

def campaign_id(path):
    name=Path(path).name
    m=re.match(r"^\d+-([A-Za-z0-9_]+)-",name)
    if not m:
        return name
    label=m.group(1)
    # A manually named folder in the screenshot may contain a typo.
    # Only correct it if the manifest independently identifies heldout cases.
    if label=="gh200comp01" and name.startswith(("3-","03-")):
        manifest=Path(path)/"cases.json"
        if manifest.is_file():
            cases=json.loads(manifest.read_text())
            if len(cases)==24 and all(re.match(r"^pp[12]_b\d+_l\d+_o\d+_(none|weak|strong|both)$",c["case_id"]) for c in cases):
                return "gh200held01"
    return label

def resolve_campaign(label,root=ROOT):
    root=Path(root)
    if not re.fullmatch(r"[A-Za-z0-9_-]+",label):
        raise ValueError(f"Invalid campaign ID: {label}")
    candidates=[p for p in root.iterdir() if p.is_dir() and campaign_id(p)==label] if root.is_dir() else []
    if len(candidates)>1:
        raise ValueError(f"Ambiguous campaign {label}: {candidates}")
    return candidates[0] if candidates else root/label

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--apply",action="store_true",help="Rename known completed campaigns")
    p.add_argument("--stage-reports",action="store_true",help="Stage only README.md and report_*.png, not raw output")
    a=p.parse_args()
    if a.stage_reports and not a.apply:
        p.error("--stage-reports requires --apply")
    plan=[]
    for label,name in LABELS.items():
        src=resolve_campaign(label)
        dst=ROOT/name
        if not src.is_dir():
            raise SystemExit(f"Missing campaign: {label}")
        if not (src/"cases.json").is_file():
            raise SystemExit(f"Missing case manifest: {src}")
        if src!=dst and dst.exists():
            raise SystemExit(f"Destination already exists: {dst}")
        plan.append((src,dst))
    for src,dst in plan:
        print(f"{src.name} -> {dst.name}")
    if not a.apply:
        return
    for src,dst in plan:
        if src!=dst:
            src.rename(dst)
    if a.stage_reports:
        paths=[]
        for _,dst in plan:
            for folder in [dst]+[p for p in dst.iterdir() if p.is_dir() and (p/"cluster.json").is_file()]:
                for f in [folder/"README.md",*folder.glob("report_*.png")]:
                    if f.is_file():
                        paths.append(str(f))
        if not paths:
            raise SystemExit("No generated reports to stage")
        subprocess.run(["git","add","-f","--",*paths],check=True)
        print(f"Staged {len(paths)} reports; review git status before committing.")

if __name__=="__main__":
    main()
