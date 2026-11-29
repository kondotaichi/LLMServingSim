#!/usr/bin/env python3
"""Read existing PP/migration results without rerunning or rewriting them."""

import csv
import hashlib
import json
from pathlib import Path


FOLLOWUP = Path(__file__).resolve().parents[1]
EXPERIMENT = FOLLOWUP.parents[2]
REEVALUATION = EXPERIMENT / "re-evaluation"
METHODS = (
    "local_only", "redirect_cold", "kv_redirect_only",
    "pp_only", "redirect_cold_pp", "kv_redirect_pp",
)


def fingerprint():
    # Preserve content identities for all saved results, inputs, figures, and
    # provenance. Runtime traces and caches are deliberately not included.
    hashes = {}
    for folder in ("results", "inputs", "analysis", "figures", "provenance"):
        for path in sorted((REEVALUATION / folder).rglob("*")):
            if path.is_file():
                hashes[str(path.relative_to(REEVALUATION))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def number(row, key):
    return int(float(row.get(key) or 0))


def main():
    before = fingerprint()
    model = json.loads((next(p for p in FOLLOWUP.parents if (p / "serving").is_dir())
                        / "configs/model/meta-llama/Llama-3.1-8B-Instruct.json").read_text())
    head_dim = model.get("head_dim", model["hidden_size"] // model["num_attention_heads"])
    bytes_per_token = 2 * model["num_key_value_heads"] * head_dim * model["num_hidden_layers"] * 2
    cases = []
    for seed in (1, 2, 3):
        for method in METHODS:
            directory = REEVALUATION / "results" / f"seed{seed}" / method
            with (directory / "requests.csv").open() as handle:
                reader = csv.DictReader(handle)
                columns = reader.fieldnames
                rows = list(reader)
            pp = 2 if method in ("pp_only", "redirect_cold_pp", "kv_redirect_pp") else 1
            migrated = [r for r in rows if number(r, "kv_migration_tokens") > 0]
            metadata = json.loads((directory / "metadata.json").read_text())
            cases.append({
                "seed": seed, "method": method, "pp": pp,
                "requests": len(rows),
                "unique_request_ids": len({r["request id"] for r in rows}),
                "preemption_count_present": "preempt_count" in columns,
                "preemptions": sum(number(r, "preempt_count") for r in rows),
                "swap_outs": sum(number(r, "swap_out_count") for r in rows),
                "kv_prefix_records": len(migrated),
                "positive_latency_kv_transfers": sum(number(r, "kv_migration_latency_ns") > 0 for r in migrated),
                "unaligned_migration_token_counts": sum(number(r, "kv_migration_tokens") % 16 != 0 for r in migrated),
                "migration_payload_mismatches": sum(
                    number(r, "kv_migration_bytes") != number(r, "kv_migration_tokens") * bytes_per_token
                    for r in migrated
                ),
                "unaligned_input_lengths": sum(number(r, "input") % 16 != 0 for r in rows),
                "last_computed_tokens_unaligned": sum(
                    (number(r, "input") + number(r, "output") - 1) % 16 != 0 for r in rows
                ),
                "private_tail_page_bytes_per_request_per_rank": bytes_per_token * 16 // pp,
                "git_commit_recorded": metadata.get("git_commit_hash"),
                "has_batch_allocator_history": False,
            })
    after = fingerprint()
    assert before == after, "Existing reevaluation artifacts changed during read-only audit"
    output = FOLLOWUP / "results/existing_impact"
    output.mkdir(parents=True, exist_ok=True)
    (output / "reevaluation_sha256.json").write_text(json.dumps(before, indent=2) + "\n")
    with (output / "audit.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cases[0]))
        writer.writeheader()
        writer.writerows(cases)
    report = {
        "runs": len(cases), "requests": sum(r["requests"] for r in cases),
        "all_runs_have_600_unique_requests": all(r["requests"] == r["unique_request_ids"] == 600 for r in cases),
        "preemptions": sum(r["preemptions"] for r in cases),
        "swap_outs": sum(r["swap_outs"] for r in cases),
        "kv_prefix_records_including_free_local_seeding": sum(r["kv_prefix_records"] for r in cases),
        "positive_latency_kv_transfers": sum(r["positive_latency_kv_transfers"] for r in cases),
        "migration_payload_mismatches": sum(r["migration_payload_mismatches"] for r in cases),
        "unaligned_input_lengths": sum(r["unaligned_input_lengths"] for r in cases),
        "last_computed_tokens_unaligned": sum(r["last_computed_tokens_unaligned"] for r in cases),
        "existing_files_unchanged": True, "hashed_files": len(before),
        "performance_impact_quantified": False,
        "limitation": "Saved per-request CSVs do not prove per-batch block reservations or corrected timing.",
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
