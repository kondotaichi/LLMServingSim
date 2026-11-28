"""Regression check: compare two requests.csv files on their shared columns.

Usage: python3 compare_csv.py <reference.csv> <candidate.csv>
Exits non-zero if any shared column differs for any request.
"""
import csv
import sys


def load(path):
    with open(path) as f:
        reader = csv.DictReader(f)
        rows = {(r["instance id"], r["request id"]): r for r in reader}
        return reader.fieldnames, rows


def main():
    ref_cols, ref = load(sys.argv[1])
    cand_cols, cand = load(sys.argv[2])
    shared = [c for c in ref_cols if c in cand_cols]
    added = [c for c in cand_cols if c not in ref_cols]
    diffs = {}
    if ref.keys() != cand.keys():
        print(f"request sets differ: {len(ref)} vs {len(cand)}")
        sys.exit(1)
    for key, r in ref.items():
        for col in shared:
            if r[col] != cand[key][col]:
                diffs.setdefault(col, 0)
                diffs[col] += 1
    print(f"requests={len(ref)} shared_columns={len(shared)} added_columns={added}")
    if diffs:
        print(f"MISMATCH columns: {diffs}")
        sys.exit(1)
    print("IDENTICAL on all shared columns")


if __name__ == "__main__":
    main()
