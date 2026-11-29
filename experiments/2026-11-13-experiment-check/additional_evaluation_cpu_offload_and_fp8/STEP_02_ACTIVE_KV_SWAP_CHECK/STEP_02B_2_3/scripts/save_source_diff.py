#!/usr/bin/env python3
"""Record the 02B-2 source delta relative to its saved pre-change files."""

import difflib
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parents[1]
ROOT = next(parent for parent in HERE.parents if (parent / "serving/core").is_dir())
BEFORE = HERE / "preservation/step02b2_before_20261129_104027/serving"
FILES = ("__main__.py", "core/memory_model.py", "core/request.py",
         "core/scheduler.py")


def main():
    patch = []
    manifest = {}
    for name in FILES:
        previous = (BEFORE / name).read_bytes()
        current = (ROOT / "serving" / name).read_bytes()
        patch.extend(difflib.unified_diff(
            previous.decode().splitlines(keepends=True),
            current.decode().splitlines(keepends=True),
            fromfile=f"before/serving/{name}",
            tofile=f"after/serving/{name}",
        ))
        manifest[name] = {
            "before_sha256": hashlib.sha256(previous).hexdigest(),
            "after_sha256": hashlib.sha256(current).hexdigest(),
        }
    (HERE / "preservation/step02b2_source_changes.patch").write_text("".join(patch))
    (HERE / "preservation/step02b2_source_sha256.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(len(patch), "diff lines")


if __name__ == "__main__":
    main()
