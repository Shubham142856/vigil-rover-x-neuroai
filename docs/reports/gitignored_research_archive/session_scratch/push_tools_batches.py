"""Batch-commit and push untracked `.tools/rover-env/` files in safe ~45 MB chunks."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple


REPO = Path(r"D:\rover")
MAX_BATCH_BYTES = 45 * 1024 * 1024
MAX_SINGLE_FILE_BYTES = 95 * 1024 * 1024


def _git(args: List[str], check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        check=check,
    )


def build_batches() -> List[List[Tuple[str, int]]]:
    """Collect untracked files strictly inside `.tools/rover-env/` and bin into <=45 MB chunks."""
    res = _git(["ls-files", "--others", "--exclude-standard", "--", ".tools/rover-env/"])
    paths = [p.strip() for p in res.stdout.splitlines() if p.strip().startswith(".tools/rover-env/")]
    items: List[Tuple[str, int]] = []
    for rel in paths:
        size = (REPO / rel).stat().st_size
        if size >= MAX_SINGLE_FILE_BYTES:
            raise RuntimeError(f"File exceeds 95 MB GitHub limit: {rel} ({size / 1e6:.2f} MB)")
        items.append((rel, size))

    # Largest files first so 50-76 MB DLLs each occupy a dedicated 1-file commit
    items.sort(key=lambda x: x[1], reverse=True)
    batches: List[List[Tuple[str, int]]] = []
    cur: List[Tuple[str, int]] = []
    cur_bytes = 0
    for rel, size in items:
        if cur and (cur_bytes + size > MAX_BATCH_BYTES or len(cur) >= 600):
            batches.append(cur)
            cur = []
            cur_bytes = 0
        cur.append((rel, size))
        cur_bytes += size
    if cur:
        batches.append(cur)
    return batches


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    batches = build_batches()
    total_files = sum(len(b) for b in batches)
    total_mb = sum(sz for b in batches for _, sz in b) / (1024 * 1024)
    print(f"Planned {len(batches)} batches covering {total_files} files ({total_mb:.2f} MB)", flush=True)
    for idx, b in enumerate(batches, 1):
        mb = sum(sz for _, sz in b) / (1024 * 1024)
        print(f"  Batch {idx:02d}/{len(batches)}: {len(b):4d} files, {mb:6.2f} MB (first={b[0][0]})", flush=True)

    if args.dry_run or not batches:
        return

    # Confirm index starts clean before batching
    _git(["reset"])
    for idx, b in enumerate(batches, 1):
        rel_list = [rel for rel, _ in b]
        # Stage in chunks to stay far below Windows 32 KB command-line length limit
        for off in range(0, len(rel_list), 100):
            _git(["add", "--", *rel_list[off : off + 100]])
        msg = f"Add .tools/rover-env runtime files (batch {idx}/{len(batches)})"
        _git(["commit", "-m", msg])
        push_res = None
        for attempt in range(1, 4):
            push_res = _git(["push", "origin", "main"], check=False)
            if push_res.returncode == 0:
                break
            print(f"Push attempt {attempt}/3 failed for batch {idx}/{len(batches)}, retrying...", flush=True)
            time.sleep(3)
        if push_res is None or push_res.returncode != 0:
            err_txt = (push_res.stderr + "\n" + push_res.stdout) if push_res else "unknown error"
            print(f"PUSH FAILED at batch {idx}/{len(batches)}:\n{err_txt}", file=sys.stderr, flush=True)
            sys.exit(push_res.returncode if push_res else 1)
        print(f"Committed and pushed batch {idx}/{len(batches)} cleanly.", flush=True)

    print("ALL BATCHES COMMITTED AND PUSHED TO origin/main.", flush=True)


if __name__ == "__main__":
    main()
