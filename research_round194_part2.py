#!/usr/bin/env python3
"""
research_round194_part2.py — Closes the `#4` multi-handle `np.memmap` nuance
from review b6cf49c by keying both owning-file bytes AND offset-aware merged
`[offset, offset + nbytes)` spans by `(st_dev, st_ino)` when `obj.filename`
is available.

Writes runs_v3/research_round194_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import mmap
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from round194_worker import (
    _find_true_owner_v193,
    _merge_intervals,
    _owner_size_v193,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round194_part2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def accounting_report_inode_v194(root_obj: Any) -> Dict[str, int]:
    """
    Deduplicates `np.memmap` across SEPARATE handles to the same backing file
    using `(st_dev, st_ino)` while tracking offset-aware merged spans.
    """
    seen_obj: set[int] = set()
    seen_owners: set[Any] = set()
    owner_bytes = 0
    mmap_spans: Dict[Any, List[Tuple[int, int]]] = {}

    def walk(obj: Any) -> None:
        nonlocal owner_bytes
        oid = id(obj)
        if oid in seen_obj:
            return
        seen_obj.add(oid)
        if isinstance(obj, np.memmap):
            mm = obj._mmap
            if mm is not None:
                fname = getattr(obj, "filename", None)
                if fname is not None and os.path.exists(fname):
                    st = os.stat(fname)
                    key: Any = ("inode", int(st.st_dev), int(st.st_ino))
                else:
                    key = ("mmap_id", id(mm))
                off = int(getattr(obj, "offset", 0))
                mmap_spans.setdefault(key, []).append((off, off + int(obj.nbytes)))
                if key not in seen_owners:
                    seen_owners.add(key)
                    owner_bytes += int(mm.size())
                return
        if isinstance(obj, (np.ndarray, memoryview, bytearray, mmap.mmap)):
            owner = _find_true_owner_v193(obj)
            bid: Any = ("obj_id", id(owner))
            if isinstance(owner, mmap.mmap):
                span = (0, int(owner.size())) if isinstance(obj, mmap.mmap) else (0, int(obj.nbytes))
                mmap_spans.setdefault(bid, []).append(span)
            if bid not in seen_owners:
                seen_owners.add(bid)
                owner_bytes += _owner_size_v193(owner)
            return
        if isinstance(obj, dict):
            for v in obj.values():
                walk(v)
            return
        if isinstance(obj, (list, tuple)):
            for v in obj:
                walk(v)
            return
        for slot in getattr(type(obj), "__slots__", ()):
            if hasattr(obj, slot):
                walk(getattr(obj, slot))
        if hasattr(obj, "__dict__"):
            for v in obj.__dict__.values():
                walk(v)

    walk(root_obj)
    span_bytes = sum(_merge_intervals(ivs) for ivs in mmap_spans.values())
    return {
        "unique_owner_bytes": int(owner_bytes),
        "unique_memmap_span_bytes": int(span_bytes),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    class _Box:
        def __init__(self, *items: Any) -> None:
            self.items = items

    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "multi_handle.bin"
        f.write_bytes(bytes(4096))
        # 3 separate handles to the SAME file:
        # [512, 1024) + [1024, 1536) + overlapping [768, 1280) -> merged [512, 1536) = 1,024 B!
        m1 = np.memmap(f, dtype=np.uint8, mode="r", offset=512, shape=(512,))
        m2 = np.memmap(f, dtype=np.uint8, mode="r", offset=1024, shape=(512,))
        m3 = np.memmap(f, dtype=np.uint8, mode="r", offset=768, shape=(512,))
        rep_multi = accounting_report_inode_v194(_Box(m1, m2, m3))

        # Add a disjoint handle [2048, 2560) -> total span = 1,024 + 512 = 1,536 B, owner still 4,096 B!
        m4 = np.memmap(f, dtype=np.uint8, mode="r", offset=2048, shape=(512,))
        rep_disjoint = accounting_report_inode_v194(_Box(m1, m2, m3, m4))
        del m1, m2, m3, m4

    ok = (
        rep_multi["unique_owner_bytes"] == 4096
        and rep_multi["unique_memmap_span_bytes"] == 1024
        and rep_disjoint["unique_owner_bytes"] == 4096
        and rep_disjoint["unique_memmap_span_bytes"] == 1536
    )
    payload = {
        "round": "194_part2_inode_memmap_dedup",
        "commit": _git_head(),
        "review_commit": "b6cf49c",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "three_overlapping_handles": rep_multi,
        "four_handles_with_disjoint_512": rep_disjoint,
        "all_ok": bool(ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R194p2 #4 multi_handle ok={ok} multi={rep_multi} disjoint={rep_disjoint}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
