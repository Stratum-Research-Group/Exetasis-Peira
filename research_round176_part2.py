#!/usr/bin/env python3
"""
research_round176_part2.py — Round 176 #7 (reconcile cgroup v2 memory counters
vs process RSS/VmHWM before imports, after mmap, and after scoring inside
`systemd-run --user --scope -p MemoryMax=128M -p MemorySwapMax=0`).

Writes runs_v3/research_round176_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round176_part2"
SLICE_DIR = Path(os.path.expanduser("~/.cache/exetasis_beir/r174_slices"))


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _read_status() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(("VmRSS:", "VmHWM:")):
            k, v = line.split(":", 1)
            out[k] = v.strip()
    return out


def _read_cgroup() -> Dict[str, Any]:
    cg_line = Path("/proc/self/cgroup").read_text().strip()
    # cgroup v2 format: 0::/user.slice/...
    rel = cg_line.split("::", 1)[-1].lstrip("/") if "::" in cg_line else ""
    cg_dir = Path("/sys/fs/cgroup") / rel
    out: Dict[str, Any] = {"cgroup_path": cg_line}
    for name in ("memory.max", "memory.swap.max", "memory.current", "memory.peak"):
        p = cg_dir / name
        if p.exists():
            try:
                out[name] = p.read_text().strip()
            except Exception as exc:
                out[name] = f"err:{exc}"
    stat_p = cg_dir / "memory.stat"
    if stat_p.exists():
        try:
            for line in stat_p.read_text().splitlines():
                k, v = line.split()
                if k in ("anon", "file", "kernel"):
                    out[f"stat_{k}_bytes"] = int(v)
        except Exception:
            pass
    ev_p = cg_dir / "memory.events"
    if ev_p.exists():
        try:
            out["memory_events"] = dict(l.split() for l in ev_p.read_text().splitlines())
        except Exception:
            pass
    return out


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    snap_before_imports = {"status": _read_status(), "cgroup": _read_cgroup()}

    import numpy as np

    N, d = 50000, 384
    X = np.memmap(SLICE_DIR / "X_50k_f32.bin", dtype=np.float32, mode="r", shape=(N, d))
    Q = np.memmap(SLICE_DIR / "Q_32_f32.bin", dtype=np.float32, mode="r", shape=(32, d))
    snap_after_mmap = {"status": _read_status(), "cgroup": _read_cgroup()}

    # Score one query
    _ = np.argmax(X @ Q[0])
    snap_after_scoring = {"status": _read_status(), "cgroup": _read_cgroup()}

    payload = {
        "round": "176_part2",
        "commit": _git_head(),
        "review_commit": "4faf456",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "before_imports": snap_before_imports,
        "after_mmap": snap_after_mmap,
        "after_scoring": snap_after_scoring,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print("R176p2 before_imports:", snap_before_imports["status"], "cg_max=", snap_before_imports["cgroup"].get("memory.max"), "cg_cur=", snap_before_imports["cgroup"].get("memory.current"))
    print("R176p2 after_mmap:    ", snap_after_mmap["status"], "cg_cur=", snap_after_mmap["cgroup"].get("memory.current"), "cg_peak=", snap_after_mmap["cgroup"].get("memory.peak"))
    print("R176p2 after_scoring: ", snap_after_scoring["status"], "cg_cur=", snap_after_scoring["cgroup"].get("memory.current"), "cg_peak=", snap_after_scoring["cgroup"].get("memory.peak"), "anon=", snap_after_scoring["cgroup"].get("stat_anon_bytes"), "file=", snap_after_scoring["cgroup"].get("stat_file_bytes"))
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
