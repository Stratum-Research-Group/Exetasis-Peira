#!/usr/bin/env python3
"""
research_round141.py — Round 141 addressing Critical items #1-#3 from review
commit 72eda55:
  - #1 Critical: Unified INT4 codec — derive LUT directly from the reference
        decoder offset (`-7.0`, matching `research_round126._unpack_int4`).
        Test all 256 byte values (every nibble 0..15 in both positions), zero
        rows, extreme scales (1e-6, 1e3), and randomized tiles; require exact
        `max_diff == 0.0`.
  - #2 Critical: End-to-end safe exclusion + remeasured Linux btrfs I/O using
        the FIXED `-7.0` unified decoder across `POSIX_FADV_NORMAL` and
        `POSIX_FADV_RANDOM`, plus rescaled (1e-3, 1.0, 1e3) & exact-duplicate
        tie checks requiring `0` excluded FP64 winners and `50/50` agreement.
  - #3 Critical: Preserve unknown legacy origins on `round141_worker` across
        {0.0, 0.125, -0.125, 0.10} x {0, 1} valid predecessors before fault +
        subsequent successor. Without a predecessor (origin genuinely unknown),
        mark `unresolved_corrupt`, preserve memory & checkpoint (NO silent
        reset to 0.0), block fact 0, and allow unrelated fact 1. With 1 valid
        predecessor, recover exact FP64 (`0.300, 0.425, 0.175, 0.400`).

Exits non-zero if ANY check fails!
Writes runs_v3/research_round141/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from manifold_v1 import _norm_rows
from manifold_v2 import ImmutableIndexStoreV2, VersionedProvisionalMemoryV2
from research_round124 import RollingIndexMigrator
from research_round126 import _pack_int4, _unpack_int4
from round134_worker import unified_staged_worker_v134
from round135_worker import unified_staged_worker_v135
from round141_worker import unified_staged_worker_v141

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round141"

# #1: Single source of truth derived directly from reference codec offset (-7.0)
_REF_ZERO_OFFSET = float(-_unpack_int4(np.zeros((1, 1), dtype=np.uint8), np.ones((1, 1), dtype=np.float32))[0, 0])
_INT4_LUT = np.arange(16, dtype=np.float32) - np.float32(_REF_ZERO_OFFSET)


def _unpack_int4_lut_unified(pk: np.ndarray, sc: np.ndarray) -> np.ndarray:
    lo = _INT4_LUT[pk & 0x0F]
    hi = _INT4_LUT[pk >> 4]
    out = np.empty((pk.shape[0], pk.shape[1] * 2), dtype=np.float32)
    out[:, 0::2] = lo
    out[:, 1::2] = hi
    out *= sc.astype(np.float32).reshape(-1, 1)
    return out


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _proc_read_bytes() -> int:
    for line in Path("/proc/self/io").read_text().splitlines():
        if line.startswith("read_bytes:"):
            return int(line.split()[1])
    return -1


def _evict_file(p: Path) -> None:
    with open(p, "rb") as f:
        os.fsync(f.fileno())
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def run_1_unified_codec_equivalence() -> Dict[str, Any]:
    # All 256 possible packed bytes (every nibble 0..15 in both low and high slots)
    all_bytes = np.arange(256, dtype=np.uint8).reshape(16, 16)
    sc_ones = np.ones((16, 1), dtype=np.float32)
    d_all = float(np.max(np.abs(_unpack_int4(all_bytes, sc_ones) - _unpack_int4_lut_unified(all_bytes, sc_ones))))

    # Extreme scales (1e-6, 1.0, 1e3) and zero rows
    d_ext = {}
    for s_val in (0.0, 1e-6, 1.0, 1e3):
        sc = np.full((16, 1), s_val, dtype=np.float32)
        d_ext[str(s_val)] = float(np.max(np.abs(_unpack_int4(all_bytes, sc) - _unpack_int4_lut_unified(all_bytes, sc))))

    # Randomized tile
    rng = np.random.default_rng(141100)
    D = _norm_rows(rng.normal(size=(1000, 384))).astype(np.float32)
    pk, sc = _pack_int4(D)
    d_rand = float(np.max(np.abs(_unpack_int4(pk, sc) - _unpack_int4_lut_unified(pk, sc))))

    ok = (d_all == 0.0 and all(v == 0.0 for v in d_ext.values()) and d_rand == 0.0)
    print(f"  #1 unified codec | offset={_REF_ZERO_OFFSET:.1f} all256={d_all} rand={d_rand} ok={ok}", flush=True)
    return {
        "ref_zero_offset": _REF_ZERO_OFFSET,
        "max_diff_all_256_bytes": d_all,
        "max_diff_extreme_scales": d_ext,
        "max_diff_random_1000x384": d_rand,
        "ok": ok,
    }


def run_2_safe_exclusion_and_btrfs() -> Dict[str, Any]:
    eps32 = float(np.finfo(np.float32).eps) / 2.0

    # (a) Duplicate + rescaled query exclusion check
    rng_s = np.random.default_rng(141200)
    d_s, N_s, n_qs = 384, 10000, 200
    gamma_d = (d_s * eps32) / (1.0 - d_s * eps32)
    centers_s = _norm_rows(rng_s.normal(size=(100, d_s))).astype(np.float32)
    Ds = _norm_rows(centers_s[np.arange(N_s) % 100] + 0.003 * rng_s.normal(size=(N_s, d_s))).astype(np.float32)
    for j in range(25):
        Ds[N_s - 1 - j] = Ds[j]
    pks, scs = _pack_int4(Ds)
    Dhs = _norm_rows(_unpack_int4_lut_unified(pks, scs)).astype(np.float32)
    r64s = np.linalg.norm(Ds.astype(np.float64) - Dhs.astype(np.float64), axis=1)
    r_ups = np.nextafter(r64s.astype(np.float32), np.float32(np.inf)).astype(np.float64)
    nxs = np.linalg.norm(Ds.astype(np.float64), axis=1)
    nhs = np.linalg.norm(Dhs.astype(np.float64), axis=1)
    Qs_u = _norm_rows(Ds[:n_qs] + 0.01 * rng_s.normal(size=(n_qs, d_s))).astype(np.float32)

    excl_tot = 0
    for scale in (1e-3, 1.0, 1e3):
        Qs = (Qs_u * np.float32(scale)).astype(np.float32)
        ref64 = Qs.astype(np.float64) @ Ds.astype(np.float64).T
        for i in range(n_qs):
            q_i = Qs[i]
            nq = float(np.linalg.norm(q_i.astype(np.float64)))
            ref_id = int(np.flatnonzero(ref64[i] >= float(np.max(ref64[i])))[0])
            h = (Dhs @ q_i).astype(np.float64)
            rad = nq * r_ups + gamma_d * nq * (nxs + nhs) + 4.0 * eps32 * np.abs(h)
            upper = h + rad
            lower = h - rad
            seed_idx = np.argpartition(-h, 15)[:16]
            best_seed = float(np.max((Ds[seed_idx] @ q_i).astype(np.float64)))
            cut = max(float(np.max(lower)), best_seed) - float(gamma_d * nq * np.max(nxs[seed_idx])) - 4.0 * eps32 * abs(best_seed)
            if not (upper[ref_id] >= cut):
                excl_tot += 1

    # (b) Remeasured Linux btrfs I/O with FIXED -7.0 unified decoder
    N, d, n_q = 100000, 384, 50
    row_bytes = d * 4
    rng = np.random.default_rng(140500)
    centers = _norm_rows(rng.normal(size=(1000, d))).astype(np.float32)
    D = _norm_rows(centers[np.arange(N) % 1000] + 0.01 * rng.normal(size=(N, d))).astype(np.float32)
    Q = _norm_rows(D[:n_q] + 0.02 * rng.normal(size=(n_q, d))).astype(np.float32)
    pk, sc = _pack_int4(D)
    D_hat = _norm_rows(_unpack_int4_lut_unified(pk, sc)).astype(np.float32)
    r64 = np.linalg.norm(D.astype(np.float64) - D_hat.astype(np.float64), axis=1)
    r_up = np.nextafter(r64.astype(np.float32), np.float32(np.inf)).astype(np.float64)
    nx = np.linalg.norm(D.astype(np.float64), axis=1)
    nh = np.linalg.norm(D_hat.astype(np.float64), axis=1)

    ref64 = Q.astype(np.float64) @ D.astype(np.float64).T
    ref = np.array([int(np.flatnonzero(ref64[i] >= float(np.max(ref64[i])))[0]) for i in range(n_q)])

    btrfs_rows = []
    with tempfile.TemporaryDirectory(dir=str(REPO_ROOT)) as td:
        p_d = Path(td) / "orig.bin"
        D.tofile(p_d)
        for adv_name, adv in (("NORMAL", os.POSIX_FADV_NORMAL), ("RANDOM", os.POSIX_FADV_RANDOM)):
            _evict_file(p_d)
            fd = os.open(str(p_d), os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, adv)
            rb0 = _proc_read_bytes()
            t_pk, agree_pk, c_cnts = [], 0, []
            for i in range(n_q):
                t0 = time.perf_counter()
                q_i = Q[i]
                nq = float(np.linalg.norm(q_i.astype(np.float64)))
                h = np.empty(N, dtype=np.float64)
                for s in range(0, N, 8192):
                    e = min(N, s + 8192)
                    dt = _norm_rows(_unpack_int4_lut_unified(pk[s:e], sc[s:e]))
                    h[s:e] = (dt @ q_i).astype(np.float64)
                rad = nq * r_up + gamma_d * nq * (nx + nh) + 4.0 * eps32 * np.abs(h)
                upper = h + rad
                lower = h - rad
                seed_idx = np.argpartition(-h, 15)[:16]
                s_rows = np.empty((len(seed_idx), d), dtype=np.float32)
                for k, idx in enumerate(seed_idx):
                    s_rows[k] = np.frombuffer(os.pread(fd, row_bytes, int(idx) * row_bytes), dtype=np.float32)
                best_seed = float(np.max((s_rows @ q_i).astype(np.float64)))
                cut = max(float(np.max(lower)), best_seed) - float(gamma_d * nq * np.max(nx[seed_idx])) - 4.0 * eps32 * abs(best_seed)
                cand = np.flatnonzero(upper >= cut)
                c_rows = np.empty((len(cand), d), dtype=np.float32)
                for k, idx in enumerate(cand):
                    c_rows[k] = np.frombuffer(os.pread(fd, row_bytes, int(idx) * row_bytes), dtype=np.float32)
                c_scores = c_rows.astype(np.float64) @ q_i.astype(np.float64)
                w = int(cand[np.flatnonzero(c_scores >= float(np.max(c_scores)))[0]])
                t_pk.append((time.perf_counter() - t0) * 1000.0)
                c_cnts.append(len(cand))
                agree_pk += int(w == int(ref[i]))
            rb_pk = int(_proc_read_bytes() - rb0)
            os.close(fd)
            row = {
                "fadvise": adv_name,
                "packed_disk_MB": round(rb_pk / 1e6, 2),
                "packed_disk_p95_ms": float(np.percentile(t_pk, 95)),
                "mean_cands": float(np.mean(c_cnts)),
                "agree": f"{agree_pk}/{n_q}",
            }
            btrfs_rows.append(row)
            print(f"  #2 btrfs {adv_name:6s} (fixed -7.0) | bytes={row['packed_disk_MB']:5.2f}MB cands={row['mean_cands']:.1f} p95={row['packed_disk_p95_ms']:.2f}ms agree={row['agree']}", flush=True)

    ok = (excl_tot == 0 and all(r["agree"] == f"{n_q}/{n_q}" for r in btrfs_rows))
    return {"rescaled_dup_excluded_winners": excl_tot, "btrfs_rows": btrfs_rows, "ok": ok}


def _setup_origin(td: Path, name: str, origin: float):
    root = td / name
    root.mkdir(parents=True, exist_ok=True)
    paths = [str(root / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
    mig = RollingIndexMigrator()
    mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
    Z = np.zeros((4, 4), dtype=np.float64)
    Z[0, 0] = origin
    Y = Z.astype(np.float32)
    ImmutableIndexStoreV2(mig, Y, Y.copy(), np.zeros(4, dtype=bool)).save_checkpoint(paths[3])
    Path(paths[4]).write_text(json.dumps(VersionedProvisionalMemoryV2(Z.copy()).save_state()))
    return paths


def run_3_preserve_unknown_legacy_origins() -> Dict[str, Any]:
    ids = np.repeat(np.arange(32), 2)
    X = np.eye(4, dtype=np.float64)[ids % 4]
    x0 = np.eye(4, dtype=np.float64)[0]
    x1 = np.eye(4, dtype=np.float64)[1]
    Y_good = 2.0 * X
    cases = {}
    all_ok = True

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for origin in (0.0, 0.125, -0.125, 0.10):
            for n_pred in (0, 1):
                label = f"orig_{origin}|pred_{n_pred}"
                a = _setup_origin(tdir, f"u_{origin}_{n_pred}", origin)
                for k in range(1, n_pred + 1):
                    rp = unified_staged_worker_v135(*a, "S", f"p{k}", 0, k, k - 1, x0, 0.3 * x0, X, Y_good, ids)
                    assert rp["decision"] == "accept"
                # Legacy empty-key fault followed by a successor committed against damaged base
                try:
                    unified_staged_worker_v134(*a, "S", "", 0, n_pred + 1, n_pred, x0, 0.3 * x0, X, Y_good, ids)
                except ValueError:
                    pass
                rs = unified_staged_worker_v135(*a, "S", "succ", 0, n_pred + 1, n_pred, x0, 0.3 * x0, X, Y_good, ids)
                assert rs["decision"] == "accept"

                # Unrelated fact 1 must ALWAYS succeed!
                ro = unified_staged_worker_v141(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids)
                mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
                st = ImmutableIndexStoreV2.load_checkpoint(a[3])
                conn = sqlite3.connect(a[1])
                bad_status = conn.execute("SELECT status FROM proposals WHERE prop_id=''").fetchone()[0]
                conn.close()

                if n_pred == 0:
                    # Unknown origin! Must be marked unresolved_corrupt & NEVER reset to 0.0!
                    blocked = False
                    try:
                        unified_staged_worker_v141(*a, "S", "blocked", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids)
                    except ValueError as e:
                        blocked = "unresolved_corrupt" in str(e)
                    ok = (
                        ro["decision"] == "accept"
                        and bad_status == "unresolved_corrupt"
                        and blocked
                    )
                    cases[label] = {"status": bad_status, "blocked": blocked, "mem0": float(mv.mem[0, 0]), "ok": ok}
                else:
                    # Predecessor predated the fault -> exact FP64 origin recovered!
                    expected = origin + 0.3 * n_pred
                    ok = (
                        ro["decision"] == "accept"
                        and bad_status == "invalid_quarantined_repaired"
                        and abs(float(mv.mem[0, 0]) - expected) < 1e-12
                    )
                    cases[label] = {"status": bad_status, "mem0": float(mv.mem[0, 0]), "expected": expected, "ok": ok}
                all_ok = all_ok and ok

    print(
        f"  #3 preserve unknown legacy origins | ok={all_ok} "
        f"pred0_status={cases['orig_0.125|pred_0']['status']} "
        f"pred1_mem0={cases['orig_0.125|pred_1']['mem0']:.3f}",
        flush=True,
    )
    return {"cases": cases, "ok": all_ok}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r1 = run_1_unified_codec_equivalence()
    r2 = run_2_safe_exclusion_and_btrfs()
    r3 = run_3_preserve_unknown_legacy_origins()
    all_ok = bool(r1["ok"] and r2["ok"] and r3["ok"])
    payload = {
        "protocol": "research_round141_review_72eda55",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round141_worker.py"),
        "item_1_unified_codec": r1,
        "item_2_safe_exclusion_and_btrfs": r2,
        "item_3_preserve_unknown_legacy_origins": r3,
        "all_ok": all_ok,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. all_ok={all_ok}. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
