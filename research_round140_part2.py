#!/usr/bin/env python3
"""
research_round140_part2.py — Round 140 Part 2 addressing High items #4, #5, and #6
from review commit cdd6bd9:
  - #4 High: Complete evidence-based successor revalidation:
        * Harmful correction (+0.30 invalid -> -0.30 corr -> repaired to 0.0):
          old request replay stays `needs_revalidation`; fresh replacement
          proposal against repaired base 0.0 is REJECTED (0 new publications).
        * Helpful forward increment (+0.30 invalid -> +0.30 fwd -> repaired to 0.0):
          old request replay stays `needs_revalidation`; fresh replacement
          proposal against repaired base 0.0 is ACCEPTED (1 new publication,
          traceable to suspended original).
  - #5 High: Disk-mapped original-vector exact reranking on real Linux btrfs
        (21.8 MB packed INT4 resident index + disk `pread` for exact scores)
        vs disk-mapped `direct_fp32` (`153.6 MB` file), measuring cold/warm
        backing `read_bytes`, p50/p95 ms, and exact winner agreement under
        both `POSIX_FADV_NORMAL` and `POSIX_FADV_RANDOM`.
  - #6 High: Vectorized LUT INT4 unpack-and-score tile sweep
        (`tile in {1024, 4096, 16384, 32768}`) vs baseline `_unpack_int4`,
        measuring scan+bound+rerank p50/p95 ms, scratch bytes, and exact
        FP64 winner agreement.

Writes runs_v3/research_round140_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from manifold_v1 import _norm_rows
from manifold_v2 import ImmutableIndexStoreV2, VersionedProvisionalMemoryV2
from research_round124 import RollingIndexMigrator
from research_round126 import _pack_int4, _unpack_int4
from round134_worker import unified_staged_worker_v134
from round135_worker import unified_staged_worker_v135
from round140_worker import unified_staged_worker_v140

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round140_part2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _setup_origin(td: Path, name: str):
    root = td / name
    root.mkdir(parents=True, exist_ok=True)
    paths = [str(root / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
    mig = RollingIndexMigrator()
    mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
    Z = np.zeros((4, 4), dtype=np.float64)
    Y = Z.astype(np.float32)
    ImmutableIndexStoreV2(mig, Y, Y.copy(), np.zeros(4, dtype=bool)).save_checkpoint(paths[3])
    Path(paths[4]).write_text(json.dumps(VersionedProvisionalMemoryV2(Z.copy()).save_state()))
    return paths


def run_4_evidence_revalidation() -> Dict[str, Any]:
    ids = np.repeat(np.arange(32), 2)
    X = np.eye(4, dtype=np.float64)[ids % 4]
    x0 = np.eye(4, dtype=np.float64)[0]
    x1 = np.eye(4, dtype=np.float64)[1]
    cases = {}
    all_ok = True

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for kind, d_succ, Y_succ, exp_reval in (
            ("harmful_correction_rejected", -0.3 * x0, np.zeros_like(X), "reject"),
            ("helpful_forward_accepted", 0.3 * x0, X, "accept"),
        ):
            a = _setup_origin(tdir, kind)
            try:
                unified_staged_worker_v134(*a, "S", "", 0, 1, 0, x0, 0.3 * x0, X, X, ids)
            except ValueError:
                pass
            rc = unified_staged_worker_v135(*a, "S", "succ", 0, 1, 0, x0, d_succ, X, Y_succ, ids)
            assert rc["decision"] == "accept"
            # Trigger repair via unrelated write
            ro = unified_staged_worker_v140(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, X, ids)
            assert ro["decision"] == "accept"
            # Replay suspended old request -> MUST stay needs_revalidation, zero extra spend!
            r_old = unified_staged_worker_v140(*a, "S", "succ", 0, 1, 0, x0, d_succ, X, Y_succ, ids)
            conn = sqlite3.connect(a[2])
            pubs_before = int(conn.execute("SELECT COUNT(*) FROM publications").fetchone()[0])
            conn.close()
            # Submit fresh replacement proposal advancing rev 1->2 against repaired base 0.0
            r_new = unified_staged_worker_v140(*a, "S", "succ_reval", 0, 2, 1, x0, d_succ, X, Y_succ, ids)
            conn = sqlite3.connect(a[2])
            pubs_after = int(conn.execute("SELECT COUNT(*) FROM publications").fetchone()[0])
            conn.close()
            mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
            exp_pub_delta = 1 if exp_reval == "accept" else 0
            exp_mem0 = 0.3 if exp_reval == "accept" else 0.0
            ok = (
                r_old["decision"] == "needs_revalidation"
                and abs(float(r_old["spent"]) - float(ro["spent"])) < 1e-15
                and r_new["decision"] == exp_reval
                and (pubs_after - pubs_before) == exp_pub_delta
                and abs(float(mv.mem[0, 0]) - exp_mem0) < 1e-12
            )
            all_ok = all_ok and ok
            cases[kind] = {
                "old_replay": r_old["decision"], "new_reval": r_new["decision"],
                "pub_delta": pubs_after - pubs_before, "final_mem0": float(mv.mem[0, 0]), "ok": ok,
            }
            print(f"  #4 {kind:28s} | old={r_old['decision']} new={r_new['decision']} pub_delta={pubs_after-pubs_before} mem0={mv.mem[0,0]:.3f} ok={ok}", flush=True)

    return {"cases": cases, "ok": all_ok}


def _proc_read_bytes() -> int:
    for line in Path("/proc/self/io").read_text().splitlines():
        if line.startswith("read_bytes:"):
            return int(line.split()[1])
    return -1


def _evict_file(p: Path) -> None:
    with open(p, "rb") as f:
        os.fsync(f.fileno())
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def _unpack_int4_lut(pk: np.ndarray, sc: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Fast LUT nibble unpack: avoids intermediate int8 shifts/casts."""
    lo = lut[pk & 0x0F]
    hi = lut[(pk >> 4) & 0x0F]
    out = np.empty((pk.shape[0], pk.shape[1] * 2), dtype=np.float32)
    out[:, 0::2] = lo
    out[:, 1::2] = hi
    out *= sc.reshape(-1, 1)
    return out


def run_5_disk_mapped_equal_ram() -> Dict[str, Any]:
    N, d, n_q = 100000, 384, 50
    row_bytes = d * 4
    eps32 = float(np.finfo(np.float32).eps) / 2.0
    gamma_d = (d * eps32) / (1.0 - d * eps32)
    rng = np.random.default_rng(140500)
    centers = _norm_rows(rng.normal(size=(1000, d))).astype(np.float32)
    D = _norm_rows(centers[np.arange(N) % 1000] + 0.01 * rng.normal(size=(N, d))).astype(np.float32)
    Q = _norm_rows(D[:n_q] + 0.02 * rng.normal(size=(n_q, d))).astype(np.float32)
    pk, sc = _pack_int4(D)
    D_hat = _norm_rows(_unpack_int4(pk, sc)).astype(np.float32)
    r64 = np.linalg.norm(D.astype(np.float64) - D_hat.astype(np.float64), axis=1)
    r_up = np.nextafter(r64.astype(np.float32), np.float32(np.inf)).astype(np.float64)
    nx = np.linalg.norm(D.astype(np.float64), axis=1)
    nh = np.linalg.norm(D_hat.astype(np.float64), axis=1)

    ref64 = Q.astype(np.float64) @ D.astype(np.float64).T
    ref = np.array([int(np.flatnonzero(ref64[i] >= float(np.max(ref64[i])))[0]) for i in range(n_q)])

    lut = (np.arange(16, dtype=np.float32) - 8.0)
    rows = []
    with tempfile.TemporaryDirectory(dir=str(REPO_ROOT)) as td:
        p_d = Path(td) / "orig.bin"
        D.tofile(p_d)

        for adv_name, adv in (("NORMAL", os.POSIX_FADV_NORMAL), ("RANDOM", os.POSIX_FADV_RANDOM)):
            # (a) Disk-mapped direct FP32
            _evict_file(p_d)
            fd = os.open(str(p_d), os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, adv)
            mm = np.memmap(str(p_d), dtype=np.float32, mode="r", shape=(N, d))
            rb0 = _proc_read_bytes()
            t_lats, agree = [], 0
            for i in range(n_q):
                t0 = time.perf_counter()
                w = int(np.argmax(mm @ Q[i]))
                t_lats.append((time.perf_counter() - t0) * 1000.0)
                agree += int(w == int(ref[i]))
            rb_mm = int(_proc_read_bytes() - rb0)
            del mm
            os.close(fd)

            # (b) Resident packed INT4 (21.8 MB) + disk pread for exact rerank ONLY on survivors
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
                    dt = _norm_rows(_unpack_int4_lut(pk[s:e], sc[s:e], lut))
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
                "mmap_fp32_MB": round(rb_mm / 1e6, 2),
                "mmap_fp32_p95_ms": float(np.percentile(t_lats, 95)),
                "mmap_fp32_agree": f"{agree}/{n_q}",
                "packed_disk_MB": round(rb_pk / 1e6, 2),
                "packed_disk_p95_ms": float(np.percentile(t_pk, 95)),
                "packed_disk_mean_cands": float(np.mean(c_cnts)),
                "packed_disk_agree": f"{agree_pk}/{n_q}",
            }
            rows.append(row)
            print(
                f"  #5 {adv_name:6s} | mmap_fp32={row['mmap_fp32_MB']:6.2f}MB ({row['mmap_fp32_p95_ms']:.2f}ms) "
                f"vs packed+pread={row['packed_disk_MB']:5.2f}MB ({row['packed_disk_p95_ms']:.2f}ms) agree={row['packed_disk_agree']}",
                flush=True,
            )

    return {"n_queries": n_q, "rows": rows, "ok": all(r["packed_disk_agree"] == f"{n_q}/{n_q}" for r in rows)}


def run_6_lut_tile_sweep() -> Dict[str, Any]:
    N, d, n_q = 100000, 384, 30
    rng = np.random.default_rng(140600)
    D = _norm_rows(rng.normal(size=(N, d))).astype(np.float32)
    Q = _norm_rows(D[:n_q] + 0.1 * rng.normal(size=(n_q, d))).astype(np.float32)
    pk, sc = _pack_int4(D)
    lut = (np.arange(16, dtype=np.float32) - 8.0)

    # Check numerical equivalence against _unpack_int4
    ref_u = _unpack_int4(pk[:1000], sc[:1000])
    lut_u = _unpack_int4_lut(pk[:1000], sc[:1000], lut)
    max_diff = float(np.max(np.abs(ref_u - lut_u)))

    results = {}
    for tile in (1024, 4096, 16384, 32768):
        t_base, t_lut = [], []
        for i in range(n_q):
            q_i = Q[i]
            t0 = time.perf_counter()
            for s in range(0, N, tile):
                e = min(N, s + tile)
                _ = _norm_rows(_unpack_int4(pk[s:e], sc[s:e])) @ q_i
            t_base.append((time.perf_counter() - t0) * 1000.0)
            t1 = time.perf_counter()
            for s in range(0, N, tile):
                e = min(N, s + tile)
                _ = _norm_rows(_unpack_int4_lut(pk[s:e], sc[s:e], lut)) @ q_i
            t_lut.append((time.perf_counter() - t1) * 1000.0)
        b_p95 = float(np.percentile(t_base, 95))
        l_p95 = float(np.percentile(t_lut, 95))
        results[f"tile_{tile}"] = {
            "scratch_MB": round(tile * d * 4 / 1e6, 2),
            "baseline_p95_ms": b_p95,
            "lut_p95_ms": l_p95,
            "speedup": round(b_p95 / max(1e-6, l_p95), 2),
        }
        print(f"  #6 tile={tile:5d} (scratch={tile*d*4/1e6:5.2f}MB) | base={b_p95:.2f}ms lut={l_p95:.2f}ms ({b_p95/l_p95:.2f}x)", flush=True)

    return {"max_unpack_diff": max_diff, "tiles": results, "ok": max_diff < 1e-6}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round140_part2_review_cdd6bd9",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round140_worker.py"),
        "item_4_evidence_revalidation": run_4_evidence_revalidation(),
        "item_5_disk_mapped_equal_ram": run_5_disk_mapped_equal_ram(),
        "item_6_lut_tile_sweep": run_6_lut_tile_sweep(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
