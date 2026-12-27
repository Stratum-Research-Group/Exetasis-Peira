#!/usr/bin/env python3
"""
research_round136_part3.py — Round 136 Part 3 addressing High item #4
from review commit 1efd399:
  - #4 High: 10,000 unselected randomized interrupted evidence sessions on
        `round136_worker.unified_staged_worker_v136` — randomized completed
        batch ordering, delayed lower-numbered batch IDs, duplicate retries,
        revision gaps, and competing fact-1 writes interleaved between looks.
        Verifies ZERO state/SQL mismatches and non-improvement u95 <= 0.05.

Writes runs_v3/research_round136_part3/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from manifold_v2 import ImmutableIndexStoreV2, VersionedProvisionalMemoryV2
from research_round124 import _init_ckpt
from round136_worker import unified_staged_worker_v136

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round136_part3"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _wilson_upper_95(k: int, n: int) -> float:
    if n <= 0:
        return 1.0
    z = 1.6448536269514722
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return min(1.0, center + half)


def run_4_10k_randomized_sessions() -> Dict[str, Any]:
    rng = np.random.default_rng(136400)
    n_sessions = 10000
    rep = 2
    x0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    x1 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    d0 = np.array([0.30, 0.0, 0.0, 0.0], dtype=np.float64)
    d1 = np.array([0.0, 0.30, 0.0, 0.0], dtype=np.float64)
    offsets = (0.80, 0.15, 0.00)

    strict_imp = breakeven = strict_harm = defers = non_imp_sess = 0
    state_mismatches = sql_mismatches = total_records = 0

    for s in range(n_sessions):
        sid = f"S{s}"
        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            led, stg, pub, ck, mem = [str(r / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
            _init_ckpt(Path(ck), n_rows=4)
            Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((4, 4))).save_state()))
            cur_rev = 0
            got_non_imp = False
            for j_idx, off in enumerate(offsets, start=1):
                # Randomized batch ID permutation (delays lower IDs naturally)
                b_order = rng.permutation(32)
                bids = np.repeat(b_order, rep)
                X = np.eye(4, dtype=np.float64)[np.repeat(b_order % 4, rep)]
                mv_b = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
                m_cur = mv_b.mem[0].copy()
                beta_vec = m_cur + np.array([off, 0.0, 0.0, 0.0], dtype=np.float64)
                b_n = rng.normal(0.0, 0.25 * math.sqrt(0.25), size=(32, 4))
                w_n = rng.normal(0.0, 0.25 * math.sqrt(0.75), size=(len(bids), 4))
                Y = X @ np.diag([beta_vec[0], 0.0, 0.0, 0.0]) + b_n[bids] + w_n
                pid = f"{sid}:p{j_idx}"
                trev = cur_rev + (2 if (j_idx == 2 and s % 3 == 0) else 1)

                res = None
                for B in (8, 16, 32):
                    res = unified_staged_worker_v136(
                        led, stg, pub, ck, mem, sid, pid, 0, trev, cur_rev,
                        x0, d0, X[: B * rep], Y[: B * rep], bids[: B * rep],
                    )
                    if res["decision"] != "awaiting_evidence":
                        break
                # Duplicate retry on every 5th session
                if s % 5 == 0:
                    res_r = unified_staged_worker_v136(
                        led, stg, pub, ck, mem, sid, pid, 0, trev, cur_rev,
                        x0, d0, X, Y, bids,
                    )
                    if res_r["decision"] != res["decision"]:
                        state_mismatches += 1
                if res["decision"] == "accept":
                    cur_rev = trev
                    dE = float(np.sum((m_cur + d0 - beta_vec) ** 2) - np.sum((m_cur - beta_vec) ** 2))
                    if dE < -1e-12:
                        strict_imp += 1
                    elif dE > 1e-12:
                        strict_harm += 1
                        got_non_imp = True
                    else:
                        breakeven += 1
                        got_non_imp = True
                elif res["decision"] == "defer":
                    defers += 1

                # Competing independent fact-1 write between proposals on every 20th session
                if j_idx == 1 and s % 20 == 0:
                    rf1 = unified_staged_worker_v136(
                        led, stg, pub, ck, mem, sid, f"{sid}:f1", 1, 1, 0, x1, d1, X, 0.8 * X, bids
                    )
                    if rf1["decision"] != "accept":
                        state_mismatches += 1

            non_imp_sess += int(got_non_imp)
            st_r = ImmutableIndexStoreV2.load_checkpoint(ck)
            mv_r = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
            conn = sqlite3.connect(pub)
            rows = conn.execute("SELECT fid, vid, version, doc_id, record_json FROM publications").fetchall()
            conn.close()
            total_records += len(rows)
            if int(st_r._version) != len(rows) or not np.allclose(st_r._Y[0], mv_r.mem[0].astype(np.float32), atol=1e-7):
                state_mismatches += 1
            for fid, vid, ver, doc_id, rj in rows:
                rec = json.loads(rj)
                if not (int(fid) == int(rec["fact_id"]) and int(vid) == int(rec["next_rev"]) and int(ver) == int(rec["ver"]) and doc_id == f"f{fid}"):
                    sql_mismatches += 1

    u95 = _wilson_upper_95(non_imp_sess, n_sessions)
    ok = (state_mismatches == 0 and sql_mismatches == 0 and u95 <= 0.05)
    print(
        f"  #4 10k randomized | ok={ok} recs={total_records} imp={strict_imp} be={breakeven} harm={strict_harm} "
        f"non_imp={non_imp_sess}/10000 u95={u95:.4f} st_err={state_mismatches} sql_err={sql_mismatches}",
        flush=True,
    )
    return {
        "sessions": n_sessions, "total_records": total_records,
        "strict_improvements": strict_imp, "breakeven": breakeven,
        "strict_harm": strict_harm, "defers": defers,
        "non_imp_sessions": non_imp_sess, "non_imp_u95": float(u95),
        "state_mismatches": state_mismatches, "sql_mismatches": sql_mismatches,
        "ok": bool(ok),
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round136_part3_review_1efd399",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round136_worker.py"),
        "item_4_10k_randomized_sessions": run_4_10k_randomized_sessions(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
