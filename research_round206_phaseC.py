#!/usr/bin/env python3
"""
research_round206_phaseC.py — Round 206 Phase C (review commit c5b2c7d):
  Retrieval, 3-store fail-closed provenance & 64k strict schedule validation
  reusing FROZEN round206_worker.py:
    1. 3-store (`store-A`, `store-B`, `store-C`) provenance controls with `#` and
       space SQLite paths: 8-tuple -> `missing_inner_store_provenance`, spoofed
       B/C -> `inner_store_provenance_mismatch`, valid A -> `ok`.
    2. Dual-channel serving economics (`57,638` and `100,000` docs, `n_queries=30`)
       comparing `rerank_selective_fp64_v203` vs tie-safe `argpart_fp64_tiesafe_v206`.
    3. 64,000-request frozen 3-phase schedule reconciliation via
       `validate_accounting_v206` + 6 negative controls.

Writes runs_v3/research_round206_phaseC/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import random
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from round206_worker import (
    AuthBoundCompactCacheV206,
    argpart_fp64_tiesafe_v206,
    rerank_selective_fp64_v203,
    validate_accounting_v206,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round206_phaseC"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _bench_scale(D_all: np.ndarray, Q_all: np.ndarray, n_docs: int, n_q: int = 30) -> Dict[str, Any]:
    D = np.ascontiguousarray(D_all[:n_docs], dtype=np.float32)
    rng = random.Random(20600 + n_docs)
    t_v, t_a = [], []
    mm = 0
    for qi in range(n_q):
        q = Q_all[qi]
        order = ["v203", "ts64"]
        rng.shuffle(order)
        out: Dict[str, List[int]] = {}
        for arm in order:
            ts = time.perf_counter()
            if arm == "v203":
                ids, _ = rerank_selective_fp64_v203(D, q, k=10, tau=1e-5)
                t_v.append((time.perf_counter() - ts) * 1000.0)
            else:
                ids = argpart_fp64_tiesafe_v206(D, q, k=10)
                t_a.append((time.perf_counter() - ts) * 1000.0)
            out[arm] = ids
        if out["v203"] != out["ts64"]:
            mm += 1
    mv = float(np.median(t_v))
    ma = float(np.median(t_a))
    return {"mismatches": mm, "v203_ms": round(mv, 3), "ts64_ms": round(ma, 3), "speedup": round(ma / mv, 2), "ok": mm == 0}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 3-store fail-closed provenance controls
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "store#A 206"
        d.mkdir(parents=True, exist_ok=True)
        db_p = d / "stage#A.sqlite"
        conn = sqlite3.connect(str(db_p))
        conn.execute("CREATE TABLE store_meta (key TEXT PRIMARY KEY, value TEXT)")
        conn.execute("INSERT INTO store_meta VALUES ('store_id', 'store-A')")
        conn.commit()
        conn.close()

        cache = AuthBoundCompactCacheV206()
        qv = np.zeros(8, dtype=np.float32)
        r_a = cache.query_with_provenance_v206(
            "ck", str(db_p), "pub", "s1", qv, 1, 1, 1, 1, "store-A", 1, 1,
            inner_fn=lambda *a, **k: ([2], [3], [2, 3], 1, 1, 1, [1, 1], "ok", "store-A"),
        )
        r_8 = cache.query_with_provenance_v206(
            "ck", str(db_p), "pub", "s1", qv, 1, 1, 1, 1, "store-A", 1, 1,
            inner_fn=lambda *a, **k: ([2], [3], [2, 3], 1, 1, 1, [1, 1], "ok"),
        )
        r_b = cache.query_with_provenance_v206(
            "ck", str(db_p), "pub", "s1", qv, 1, 1, 1, 1, "store-A", 1, 1,
            inner_fn=lambda *a, **k: ([2], [3], [2, 3], 1, 1, 1, [1, 1], "ok", "store-B"),
        )
        r_c = cache.query_with_provenance_v206(
            "ck", str(db_p), "pub", "s1", qv, 1, 1, 1, 1, "store-A", 1, 1,
            inner_fn=lambda *a, **k: ([6], [7], [6, 7], 1, 1, 1, [1, 1], "ok", "store-C"),
        )
        prov_ok = (
            r_a["reason"] == "ok"
            and r_8["reason"] == "missing_inner_store_provenance"
            and r_b["reason"] == "inner_store_provenance_mismatch"
            and r_c["reason"] == "inner_store_provenance_mismatch"
        )

    # 2. Tie-safe dual-channel economics
    npz = np.load(str(REAL_NPZ))
    D_all = np.ascontiguousarray(npz["D"], dtype=np.float32)
    Q_all = np.ascontiguousarray(npz["Q"], dtype=np.float32)
    b57 = _bench_scale(D_all, Q_all, 57_638, n_q=30)
    b100 = _bench_scale(D_all, Q_all, 100_000, n_q=30)

    # 3. 64k strict schedule accounting + 6 negative controls
    scheduled = (
        [{"req_id": i, "phase": "stable_gen1"} for i in range(0, 30_000)]
        + [{"req_id": i, "phase": "transition_1_to_2"} for i in range(30_000, 34_000)]
        + [{"req_id": i, "phase": "stable_gen2"} for i in range(34_000, 64_000)]
    )
    outcomes = [
        {"req_id": r["req_id"], "status": "refused" if (30_000 <= r["req_id"] < 30_100) else "served"}
        for r in scheduled
    ]
    acc_clean = validate_accounting_v206(scheduled, outcomes)
    acc_ok = (
        acc_clean["ok"]
        and not validate_accounting_v206([], [])["ok"]
        and not validate_accounting_v206(scheduled[:10], outcomes[:10])["ok"]
        and not validate_accounting_v206(scheduled + [{"req_id": 64000, "phase": "rogue"}], outcomes + [{"req_id": 64000, "status": "served"}])["ok"]
        and not validate_accounting_v206([{"req_id": True, "phase": "stable_gen1"}] + scheduled[1:], [{"req_id": True, "status": "served"}] + outcomes[1:])["ok"]
        and not validate_accounting_v206(scheduled, outcomes, min_transition_avail=float("nan"))["ok"]
        and not validate_accounting_v206(scheduled, outcomes[:-1] + [outcomes[0]])["ok"]
    )

    all_ok = prov_ok and b57["ok"] and b100["ok"] and acc_ok
    payload = {
        "round": "206_phaseC",
        "commit": _git_head(),
        "review_commit": "c5b2c7d",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round206_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "three_store_provenance": {
            "a_reason": r_a["reason"],
            "eight_tuple_reason": r_8["reason"],
            "b_reason": r_b["reason"],
            "c_reason": r_c["reason"],
            "ok": bool(prov_ok),
        },
        "dual_channel_tiesafe_economics": {"57638": b57, "100000": b100},
        "schedule_64k_accounting": {"total": acc_clean["total"], "by_phase": acc_clean["by_phase"], "ok": bool(acc_ok)},
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R206C ok={all_ok} prov={prov_ok} 57k={b57['v203_ms']}vs{b57['ts64_ms']}ms({b57['speedup']}x) 100k={b100['v203_ms']}vs{b100['ts64_ms']}ms({b100['speedup']}x) acc64k={acc_ok}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} worker={payload['worker_sha256'][:12]}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
