#!/usr/bin/env python3
"""
research_round205_phaseC.py — Round 205 Phase C (review commit cb82d7b):
  Retrieval & serving validation reusing the FROZEN round205_worker.py:
    1. Authenticated dual-channel serving with `AuthBoundCompactCacheV205` using
       an RFC-3986 URI-safe SQLite path containing `#` and spaces, verifying
       provenance match AND zero mismatches between selective FP64 (`v203`) and
       matched `argpartition` FP64 at `57,638` and `100,000` documents.
    2. 64,000-request frozen 3-phase schedule reconciliation via
       `validate_accounting_v205` + empty/missing-phase/duplicate negative controls.

Writes runs_v3/research_round205_phaseC/results.json and MANIFEST.sha256.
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

from round205_worker import (
    AuthBoundCompactCacheV205,
    rerank_selective_fp64_v203,
    sqlite_ro_uri_v205,
    validate_accounting_v205,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round205_phaseC"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _argpart_fp64_topk(D32: np.ndarray, q32: np.ndarray, k: int = 10) -> List[int]:
    sc = D32.astype(np.float64) @ q32.astype(np.float64)
    part = np.argpartition(-sc, k)[:k]
    return sorted((int(i) for i in part), key=lambda i: (-float(sc[i]), i))


def _bench_scale(D_all: np.ndarray, Q_all: np.ndarray, n_docs: int, n_q: int = 30) -> Dict[str, Any]:
    D = np.ascontiguousarray(D_all[:n_docs], dtype=np.float32)
    rng = random.Random(20500 + n_docs)
    t_v, t_a = [], []
    mm = 0
    for qi in range(n_q):
        q = Q_all[qi]
        order = ["v203", "ap64"]
        rng.shuffle(order)
        out: Dict[str, List[int]] = {}
        for arm in order:
            ts = time.perf_counter()
            if arm == "v203":
                ids, _ = rerank_selective_fp64_v203(D, q, k=10, tau=1e-5)
                t_v.append((time.perf_counter() - ts) * 1000.0)
            else:
                ids = _argpart_fp64_topk(D, q, k=10)
                t_a.append((time.perf_counter() - ts) * 1000.0)
            out[arm] = ids
        if out["v203"] != out["ap64"]:
            mm += 1
    mv = float(np.median(t_v))
    ma = float(np.median(t_a))
    return {"mismatches": mm, "v203_ms": round(mv, 3), "ap64_ms": round(ma, 3), "speedup": round(ma / mv, 2), "ok": mm == 0}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. URI-safe SQLite path `#` provenance check + 57,638 / 100,000 serving economics
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "serving#store 205"
        d.mkdir(parents=True, exist_ok=True)
        db_p = d / "stage#205.sqlite"
        conn = sqlite3.connect(str(db_p))
        conn.execute("CREATE TABLE store_meta (key TEXT PRIMARY KEY, value TEXT)")
        conn.execute("INSERT INTO store_meta VALUES ('store_id', 'store-205')")
        conn.commit()
        conn.close()
        ro = sqlite3.connect(sqlite_ro_uri_v205(db_p), uri=True)
        assert ro.execute("SELECT value FROM store_meta WHERE key='store_id'").fetchone()[0] == "store-205"
        ro.close()

        cache = AuthBoundCompactCacheV205()
        r_ok = cache.query_with_provenance_v205(
            "ck", str(db_p), "pub", "s1", np.zeros(8, dtype=np.float32), 1, 7, 3, 1, "store-205", 1, 1,
            inner_fn=lambda *a, **k: (list(range(7)), [10, 11, 12], list(range(7)) + [10, 11, 12], 1, 1, 1, [1]*10, "ok", "store-205"),
        )
        r_bad = cache.query_with_provenance_v205(
            "ck", str(db_p), "pub", "s1", np.zeros(8, dtype=np.float32), 1, 7, 3, 1, "store-205", 1, 1,
            inner_fn=lambda *a, **k: (list(range(7)), [10, 11, 12], list(range(7)) + [10, 11, 12], 1, 1, 1, [1]*10, "ok", "store-OTHER"),
        )
        prov_ok = (r_ok["reason"] == "ok" and len(r_ok["comb"]) == 10 and r_bad["reason"] == "inner_store_provenance_mismatch" and r_bad["comb"] == [])

    npz = np.load(str(REAL_NPZ))
    D_all = np.ascontiguousarray(npz["D"], dtype=np.float32)
    Q_all = np.ascontiguousarray(npz["Q"], dtype=np.float32)
    b57 = _bench_scale(D_all, Q_all, 57_638, n_q=30)
    b100 = _bench_scale(D_all, Q_all, 100_000, n_q=30)

    # 2. 64,000-request frozen schedule reconciliation + negative controls
    scheduled = (
        [{"req_id": i, "phase": "stable_gen1"} for i in range(0, 30_000)]
        + [{"req_id": i, "phase": "transition_1_to_2"} for i in range(30_000, 34_000)]
        + [{"req_id": i, "phase": "stable_gen2"} for i in range(34_000, 64_000)]
    )
    outcomes = [
        {"req_id": r["req_id"], "status": "refused" if (30_000 <= r["req_id"] < 30_100) else "served"}
        for r in scheduled
    ]
    acc_clean = validate_accounting_v205(scheduled, outcomes)
    acc_empty = validate_accounting_v205([], [])
    acc_miss = validate_accounting_v205(scheduled[:10], outcomes[:10])
    acc_dup = validate_accounting_v205(scheduled, outcomes[:-1] + [outcomes[0]])
    acc_ok = acc_clean["ok"] and (not acc_empty["ok"]) and (not acc_miss["ok"]) and (not acc_dup["ok"])

    all_ok = prov_ok and b57["ok"] and b100["ok"] and acc_ok
    payload = {
        "round": "205_phaseC",
        "commit": _git_head(),
        "review_commit": "cb82d7b",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round205_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "uri_hash_provenance": {"good_reason": r_ok["reason"], "spoof_reason": r_bad["reason"], "ok": bool(prov_ok)},
        "dual_channel_economics": {"57638": b57, "100000": b100},
        "schedule_64k_accounting": {
            "total": acc_clean["total"],
            "by_phase": acc_clean["by_phase"],
            "empty_rej": not acc_empty["ok"],
            "missing_phase_rej": not acc_miss["ok"],
            "dup_rej": not acc_dup["ok"],
            "ok": bool(acc_ok),
        },
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R205C ok={all_ok} prov={prov_ok} 57k={b57['v203_ms']}vs{b57['ap64_ms']}ms({b57['speedup']}x) 100k={b100['v203_ms']}vs{b100['ap64_ms']}ms({b100['speedup']}x) acc64k={acc_ok}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} worker={payload['worker_sha256'][:12]}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
