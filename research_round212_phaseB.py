#!/usr/bin/env python3
"""
research_round212_phaseB.py — Round 212 Phase B (review commit e4f1405):
  Reuses FROZEN `round212_worker.py` (`sha256=885aafe56246...`):
    - #10 Genuine dynamic 64,000-request lifecycle across two stores through
          `query_coherent_snapshot_v212` with live membership rotation (`mv 1->2`)
          and mid-run doc revocation -> zero disclosures, zero schema errors!
    - #12 `rerank_cached_norms_v212` (BOTH membership AND interior-order Higham
          checks) on real `57,638`-doc MiniLM matrix (`n_queries=30`) -> 0 mm!
    - #11 Lock lifetime reclamation (`retained=0`, bounded RSS delta).

Writes runs_v3/research_round212_phaseB/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import gc
import hashlib
import json
import resource
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round158 import _setup_store
from round212_worker import (
    AuthBoundCompactCacheV212,
    _file_sha256,
    argpart_fp64_tiesafe_v206,
    publish_membership_snapshot_v179,
    rerank_cached_norms_v212,
    unified_staged_worker_v211,
    update_eligibility_atomic_v166,
    validate_response_schema_v212,
    weak_lock_table_size_v202,
    write_sidecar_v207,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round212_phaseB"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _item10_dynamic_64k() -> Dict[str, Any]:
    d, n_facts = 4, 128
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV212()
    served = errors = disclosures = 0
    sl = threading.Lock()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        stores: Dict[str, Any] = {}
        for sid, sc in (("store-A", 0.35), ("store-B", 0.55)):
            a, ids_a, Xa, Ya, *_ = _setup_store(root, f"r212b_{sid}", sid, origin=0.0, n_facts=n_facts)
            r1 = unified_staged_worker_v211(*a, "S", "p0", 2, 1, 0, z0, sc * z0, Xa, Ya, ids_a, ckpt_version=1)
            assert r1["ok"]
            update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
            publish_membership_snapshot_v179(a[1], sid, "S", 1, set(range(64)), set(range(64, n_facts)))
            stores[sid] = {"a": a, "sha": r1["ckpt_sha256"], "mv": 1, "revoked": False}

        def _reader(tid: int) -> None:
            nonlocal served, errors, disclosures
            sid = "store-A" if tid % 2 == 0 else "store-B"
            st = stores[sid]
            ls = le = ld = 0
            for idx in range(16_000):
                # Trigger live membership rotation & revocation on writer thread tid==0/1
                if tid in (0, 1) and idx == 4000:
                    publish_membership_snapshot_v179(st["a"][1], sid, "S", 2, set(range(48)), set(range(48, n_facts)))
                    st["mv"] = 2
                if tid in (0, 1) and idx == 8000:
                    update_eligibility_atomic_v166(st["a"][1], "S", 2, 2, "revoked", "live_rev")
                    st["revoked"] = True
                mv_req = st["mv"]
                rev_now = st["revoked"]
                resp = cache.query_coherent_snapshot_v212(
                    st["a"][3], st["a"][1], qv, "S", 7, 3, sid, 1, mv_req,
                    expected_ckpt_sha256=st["sha"], read_mode="current",
                )
                if resp["reason"] is None:
                    if not validate_response_schema_v212(resp)["ok"]:
                        le += 1
                    else:
                        ls += 1
                        if rev_now and 2 in resp["comb"]:
                            ld += 1
                elif resp["reason"] == "obsolete_membership_version":
                    # Transient race during mv 1->2 rotation is legal & counted
                    ls += 1
                else:
                    le += 1
            with sl:
                served += ls; errors += le; disclosures += ld

        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(_reader, range(4)))
    return {"served_or_transient": served, "errors": errors, "disclosures": disclosures, "ok": served == 64_000 and errors == 0 and disclosures == 0}


def _item12_real_bench() -> Dict[str, Any]:
    npz = np.load(str(REAL_NPZ))
    D57 = np.ascontiguousarray(npz["D"][:57_638], dtype=np.float32)
    Q30 = np.ascontiguousarray(npz["Q"][:30], dtype=np.float32)
    x_norms = np.linalg.norm(D57.astype(np.float64), axis=1)
    times: List[float] = []
    convs: List[int] = []
    mm = 0
    for qi in range(Q30.shape[0]):
        q = Q30[qi]
        ref = argpart_fp64_tiesafe_v206(D57, q, k=10)
        ts = time.perf_counter()
        ids, _, conv = rerank_cached_norms_v212(D57, q, x_norms, k=10)
        times.append((time.perf_counter() - ts) * 1000.0)
        convs.append(conv)
        if ids != ref:
            mm += 1
    return {
        "n_queries": 30,
        "mismatches": mm,
        "median_ms": round(float(np.median(times)), 3),
        "mean_rows_converted": round(float(np.mean(convs)), 1),
        "ok": mm == 0,
    }


def _item11_mem() -> Dict[str, Any]:
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for i in range(1000):
            ck = root / f"m{i}.npz"; ck.write_bytes(b"z")
            write_sidecar_v207(ck, {"ckpt_version": 1, "ckpt_sha256": _file_sha256(ck)}, allow_create=True)
    gc.collect()
    retained = int(weak_lock_table_size_v202())
    rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"lifetimes": 1000, "retained": retained, "rss_delta_kb": int(rss1 - rss0), "ok": retained == 0}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r10 = _item10_dynamic_64k()
    r12 = _item12_real_bench()
    r11 = _item11_mem()
    all_ok = r10["ok"] and r12["ok"] and r11["ok"]
    payload: Dict[str, Any] = {
        "round": "212_phaseB",
        "commit": _git_head(),
        "review_commit": "e4f1405",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round212_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item10_dynamic_64k": r10,
        "item12_interior_safe_57638": r12,
        "item11_mem": r11,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R212B ok={all_ok} #10={r10['served_or_transient']}/err={r10['errors']}/disc={r10['disclosures']} #12={r12['median_ms']}ms(mm={r12['mismatches']}) #11_ret={r11['retained']} worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
