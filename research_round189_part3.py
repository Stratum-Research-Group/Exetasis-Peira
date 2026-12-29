#!/usr/bin/env python3
"""
research_round189_part3.py — Closes remaining Round 189 gates (review 94e25b4):
  1. ArguAna FULL-SORT (no `argpartition` pre-filtering!) tie verification
     across ALL `1,406` queries using `select_protected_score_merged_v189`
     with explicit `eligible_mask`.
  2. 2,000-query live authenticated `score_merged=True` serving sweep with
     EVERY SINGLE response checked by `validate_live_response_v189` (no
     duplicate IDs, exact `revs` length, exact `store_id`/`gen`/`mv`/`ar`).

Writes runs_v3/research_round189_part3/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from research_round158 import _setup_store
from research_round181_part6 import _find_minilm_snapshot, _load_beir
from round189_worker import (
    AuthBoundCompactCacheV186,
    publish_membership_snapshot_v179,
    select_protected_score_merged_v189,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
    validate_live_response_v189,
)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round189_part3"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


@torch.no_grad()
def run_arguana_full_sort_ties() -> Dict[str, Any]:
    from sentence_transformers import SentenceTransformer  # type: ignore
    snap = _find_minilm_snapshot()
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_beir("arguana")
    valid_qi = [i for i, qid in enumerate(q_ids) if qid in qrels]

    D = model.encode(doc_texts, batch_size=512, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    Q = model.encode([q_texts[i] for i in valid_qi], batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    device = torch.device("cuda")
    scores_all = (torch.from_numpy(Q).to(device) @ torch.from_numpy(D).to(device).T).cpu().numpy()

    rng = np.random.default_rng(18930)
    act_mask = np.zeros(len(doc_ids), dtype=bool)
    act_mask[rng.permutation(len(doc_ids))[:int(0.65 * len(doc_ids))]] = True
    elig_mask = np.ones(len(doc_ids), dtype=bool)

    mismatches = 0
    tie_queries = 0
    for r in range(len(valid_qi)):
        row = scores_all[r]
        top11 = np.sort(np.partition(row, -11)[-11:])[::-1]
        is_tie = abs(float(top11[9]) - float(top11[10])) < 1e-6
        if is_tie:
            tie_queries += 1
        # Full-vector exact call (NO argpartition pre-filtering!)
        full_sel = select_protected_score_merged_v189(row, act_mask, p=9, k=10, eligible_mask=elig_mask)
        # Fast pre-filtered call
        act_arr = np.flatnonzero(act_mask)
        ig = np.argpartition(-row, 15)[:15]
        sa = row[act_arr]
        ia = np.argpartition(-sa, 10)[:10]
        cands = np.unique(np.concatenate([ig, act_arr[ia]]))
        fast_sub = select_protected_score_merged_v189(row[cands], act_mask[cands], p=9, k=10, eligible_mask=elig_mask[cands])
        fast_sel = [int(cands[j]) for j in fast_sub]
        if full_sel != fast_sel:
            mismatches += 1
    return {"n_queries": len(valid_qi), "boundary_ties": tie_queries, "full_vs_fast_mismatches": mismatches, "ok": bool(mismatches == 0)}


def run_2000q_live_validated() -> Dict[str, Any]:
    d, n_q = 4, 2000
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids_a, Xa, Ya, *_ = _setup_store(root, "lv189", "store-189", origin=0.0, n_facts=64)
        unified_staged_worker_v186(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a)
        ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "store-189", "S", 1, set(range(0, 32)), set(range(32, 64)))

        cache = AuthBoundCompactCacheV186(max_entries=8)
        passed = 0
        lats = []
        for _ in range(n_q):
            t1 = time.perf_counter()
            act, dor, comb, gg, gar, gmv, gr, reason = cache.query_dual_channel_authoritative(
                a[3], a[1], a[2], "S", qv, 1, 7, 3,
                min_auth_rev=ar, expected_store_id="store-189",
                expected_membership_ver=1, expected_gen=1, score_merged=True,
            )
            lats.append((time.perf_counter() - t1) * 1000.0)
            if reason is None:
                v = validate_live_response_v189(
                    comb.tolist(), list(gr), gg, gar, gmv, "store-189",
                    "store-189", 1, ar, 1, expected_winner=2, revoked_ids=set(),
                )
                if v["passed"]:
                    passed += 1
        la = np.asarray(lats, dtype=np.float64)
        snap = cache.inspect_actual_cached_bytes()
    return {
        "n_queries": n_q,
        "validated_passed": passed,
        "p50_ms": round(float(np.percentile(la, 50)), 3),
        "p95_ms": round(float(np.percentile(la, 95)), 3),
        "p99_ms": round(float(np.percentile(la, 99)), 3),
        "y_cache_loads": snap["y_cache_loads"],
        "y_cache_hits": snap["y_cache_hits"],
        "ok": bool(passed == n_q and snap["y_cache_loads"] == 1),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r_ties = run_arguana_full_sort_ties()
    r_live = run_2000q_live_validated()
    all_ok = bool(r_ties["ok"] and r_live["ok"])
    payload = {
        "round": "189_part3_fullsort_and_2000q",
        "commit": _git_head(),
        "review_commit": "94e25b4",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round189_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "arguana_full_sort_ties": r_ties,
        "live_2000q_validated": r_live,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R189p3 ArguAna full-sort: {r_ties}")
    print(f"R189p3 live 2000q:        {r_live}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
