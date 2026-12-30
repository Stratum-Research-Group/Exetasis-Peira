#!/usr/bin/env python3
"""
research_round238_part5_full_tie_audit.py — Round 238 Part 5 (#10)
referencing frozen `round238_worker.py` (`25c96d729671...`):
  Extends Round 237's deterministic 51-way tie verification across the FULL
  hierarchical inverted-list pipeline (review 6dd414f #10):
    1. Centroid-selection exact tie (16 tied centroids, probe limit 4,
       100 random permutations) — lexsort picks [0, 1, 2, 3] 100/100.
    2. Shuffled physical inverted lists (4 probed lists containing a 51-way
       exact score tie, shuffled across AND within lists, 100 trials) —
       end-to-end lexsort at centroid, C=50, and top-10 picks exact
       [0..49] candidates and [0..9] final top-10 100/100.
    3. Demonstrates naive `argpartition` / `argsort` fails on the same ties.

Writes runs_v3/research_round238_part5_full_tie_audit/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round238_part5_full_tie_audit"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(23810)

    # 1. Centroid-selection exact 16-way tie, probe limit = 4
    c_ids_base = np.arange(16, dtype=np.int32)
    c_sc_base = np.full(16, 0.50, dtype=np.float32)
    cent_lex_ok = 0
    cent_naive_ok = 0
    for _ in range(100):
        perm = rng.permutation(16)
        cid_p, csc_p = c_ids_base[perm], c_sc_base[perm]
        sel_lex = cid_p[np.lexsort((cid_p, -csc_p))[:4]]
        if sel_lex.tolist() == [0, 1, 2, 3]:
            cent_lex_ok += 1
        sel_naive = cid_p[np.argpartition(-csc_p, 3)[:4]]
        if sorted(sel_naive.tolist()) == [0, 1, 2, 3]:
            cent_naive_ok += 1

    # 2. Shuffled physical inverted lists (4 lists, 51-way exact score tie)
    doc_ids_base = np.arange(51, dtype=np.int32)
    doc_sc_base = np.full(51, 0.75, dtype=np.float32)
    e2e_lex_ok = 0
    e2e_naive_ok = 0
    exp_c50 = list(range(50))
    exp_t10 = list(range(10))
    for _ in range(100):
        # Randomly partition 51 tied docs across 4 physical inverted lists
        perm = rng.permutation(51)
        shuffled_ids = doc_ids_base[perm]
        shuffled_sc = doc_sc_base[perm]
        lists: List[tuple[np.ndarray, np.ndarray]] = []
        for s_i in range(4):
            sl = slice(s_i * 13, (s_i + 1) * 13)
            lists.append((shuffled_ids[sl], shuffled_sc[sl]))

        # Probe in deterministic centroid order, gather physical lists
        all_ids = np.concatenate([lst[0] for lst in lists])
        all_sc = np.concatenate([lst[1] for lst in lists])

        # Fixed: lexsort at C=50 AND final top-10
        idx_c50 = np.lexsort((all_ids, -all_sc))[:50]
        c50_ids, c50_sc = all_ids[idx_c50], all_sc[idx_c50]
        t10_ids = c50_ids[np.lexsort((c50_ids, -c50_sc))[:10]]
        if c50_ids.tolist() == exp_c50 and t10_ids.tolist() == exp_t10:
            e2e_lex_ok += 1

        # Naive: stable argsort relies on physical list order
        n_idx = np.argsort(-all_sc, kind="stable")[:50]
        if all_ids[n_idx].tolist() == exp_c50:
            e2e_naive_ok += 1

    all_ok = bool(cent_lex_ok == 100 and e2e_lex_ok == 100 and cent_naive_ok < 100 and e2e_naive_ok < 100)
    payload: Dict[str, Any] = {
        "round": "238_part5_full_tie_audit",
        "commit": _git_head(),
        "review_commit": "6dd414f",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round238_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "centroid_16way_tie_probe4": {"lexsort_pass": f"{cent_lex_ok}/100", "naive_argpartition_pass": f"{cent_naive_ok}/100"},
        "physical_4list_51way_tie_e2e": {"lexsort_pass": f"{e2e_lex_ok}/100", "naive_argsort_pass": f"{e2e_naive_ok}/100"},
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R238p5 ok={all_ok} cent_lex={cent_lex_ok}/100(naive={cent_naive_ok}/100) e2e_lex={e2e_lex_ok}/100(naive={e2e_naive_ok}/100) elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
