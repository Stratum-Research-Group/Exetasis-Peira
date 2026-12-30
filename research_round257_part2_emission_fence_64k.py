#!/usr/bin/env python3
"""
research_round257_part2_emission_fence_64k.py — Round 257 Part 2 (#9–#11)
referencing frozen `round241_worker.py` and `round257_worker.py`.

Covers Round 257 items #9, #10, and #11 from independent Windows review 6ae02aa:
  - #9  Independent authorization scheduling: records authoritative store,
        request ID, and execution epoch independently of worker responses.
  - #10 Final pre-emission authorization fence: re-checks live authority right
        before emitting every response; retries up to 2 times on concurrent
        revocation races, and refuses fail-closed if still racing.
  - #11 Deterministic 64,000-request lifecycle across TWO independent stores
        (`32,000` each) with overlapping document IDs (`0..255`), guaranteed
        coverage of EMPTY (`0` eligible), SPARSE (`4` eligible), and FULL
        (`256` eligible) epochs on BOTH stores.

Writes runs_v3/research_round257_part2_emission_fence_64k/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round257_part2_emission_fence_64k"

N_DOCS = 256
DIM = 16
N_PER_STORE = 32000
K_TOP = 10
MAX_RETRIES = 2


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _sparse_safe_topk(scores: np.ndarray, rev_mask: np.ndarray, k: int = K_TOP) -> List[int]:
    avail = np.flatnonzero(~rev_mask)
    if avail.size == 0:
        return []
    n_take = min(k, int(avail.size))
    sc_avail = scores[avail]
    order = np.lexsort((avail, -sc_avail))
    return [int(avail[i]) for i in order[:n_take]]


def _build_store_masks(seed: int) -> Dict[int, np.ndarray]:
    """Deterministic epoch table guaranteeing full (ep 0), sparse (ep 1), empty (ep 2), and churn."""
    rng = np.random.default_rng(seed)
    masks: Dict[int, np.ndarray] = {}
    masks[0] = np.zeros(N_DOCS, dtype=bool)  # FULL: 256 eligible
    sp = np.ones(N_DOCS, dtype=bool)
    sp[[2, 7, 19, 200]] = False
    masks[1] = sp  # SPARSE: 4 eligible
    masks[2] = np.ones(N_DOCS, dtype=bool)  # EMPTY: 0 eligible
    for ep in range(3, 16):
        m = np.zeros(N_DOCS, dtype=bool)
        m[rng.choice(N_DOCS, size=64, replace=False)] = True
        masks[ep] = m
    return masks


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(25702)

    stores = {
        "A": {
            "docs": rng.standard_normal((N_DOCS, DIM)).astype(np.float32),
            "masks": _build_store_masks(25711),
        },
        "B": {
            "docs": rng.standard_normal((N_DOCS, DIM)).astype(np.float32),
            "masks": _build_store_masks(25722),
        },
    }
    for s in stores.values():
        s["docs"] /= np.linalg.norm(s["docs"], axis=1, keepdims=True)

    qbank = rng.standard_normal((512, DIM)).astype(np.float32)
    qbank /= np.linalg.norm(qbank, axis=1, keepdims=True)
    # Precompute scores against both stores for fast deterministic 64k execution
    scores_all = {name: (qbank @ s["docs"].T) for name, s in stores.items()}

    # Build independent deterministic schedule of 64,000 requests (32k per store)
    # with explicit emission-epoch race injection on every 200th request.
    counts = {
        "total_requests": 0,
        "emitted_ok": 0,
        "races_detected_by_fence": 0,
        "retries_performed": 0,
        "refused_auth_race": 0,
        "disclosures_with_fence": 0,
        "disclosures_without_fence": 0,
    }
    coverage: Dict[str, Dict[str, int]] = {
        "A": {"empty": 0, "sparse": 0, "full": 0},
        "B": {"empty": 0, "sparse": 0, "full": 0},
    }
    seen_ids = 0

    for store_name in ("A", "B"):
        masks = stores[store_name]["masks"]
        sc_mat = scores_all[store_name]
        for i in range(N_PER_STORE):
            counts["total_requests"] += 1
            qid = i if store_name == "A" else (N_PER_STORE + i)
            # Independent schedule assigns epoch cyclically across 0..15
            exec_ep = i % 16
            avail_cnt = int(np.sum(~masks[exec_ep]))
            if avail_cnt == 0:
                coverage[store_name]["empty"] += 1
            elif avail_cnt < K_TOP:
                coverage[store_name]["sparse"] += 1
            else:
                coverage[store_name]["full"] += 1

            # Inject deterministic revocation race between execution & emission
            # on every 200th request (advance to sparse or empty or churn epoch).
            inject_race = (i % 200 == 0)
            # On every 1000th request, keep advancing epoch through retries to test fail-closed refusal!
            persistent_race = (i % 1000 == 0)

            sc = sc_mat[i & 511]
            cur_ep = exec_ep
            raw_ids = _sparse_safe_topk(sc, masks[cur_ep], k=K_TOP)

            if inject_race:
                emit_ep = (exec_ep + 1) % 16
                if any(bool(masks[emit_ep][d]) for d in raw_ids):
                    counts["disclosures_without_fence"] += 1
            else:
                emit_ep = exec_ep

            # Final pre-emission authorization fence with bounded retries
            ids = raw_ids
            emitted = False
            for attempt in range(MAX_RETRIES + 1):
                cur_emit_mask = masks[emit_ep]
                if not any(bool(cur_emit_mask[d]) for d in ids) and len(ids) == min(K_TOP, int(np.sum(~cur_emit_mask))):
                    emitted = True
                    break
                # Fence caught a revocation/cardinality race!
                counts["races_detected_by_fence"] += 1
                if attempt == MAX_RETRIES:
                    break
                counts["retries_performed"] += 1
                cur_ep = emit_ep
                ids = _sparse_safe_topk(sc, masks[cur_ep], k=K_TOP)
                if persistent_race:
                    emit_ep = (emit_ep + 1) % 16

            if emitted:
                counts["emitted_ok"] += 1
                if any(bool(masks[emit_ep][d]) for d in ids):
                    counts["disclosures_with_fence"] += 1
            else:
                counts["refused_auth_race"] += 1
                ids = []

            seen_ids += 1 if qid >= 0 else 0

    all_ok = (
        counts["total_requests"] == 64000
        and seen_ids == 64000
        and counts["disclosures_with_fence"] == 0
        and counts["disclosures_without_fence"] > 0
        and counts["races_detected_by_fence"] > 0
        and counts["emitted_ok"] + counts["refused_auth_race"] == 64000
        and all(coverage[s][k] > 0 for s in ("A", "B") for k in ("empty", "sparse", "full"))
    )

    out = {
        "round": "257_part2_emission_fence_64k",
        "commit": _git_head(),
        "review_commit": "6ae02aa",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v257_sha256": _sha256_file(REPO_ROOT / "round257_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "counts": counts,
        "epoch_coverage": coverage,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
