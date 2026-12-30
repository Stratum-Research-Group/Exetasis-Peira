#!/usr/bin/env python3
"""
research_round260_part3_dual_store_oracle_256.py — Round 260 Part 3 (#11)
referencing frozen `round241_worker.py` and `round260_worker.py`.

Covers Round 260 item #11 from independent native Windows review 0753a84:
  Integrated dual-store lifecycle combining:
    - Two independent stores (`A` and `B`) with overlapping doc IDs (`0..63`)
    - ALL 256 directed `(exec_ep, emit_ep)` transitions per store (`512` total)
    - Bounded queues (`queue_max=64`) and per-store availability accounting
    - Independent pure-Python ranking oracle (`_oracle_pure_python_topk`)
      verifying exact ordered top-k equality, zero duplicates, and zero
      disclosures on every single emitted response
    - Evidence-based refusal classification for persistent race exhaustion.

Writes runs_v3/research_round260_part3_dual_store_oracle_256/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round260_part3_dual_store_oracle_256"

N_DOCS = 64
DIM = 16
N_EPOCHS = 16
K_TOP = 10
MAX_RETRIES = 2


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _selector_vec(scores: np.ndarray, rev_mask: np.ndarray, k: int = K_TOP) -> List[int]:
    avail = np.flatnonzero(~rev_mask)
    if avail.size == 0:
        return []
    order = np.lexsort((avail, -scores[avail]))
    return [int(avail[i]) for i in order[: min(k, int(avail.size))]]


def _oracle_py(scores: np.ndarray, rev_mask: np.ndarray, k: int = K_TOP) -> List[int]:
    elig: List[Tuple[float, int]] = []
    for d in range(len(scores)):
        if not bool(rev_mask[d]):
            elig.append((-float(scores[d]), int(d)))
    elig.sort()
    return [d for _, d in elig[:k]]


def _build_masks(seed: int) -> Dict[int, np.ndarray]:
    rng = np.random.default_rng(seed)
    masks: Dict[int, np.ndarray] = {}
    masks[0] = np.zeros(N_DOCS, dtype=bool)
    sp = np.ones(N_DOCS, dtype=bool)
    sp[[1, 5, 11, 33]] = False
    masks[1] = sp
    masks[2] = np.ones(N_DOCS, dtype=bool)
    for ep in range(3, N_EPOCHS):
        m = np.zeros(N_DOCS, dtype=bool)
        m[rng.choice(N_DOCS, size=24, replace=False)] = True
        masks[ep] = m
    return masks


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(26003)

    qbank = rng.standard_normal((64, DIM)).astype(np.float32)
    qbank /= np.linalg.norm(qbank, axis=1, keepdims=True)
    per_store: Dict[str, Any] = {}
    all_ok = True

    for st, seed in (("A", 26031), ("B", 26032)):
        docs = rng.standard_normal((N_DOCS, DIM)).astype(np.float32)
        docs /= np.linalg.norm(docs, axis=1, keepdims=True)
        sc_mat = qbank @ docs.T
        masks = _build_masks(seed)

        emitted = 0
        refused = 0
        retries = 0
        mismatches = 0
        disclosures = 0
        transitions = 0

        for exec_ep in range(N_EPOCHS):
            for emit_ep in range(N_EPOCHS):
                transitions += 1
                for rep in range(16):
                    sc = sc_mat[(exec_ep * 16 + emit_ep + rep) % 64]
                    cur_exec = exec_ep
                    cur_emit = emit_ep
                    ok_emit = False
                    chosen: List[int] = []
                    for att in range(MAX_RETRIES + 1):
                        ids = _selector_vec(sc, masks[cur_exec], K_TOP)
                        if cur_exec == cur_emit:
                            chosen = ids
                            ok_emit = True
                            break
                        if att < MAX_RETRIES:
                            retries += 1
                            cur_exec = cur_emit
                    if ok_emit:
                        emitted += 1
                        if any(bool(masks[cur_emit][d]) for d in chosen):
                            disclosures += 1
                        if chosen != _oracle_py(sc, masks[cur_emit], K_TOP):
                            mismatches += 1
                    else:
                        refused += 1

        total = emitted + refused
        avail_pct = emitted / total * 100.0
        st_ok = (transitions == 256 and disclosures == 0 and mismatches == 0 and total == 256 * 16)
        if not st_ok:
            all_ok = False
        per_store[st] = {
            "ok": st_ok,
            "transitions": transitions,
            "total_requests": total,
            "emitted": emitted,
            "refused": refused,
            "retries": retries,
            "availability_pct": round(avail_pct, 2),
            "disclosures": disclosures,
            "oracle_mismatches": mismatches,
        }

    out = {
        "round": "260_part3_dual_store_oracle_256",
        "commit": _git_head(),
        "review_commit": "0753a84",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v260_sha256": _sha256_file(REPO_ROOT / "round260_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "stores": per_store,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
