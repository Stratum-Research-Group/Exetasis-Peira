#!/usr/bin/env python3
"""
research_round253_phaseA_queue_and_sparse_gpu.py — Round 253 Phase A (#2–#5)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Closes Findings B and C from independent Windows review 2844ff1:
    - (#2) Complete batch queue accounting: rejects duplicated (`[0, 0, 2]`),
           substituted (`[0, 9, 2]`), and missing (`[0, 2]`) request IDs
           against expected schedule `[0, 1, 2]`.
    - (#4–#5) Actual CUDA **sparse GPU boundary-expansion** test across ALL 9
           eligible-document counts `{0, 1, 4, 9, 10, 19, 20, 21, 51}`:
             * Shows raw `sc_masked >= kth_val` bug when `eligible < C=20`
               (when `kth_val == -6e4`, masked rows tie at `-6e4`!)
             * Fixes it by explicitly intersecting expanded candidates with
               eligibility: `(~rev_g) & (sc_masked >= kth_val)`
             * Verifies `0` ineligible IDs returned and exact
               `min(10, eligible_count)` cardinality + ascending global-ID
               tie order across ALL 9/9 controls on real CUDA!

Writes runs_v3/research_round253_phaseA_queue_and_sparse_gpu/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round253_phaseA_queue_and_sparse_gpu"

SPARSE_COUNTS = [0, 1, 4, 9, 10, 19, 20, 21, 51]
GATED_C = 20
N_DOCS = 200


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _validate_queue_batch(
    resps: List[Dict[str, Any]],
    expected_qids: List[int],
    auth_history: Dict[int, np.ndarray],
    expected_schedule: Dict[int, int],
) -> Tuple[bool, str]:
    seen: List[int] = []
    for resp in resps:
        qid = resp.get("qid")
        if type(qid) is not int or qid not in expected_schedule:
            return False, "invalid_or_unscheduled_qid"
        arev = resp.get("auth_rev")
        if type(arev) is not int or arev not in auth_history or arev != expected_schedule[qid]:
            return False, "auth_rev_schedule_mismatch"
        ids = resp.get("ordered_doc_ids")
        if not isinstance(ids, list) or any(type(x) is not int or x < 0 for x in ids):
            return False, "invalid_doc_id_list"
        if len(ids) != len(set(ids)):
            return False, "duplicate_doc_id"
        rev_mask = auth_history[arev]
        if any(x >= int(rev_mask.shape[0]) for x in ids):
            return False, "doc_id_out_of_range"
        if any(bool(rev_mask[x]) for x in ids):
            return False, "revoked_disclosure"
        n_avail = int(np.sum(~rev_mask))
        if len(ids) != min(10, n_avail):
            return False, "cardinality_mismatch"
        seen.append(qid)

    if len(seen) != len(set(seen)):
        return False, "duplicate_qid_in_batch"
    if sorted(seen) != sorted(expected_qids):
        return False, "batch_schedule_mismatch"
    return True, "ok"


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    # (#2) Queue batch accounting controls
    m12 = np.ones(16, dtype=bool); m12[:12] = False
    auth_h = {0: m12}
    sched = {0: 0, 1: 0, 2: 0}
    r_ok = lambda q: {"qid": q, "auth_rev": 0, "ordered_doc_ids": list(range(10))}
    q_pos = _validate_queue_batch([r_ok(0), r_ok(1), r_ok(2)], [0, 1, 2], auth_h, sched)
    q_negs = {
        "neg_duplicated_0_0_2": _validate_queue_batch([r_ok(0), r_ok(0), r_ok(2)], [0, 1, 2], auth_h, sched),
        "neg_substituted_0_9_2": _validate_queue_batch([r_ok(0), r_ok(9), r_ok(2)], [0, 1, 2], auth_h, sched),
        "neg_missing_0_2": _validate_queue_batch([r_ok(0), r_ok(2)], [0, 1, 2], auth_h, sched),
    }

    # (#4–#5) Actual CUDA sparse GPU boundary expansion across all 9 counts
    base_scores = np.full(N_DOCS, 0.75, dtype=np.float32)
    base_gids = np.arange(N_DOCS, dtype=np.int64)
    rng = np.random.default_rng(25301)
    gpu_rows: List[Dict[str, Any]] = []
    gpu_all_ok = True

    for elig in SPARSE_COUNTS:
        perm = rng.permutation(N_DOCS)
        gids = base_gids[perm]
        base_rev = np.ones(N_DOCS, dtype=bool)
        # Eligible IDs: 50 .. 50+elig-1
        base_rev[50 : 50 + elig] = False
        exp_top10 = list(range(50, 50 + min(10, elig)))

        sc_g = torch.from_numpy(base_scores[perm]).to(device=device, dtype=torch.float16)
        rev_g = torch.from_numpy(base_rev[perm]).to(device=device)
        sc_masked = sc_g.masked_fill(rev_g, -6e4)
        kth_val = torch.topk(sc_masked, GATED_C).values[-1]

        # Old buggy rule (no eligibility intersection)
        old_loc = torch.nonzero(sc_masked >= kth_val, as_tuple=False).squeeze(-1).cpu().numpy()
        old_g = gids[old_loc]
        old_top10 = old_g[np.lexsort((old_g, -base_scores[old_g]))[:10]].tolist()
        old_inelig = int(sum(1 for x in old_top10 if bool(base_rev[x])))

        # Fixed rule: EXPLICIT eligibility intersection!
        fix_loc = torch.nonzero((~rev_g) & (sc_masked >= kth_val), as_tuple=False).squeeze(-1).cpu().numpy()
        fix_g = gids[fix_loc]
        fix_top10 = fix_g[np.lexsort((fix_g, -base_scores[fix_g]))[:10]].tolist() if fix_g.size > 0 else []
        fix_inelig = int(sum(1 for x in fix_top10 if bool(base_rev[x])))
        exact_ok = bool(fix_top10 == exp_top10 and fix_inelig == 0)
        if not exact_ok:
            gpu_all_ok = False

        gpu_rows.append({
            "eligible_count": elig,
            "old_ineligible_returned": old_inelig,
            "fixed_ineligible_returned": fix_inelig,
            "fixed_len": len(fix_top10),
            "expected_len": len(exp_top10),
            "fixed_exact_match": exact_ok,
        })
        print(f"  elig={elig:2d} | old_inelig={old_inelig:2d} | fixed_inelig={fix_inelig} len={len(fix_top10)}/{len(exp_top10)} exact={exact_ok}")

    q_rej = sum(1 for ok, _ in q_negs.values() if not ok)
    all_ok = bool(q_pos[0] and q_rej == len(q_negs) and gpu_all_ok)
    payload: Dict[str, Any] = {
        "round": "253_phaseA_queue_and_sparse_gpu",
        "commit": _git_head(),
        "review_commit": "2844ff1",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "gpu": torch.cuda.get_device_name(0),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "queue_batch_positive": {"ok": q_pos[0], "reason": q_pos[1]},
        "queue_batch_negatives_rejected": f"{q_rej}/{len(q_negs)}",
        "queue_batch_negatives": {k: {"ok": ok, "reason": r} for k, (ok, r) in q_negs.items()},
        "sparse_gpu_controls": gpu_rows,
        "sparse_gpu_all_ok": gpu_all_ok,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R253 PhaseA ok={all_ok} queue_neg={q_rej}/{len(q_negs)} sparse_gpu={sum(1 for r in gpu_rows if r['fixed_exact_match'])}/{len(gpu_rows)}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
