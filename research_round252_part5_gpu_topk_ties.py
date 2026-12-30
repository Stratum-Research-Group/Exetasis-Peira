#!/usr/bin/env python3
"""
research_round252_part5_gpu_topk_ties.py — Round 252 Part 5 (#15)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Passes 100 shuffled permutations of a 51-way exact boundary tie (with a
  sparse authorization mask revoking 10 of the tied IDs!) through ACTUAL
  GPU `torch.topk` candidate selection at C=20:
    1. Raw `torch.topk(scores, 20)` diagnostic (measures whether raw GPU
       topk preserves ascending global-ID tie order across permutations)
    2. Tie-safe GPU boundary expansion: `kth = torch.topk(scores, C).values[-1]`,
       gather ALL authorized docs with `scores >= kth`, then deterministic
       tie-safe `np.lexsort((global_ids, -scores))[:10]`.
  Requires 100/100 exact ascending global-ID match and 0 revoked disclosures!

Writes runs_v3/research_round252_part5_gpu_topk_ties/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round252_part5_gpu_topk_ties"

N_DOCS = 200
N_TRIALS = 100
GATED_C = 20


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    # 51 tied docs: global IDs 50..100, exact score 0.75; revoke 50..59 (sparse auth!)
    base_scores = np.full(N_DOCS, 0.25, dtype=np.float32)
    base_scores[50:101] = 0.75
    base_rev = np.zeros(N_DOCS, dtype=bool)
    base_rev[50:60] = True
    base_gids = np.arange(N_DOCS, dtype=np.int64)
    expected_top10 = list(range(60, 70))

    raw_exact = 0
    raw_disc = 0
    safe_exact = 0
    safe_disc = 0
    rng = np.random.default_rng(25205)

    for _ in range(N_TRIALS):
        perm = rng.permutation(N_DOCS)
        gids = base_gids[perm]
        sc_g = torch.from_numpy(base_scores[perm]).to(device=device, dtype=torch.float16)
        rev_g = torch.from_numpy(base_rev[perm]).to(device=device)
        sc_masked = sc_g.masked_fill(rev_g, -6e4)

        # 1. Raw GPU torch.topk diagnostic
        raw_loc = torch.topk(sc_masked, GATED_C).indices.cpu().numpy()
        raw_g = gids[raw_loc]
        raw_sc = base_scores[raw_g]
        raw_top10 = raw_g[np.lexsort((raw_g, -raw_sc))[:10]].tolist()
        if raw_top10 == expected_top10:
            raw_exact += 1
        if any(bool(base_rev[x]) for x in raw_top10):
            raw_disc += 1

        # 2. Tie-safe GPU boundary expansion (includes ALL docs tied at C-th score!)
        kth_val = torch.topk(sc_masked, GATED_C).values[-1]
        cand_loc = torch.nonzero(sc_masked >= kth_val, as_tuple=False).squeeze(-1).cpu().numpy()
        cand_g = gids[cand_loc]
        cand_sc = base_scores[cand_g]
        safe_top10 = cand_g[np.lexsort((cand_g, -cand_sc))[:10]].tolist()
        if safe_top10 == expected_top10:
            safe_exact += 1
        if any(bool(base_rev[x]) for x in safe_top10):
            safe_disc += 1

    all_ok = bool(safe_exact == N_TRIALS and safe_disc == 0 and raw_disc == 0)
    payload: Dict[str, Any] = {
        "round": "252_part5_gpu_topk_ties",
        "commit": _git_head(),
        "review_commit": "e295e82",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "gpu": torch.cuda.get_device_name(0),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_trials": N_TRIALS,
        "gated_c": GATED_C,
        "expected_top10": expected_top10,
        "raw_gpu_topk_exact": f"{raw_exact}/{N_TRIALS}",
        "raw_gpu_topk_disclosures": raw_disc,
        "tie_safe_gpu_topk_exact": f"{safe_exact}/{N_TRIALS}",
        "tie_safe_gpu_topk_disclosures": safe_disc,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R252p5 ok={all_ok} raw_gpu={raw_exact}/{N_TRIALS} (disc={raw_disc}) | tie_safe_gpu={safe_exact}/{N_TRIALS} (disc={safe_disc})")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
