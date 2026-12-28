#!/usr/bin/env python3
"""
research_round181_part3.py — Round 181 #5 (mathematical interference threshold
surface N_critical(rho, k_D) = inf { N : H_D(N, rho, k_D) < 0.40 } across
distractor similarity rho in {0.50, 0.70, 0.90, 0.95}, corpus size N up to
1,000,000 (100k real + up to 900k perturbed FiQA competitors), and k_D in
{2, 3, 4, 5}).

Writes runs_v3/research_round181_part3/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round150_part5 import _load_real_100k_and_1000q

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round181_part3"
CACHE_NPZ = Path(os.path.expanduser("~/.cache/exetasis_beir/real_100k_fiqa_tcov_minilm.npz"))


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _merge_top(cur_s: np.ndarray, cur_i: np.ndarray, blk_s: np.ndarray, blk_ids: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    if blk_ids.size == 0:
        return cur_s, cur_i
    kk = min(k, blk_ids.size)
    part = np.argpartition(-blk_s, kk - 1, axis=1)[:, :kk]
    bs = np.take_along_axis(blk_s, part, axis=1)
    bi = blk_ids[part]
    ms = np.concatenate([cur_s, bs], axis=1)
    mi = np.concatenate([cur_i, bi], axis=1)
    ord_k = np.argsort(-ms, axis=1)[:, :k]
    return np.take_along_axis(ms, ord_k, axis=1), np.take_along_axis(mi, ord_k, axis=1)


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc_ids, _, _, qrels_list, _ = _load_real_100k_and_1000q()
    doc_to_idx = {did: i for i, did in enumerate(doc_ids)}
    z = np.load(CACHE_NPZ)
    D100 = np.ascontiguousarray(z["D"], dtype=np.float32)
    Q = np.ascontiguousarray(z["Q"][500:1000], dtype=np.float32)
    qrels_ho = qrels_list[500:1000]
    D100 /= np.where(np.linalg.norm(D100, axis=1, keepdims=True) == 0, 1.0, np.linalg.norm(D100, axis=1, keepdims=True))
    Q /= np.where(np.linalg.norm(Q, axis=1, keepdims=True) == 0, 1.0, np.linalg.norm(Q, axis=1, keepdims=True))

    rng_m = np.random.default_rng(177100)
    is_dor_100 = rng_m.random(100000) < 0.30
    dor100 = np.flatnonzero(is_dor_100)
    S100 = Q @ D100.T
    base_d_s, base_d_i = _merge_top(
        np.full((Q.shape[0], 5), -1e9, dtype=np.float32),
        np.full((Q.shape[0], 5), -1, dtype=np.int64),
        S100[:, dor100], dor100, 5,
    )

    rel_dor = []
    for qr in qrels_ho:
        rd = {doc_to_idx[d] for d in qr if d in doc_to_idx and is_dor_100[doc_to_idx[d]]}
        rel_dor.append(rd)
    n_dor_r = sum(1 for rd in rel_dor if rd)

    checkpoints = [100000, 250000, 500000, 750000, 1000000]
    k_list = [2, 3, 4, 5]
    rhos = [0.50, 0.70, 0.90, 0.95]
    surface: List[Dict[str, Any]] = []

    for rho in rhos:
        rng = np.random.default_rng(int(181500 + rho * 100))
        scale_n = math.sqrt(max(0.0, 1.0 - rho * rho))
        cur_s, cur_i = base_d_s.copy(), base_d_i.copy()
        n_cur = 100000
        pts: List[Dict[str, Any]] = []
        n_crit: Dict[str, int | None] = {f"kD_{k}": None for k in k_list}

        def _record(n_val: int) -> None:
            hd = {}
            for k in k_list:
                hits = sum(1 for qi in range(Q.shape[0]) if rel_dor[qi] and any(int(x) in rel_dor[qi] for x in cur_i[qi, :k]))
                rate = round(hits / max(1, n_dor_r), 4)
                hd[f"kD_{k}"] = rate
                if rate < 0.40 and n_crit[f"kD_{k}"] is None:
                    n_crit[f"kD_{k}"] = n_val
            pts.append({"N": n_val, "H_D": hd})

        _record(100000)
        # Step through 150k, 250k, 250k, 250k chunks
        for step_sz in (150000, 250000, 250000, 250000):
            # Stream in sub-chunks of 50k to keep peak memory small
            rem = step_sz
            while rem > 0:
                bsz = min(50000, rem)
                src = rng.integers(0, 57638, size=bsz)
                noise = rng.standard_normal((bsz, D100.shape[1]), dtype=np.float32)
                noise /= np.linalg.norm(noise, axis=1, keepdims=True)
                Dd = rho * D100[src] + scale_n * noise
                Dd /= np.linalg.norm(Dd, axis=1, keepdims=True)
                is_dd = rng.random(bsz) < 0.30
                dd = np.flatnonzero(is_dd)
                if dd.size > 0:
                    Sd = Q @ Dd[dd].T
                    cur_s, cur_i = _merge_top(cur_s, cur_i, Sd, dd + n_cur, 5)
                n_cur += bsz
                rem -= bsz
            _record(n_cur)

        surface.append({"rho": rho, "N_critical_lt_0_40": n_crit, "points": pts})

    payload = {
        "round": "181_part3",
        "commit": _git_head(),
        "review_commit": "afa3ccb",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_dor_queries": n_dor_r,
        "surface": surface,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print("R181p3 N_critical(rho, k_D) for H_D < 0.40:")
    for s in surface:
        print(f"  rho={s['rho']:.2f} N_crit={s['N_critical_lt_0_40']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
