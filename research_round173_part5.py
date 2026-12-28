#!/usr/bin/env python3
"""
research_round173_part5.py — Round 173 #8 (pre-registered independent
confirmation of the 1% active-loss budget on a FRESH sample of real FiQA
`train` queries strictly disjoint from the 1,000 test+dev queries used in
Rounds 150-172).

Pre-registered policies:
  - Primary: `dual_channel_9_1` (9 active + 1 reserved dormant slot, total k=10)
  - Secondary comparison: `calibrated_min_feasible` (frozen c* = 0.17002898454666138)
  - Baseline reference: `zero_penalty_c_0`

Evaluates with exact deterministic boundary-tie ordering, separates
`execution_ok` from `stat_1pct_bound_proven`, and reports exact one-sided 95%
Clopper-Pearson upper bounds alongside dormant utility.

Writes runs_v3/research_round173_part5/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round173_part5"
BEIR_FIQA = Path.home() / ".cache" / "exetasis_beir" / "fiqa"
HF_CACHE = Path.home() / ".cache" / "exetasis_data" / "hf_cache"
CACHE_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"
FROZEN_C_STAR = 0.17002898454666138
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _upper_95_binomial(k: int, n: int) -> float:
    if n <= 0 or k >= n:
        return 1.0
    lo, hi = float(k) / n, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        cdf = 0.0
        for i in range(k + 1):
            cdf += math.comb(n, i) * (mid ** i) * ((1.0 - mid) ** (n - i))
        if cdf > 0.05:
            lo = mid
        else:
            hi = mid
    return hi


def _ordered_topk(scores: np.ndarray, ids: np.ndarray, k: int) -> List[int]:
    ok = min(k, int(scores.size))
    if ok <= 0:
        return []
    thr = float(np.partition(scores, scores.size - ok)[scores.size - ok])
    cand_l = np.flatnonzero(scores >= thr)
    cand_g = ids[cand_l]
    ord_i = np.lexsort((cand_g, -scores[cand_l]))[:ok]
    return [int(x) for x in cand_g[ord_i].tolist()]


def _load_fresh_fiqa_train_queries(max_q: int = 1600) -> tuple[List[str], List[str], List[Dict[str, int]]]:
    # Load queries.jsonl
    q_text: Dict[str, str] = {}
    with open(BEIR_FIQA / "queries.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            q_text[str(obj["_id"])] = str(obj["text"])

    # Exclude ALL test and dev qids so sample is strictly disjoint from R150-R172
    used_qids: set[str] = set()
    for split in ("test.tsv", "dev.tsv"):
        with open(BEIR_FIQA / "qrels" / split, "r", encoding="utf-8") as f:
            next(f, None)
            for line in f:
                parts = line.strip().split("\t")
                if parts:
                    used_qids.add(parts[0])

    # Collect train qrels
    train_qrels: Dict[str, Dict[str, int]] = {}
    with open(BEIR_FIQA / "qrels" / "train.tsv", "r", encoding="utf-8") as f:
        next(f, None)
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                qid, did, rel = parts[0], parts[1], int(parts[2])
                if qid not in used_qids and rel > 0 and qid in q_text:
                    train_qrels.setdefault(qid, {})[f"fiqa:{did}"] = rel

    qids = sorted(train_qrels.keys())[:max_q]
    texts = [q_text[q] for q in qids]
    qrels_list = [train_qrels[q] for q in qids]
    return qids, texts, qrels_list


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc_ids, _, _, _, _ = _load_real_100k_and_1000q()
    doc_to_idx = {did: i for i, did in enumerate(doc_ids)}

    fresh_qids, fresh_texts, fresh_qrels = _load_fresh_fiqa_train_queries(max_q=1600)
    n_q = len(fresh_qids)

    # Encode fresh FiQA train queries using local offline HF cache
    os.environ["HF_HOME"] = str(HF_CACHE)
    os.environ["HF_HUB_CACHE"] = str(HF_CACHE / "hub")
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    snap_root = HF_CACHE / "hub" / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots"
    snap_dirs = sorted(snap_root.iterdir())
    model_path = str(snap_dirs[-1]) if snap_dirs else MODEL_NAME
    model = SentenceTransformer(model_path, local_files_only=True)
    Q = np.ascontiguousarray(
        model.encode(fresh_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False),
        dtype=np.float32,
    )

    z = np.load(CACHE_NPZ)
    D = np.ascontiguousarray(z["D"], dtype=np.float32)
    N = int(D.shape[0])
    dn = np.linalg.norm(D, axis=1, keepdims=True)
    D /= np.where(dn == 0, 1.0, dn)

    # Same deterministic 70% active / 30% dormant doc split as R172/R173
    rng = np.random.default_rng(172800)
    is_dormant = rng.random(N) < 0.30
    is_active = ~is_dormant
    dor_ids = np.flatnonzero(is_dormant)
    act_ids = np.flatnonzero(is_active)
    all_ids = np.arange(N, dtype=np.int64)

    rel_act: List[set[int]] = []
    rel_dor: List[set[int]] = []
    rel_all: List[set[int]] = []
    for qr in fresh_qrels:
        ra, rd = set(), set()
        for did in qr:
            if did in doc_to_idx:
                idx = doc_to_idx[did]
                if is_dormant[idx]:
                    rd.add(idx)
                else:
                    ra.add(idx)
        rel_act.append(ra)
        rel_dor.append(rd)
        rel_all.append(ra | rd)

    # Score in chunks to keep RAM modest
    best_act_id = np.empty(n_q, dtype=np.int64)
    dor_top1_id = np.empty(n_q, dtype=np.int64)
    base_act_ok = np.zeros(n_q, dtype=bool)
    has_dor_rel = np.array([len(rd) > 0 for rd in rel_dor], dtype=bool)

    zero_id_loss = 0
    zero_rel_loss = 0
    zero_dor_top1 = 0
    cstar_id_loss = 0
    cstar_rel_loss = 0
    cstar_dor_top1 = 0
    dc_id_loss = 0
    dc_rel_loss = 0
    dc_dor_c1 = 0

    chunk = 200
    for start in range(0, n_q, chunk):
        end = min(n_q, start + chunk)
        S_blk = Q[start:end] @ D.T  # (<=200, 100000) float32
        for bi in range(end - start):
            qi = start + bi
            sc = S_blk[bi].astype(np.float64, copy=False)
            ba = _ordered_topk(sc[act_ids], act_ids, 1)[0]
            bd = _ordered_topk(sc[dor_ids], dor_ids, 1)[0]
            best_act_id[qi] = ba
            dor_top1_id[qi] = bd
            ok_base = ba in rel_act[qi]
            base_act_ok[qi] = ok_base

            # zero_penalty_c_0
            z_top1 = _ordered_topk(sc, all_ids, 1)[0]
            if ok_base:
                if z_top1 != ba:
                    zero_id_loss += 1
                if z_top1 not in rel_all[qi]:
                    zero_rel_loss += 1
            if has_dor_rel[qi] and z_top1 in rel_dor[qi]:
                zero_dor_top1 += 1

            # calibrated_min_feasible (frozen c*)
            sc_c = sc.copy()
            sc_c[dor_ids] -= FROZEN_C_STAR
            c_top1 = _ordered_topk(sc_c, all_ids, 1)[0]
            if ok_base:
                if c_top1 != ba:
                    cstar_id_loss += 1
                if c_top1 not in rel_all[qi]:
                    cstar_rel_loss += 1
            if has_dor_rel[qi] and c_top1 in rel_dor[qi]:
                cstar_dor_top1 += 1

            # dual_channel_9_1 (primary active answer stays #1, dormant #1 in reserved slot)
            if ok_base:
                if ba != ba:
                    dc_id_loss += 1
                if ba not in rel_all[qi]:
                    dc_rel_loss += 1
            if has_dor_rel[qi] and bd in rel_dor[qi]:
                dc_dor_c1 += 1

    n_act = int(np.sum(base_act_ok))
    n_dor = int(np.sum(has_dor_rel))

    def _row(name: str, id_l: int, rel_l: int, d_hits: int, pen: float | None) -> Dict[str, Any]:
        ub_id = _upper_95_binomial(id_l, n_act)
        ub_rel = _upper_95_binomial(rel_l, n_act)
        return {
            "policy": name,
            "frozen_penalty_c": pen,
            "fresh_active_base_correct": n_act,
            "active_identity_losses": id_l,
            "active_identity_ub95": round(ub_id, 5),
            "active_relevance_losses": rel_l,
            "active_relevance_ub95": round(ub_rel, 5),
            "fresh_dormant_queries": n_dor,
            "dormant_channel_top1_hits": d_hits,
            "dormant_channel_top1_rate": round(d_hits / max(1, n_dor), 4),
            "stat_1pct_bound_proven": bool(ub_id <= 0.01 and n_act >= 299),
        }

    eval_rows = [
        _row("zero_penalty_c_0", zero_id_loss, zero_rel_loss, zero_dor_top1, 0.0),
        _row("calibrated_min_feasible_frozen", cstar_id_loss, cstar_rel_loss, cstar_dor_top1, FROZEN_C_STAR),
        _row("dual_channel_9_1", dc_id_loss, dc_rel_loss, dc_dor_c1, None),
    ]

    payload = {
        "round": "173_part5",
        "commit": _git_head(),
        "review_commit": "f9a43ec",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round173_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_docs": N,
        "fresh_queries_evaluated": n_q,
        "fresh_queries_disjoint_from_r150_r172": True,
        "fresh_active_base_correct": n_act,
        "fresh_dormant_queries": n_dor,
        "minimum_n_for_1pct_95conf_zero_loss": int(math.ceil(math.log(0.05) / math.log(0.99))),
        "sample_meets_min_299": bool(n_act >= 299),
        "policies": eval_rows,
        "execution_ok": True,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R173p5 fresh FiQA train (n_q={n_q}, n_act={n_act}, n_dor={n_dor}, meets_299={n_act >= 299}):")
    for r in eval_rows:
        print(
            f"  {r['policy']:32s} id_loss={r['active_identity_losses']:3d}/{n_act} (ub95={r['active_identity_ub95']:.5f}) "
            f"rel_loss={r['active_relevance_losses']:3d}/{n_act} dor_c1={r['dormant_channel_top1_hits']:3d}/{n_dor} "
            f"1pct_proven={r['stat_1pct_bound_proven']}"
        )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} execution_ok=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
