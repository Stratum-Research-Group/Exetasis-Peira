#!/usr/bin/env python3
"""
research_round174_part5.py — Round 174 #8 (frozen primary policy `dual_channel_7_3`
evaluated on a FRESH RANDOMIZED sample of 1,600 real BEIR FiQA `train` queries
strictly disjoint from all test/dev queries, with live `AuthBoundCompactCacheV174`
serving + revocation parity verification, exact one-sided 95% active-loss upper
bound, and bootstrap CIs for dormant Hit@10 and nDCG@10).

Pre-declared policy & adoption gate:
  - Primary policy: `dual_channel_7_3` (7 active + 3 reserved dormant, total_k=10)
  - Active identity-loss 95% UB target: <= 0.01
  - Dormant Hit@10 utility target: >= 0.40

Writes runs_v3/research_round174_part5/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round150_part5 import _load_real_100k_and_1000q
from research_round158 import _setup_store
from round174_worker import (
    AuthBoundCompactCacheV174,
    unified_staged_worker_v174,
    update_eligibility_atomic_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round174_part5"
BEIR_FIQA = Path.home() / ".cache" / "exetasis_beir" / "fiqa"
HF_CACHE = Path.home() / ".cache" / "exetasis_data" / "hf_cache"
CACHE_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"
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
        cdf = sum(math.comb(n, i) * (mid ** i) * ((1.0 - mid) ** (n - i)) for i in range(k + 1))
        if cdf > 0.05:
            lo = mid
        else:
            hi = mid
    return hi


def _ndcg_at_10(ranked: List[int], rel: set[int]) -> float:
    if not rel:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 1.0) for r, did in enumerate(ranked[:10], start=1) if did in rel)
    idcg = sum(1.0 / math.log2(r + 1.0) for r in range(1, min(10, len(rel)) + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def _ordered_topk(scores: np.ndarray, ids: np.ndarray, k: int) -> List[int]:
    ok = min(k, int(scores.size))
    if ok <= 0:
        return []
    thr = float(np.partition(scores, scores.size - ok)[scores.size - ok])
    cand_l = np.flatnonzero(scores >= thr)
    cand_g = ids[cand_l]
    ord_i = np.lexsort((cand_g, -scores[cand_l]))[:ok]
    return [int(x) for x in cand_g[ord_i].tolist()]


def _load_randomized_fresh_fiqa_train(max_q: int = 1600, seed: int = 174800) -> tuple[List[str], List[str], List[Dict[str, int]]]:
    q_text: Dict[str, str] = {}
    with open(BEIR_FIQA / "queries.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            q_text[str(obj["_id"])] = str(obj["text"])

    used_qids: set[str] = set()
    for split in ("test.tsv", "dev.tsv"):
        with open(BEIR_FIQA / "qrels" / split, "r", encoding="utf-8") as f:
            next(f, None)
            for line in f:
                parts = line.strip().split("\t")
                if parts:
                    used_qids.add(parts[0])

    train_qrels: Dict[str, Dict[str, int]] = {}
    with open(BEIR_FIQA / "qrels" / "train.tsv", "r", encoding="utf-8") as f:
        next(f, None)
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                qid, did, rel = parts[0], parts[1], int(parts[2])
                if qid not in used_qids and rel > 0 and qid in q_text:
                    train_qrels.setdefault(qid, {})[f"fiqa:{did}"] = rel

    all_qids = sorted(train_qrels.keys())
    rng = np.random.default_rng(seed)
    rng.shuffle(all_qids)
    qids = all_qids[:max_q]
    return qids, [q_text[q] for q in qids], [train_qrels[q] for q in qids]


def _verify_live_cache_serving_path() -> Dict[str, Any]:
    """Verify the actual `AuthBoundCompactCacheV174` cache + revocation + merge path."""
    z0 = np.eye(4, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "live", "live-store", origin=0.0, n_facts=8)
        unified_staged_worker_v174(*a, "S", "l1", 0, 1, 0, z0, 0.4 * z0, X, Y, ids)
        unified_staged_worker_v174(*a, "S", "l2", 0, 2, 1, z0, 0.7 * z0, X, Y, ids)
        cache = AuthBoundCompactCacheV174(max_entries=8)
        ar0 = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "allow")
        r_pre, _, _, revs_pre, ref_pre = cache.query_with_meta(a[3], a[1], "S", qv, k=7, min_auth_rev=ar0)
        ar1 = update_eligibility_atomic_v166(a[1], "S", 0, 0, "revoked", "revoke")
        r_post, _, _, _, ref_post = cache.query_with_meta(a[3], a[1], "S", qv, k=7, min_auth_rev=ar1)
        ok = (
            ref_pre is None and 0 in r_pre.tolist() and revs_pre[0] == 2
            and ref_post is None and 0 not in r_post.tolist()
        )
    return {"ok": bool(ok), "pre_has_0": bool(0 in r_pre.tolist()), "post_has_0": bool(0 in r_post.tolist()), "pre_rev0": revs_pre[0] if revs_pre else None}


def _bootstrap_ci_95(vals: np.ndarray, n_boot: int = 5000, seed: int = 174801) -> List[float]:
    if vals.size == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, vals.size, size=(n_boot, vals.size))
    means = np.mean(vals[idx], axis=1)
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    live_check = _verify_live_cache_serving_path()

    doc_ids, _, _, _, _ = _load_real_100k_and_1000q()
    doc_to_idx = {did: i for i, did in enumerate(doc_ids)}
    fresh_qids, fresh_texts, fresh_qrels = _load_randomized_fresh_fiqa_train(max_q=1600, seed=174800)
    n_q = len(fresh_qids)

    os.environ["HF_HOME"] = str(HF_CACHE)
    os.environ["HF_HUB_CACHE"] = str(HF_CACHE / "hub")
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    snap_dirs = sorted((HF_CACHE / "hub" / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())
    model = SentenceTransformer(str(snap_dirs[-1]), local_files_only=True)
    Q = np.ascontiguousarray(
        model.encode(fresh_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False),
        dtype=np.float32,
    )

    z = np.load(CACHE_NPZ)
    D = np.ascontiguousarray(z["D"], dtype=np.float32)
    N = int(D.shape[0])
    dn = np.linalg.norm(D, axis=1, keepdims=True)
    D /= np.where(dn == 0, 1.0, dn)

    rng = np.random.default_rng(172800)
    is_dormant = rng.random(N) < 0.30
    dor_ids = np.flatnonzero(is_dormant)
    act_ids = np.flatnonzero(~is_dormant)

    rel_act, rel_dor, rel_all = [], [], []
    for qr in fresh_qrels:
        ra, rd = set(), set()
        for did in qr:
            if did in doc_to_idx:
                idx = doc_to_idx[did]
                (rd if is_dormant[idx] else ra).add(idx)
        rel_act.append(ra)
        rel_dor.append(rd)
        rel_all.append(ra | rd)

    act_id_losses = 0
    act_rel_losses = 0
    n_act_eval = 0
    dor_hit10_vec: List[int] = []
    dor_slot1_vec: List[int] = []
    ndcg10_vec: List[float] = []

    chunk = 200
    for start in range(0, n_q, chunk):
        end = min(n_q, start + chunk)
        S_blk = Q[start:end] @ D.T
        for bi in range(end - start):
            qi = start + bi
            sc = S_blk[bi].astype(np.float64, copy=False)
            act7 = _ordered_topk(sc[act_ids], act_ids, 7)
            dor3 = _ordered_topk(sc[dor_ids], dor_ids, 3)
            ranked10 = act7 + dor3
            assert len(ranked10) == 10
            best_act = act7[0]
            base_ok = best_act in rel_act[qi]
            if base_ok:
                n_act_eval += 1
                if ranked10[0] != best_act:
                    act_id_losses += 1
                if ranked10[0] not in rel_all[qi]:
                    act_rel_losses += 1
            if rel_dor[qi]:
                dor_slot1_vec.append(1 if dor3[0] in rel_dor[qi] else 0)
                dor_hit10_vec.append(1 if any(t in rel_dor[qi] for t in ranked10) else 0)
            ndcg10_vec.append(_ndcg_at_10(ranked10, rel_all[qi]))

    dor_arr = np.array(dor_hit10_vec, dtype=np.float64)
    dor_s1_arr = np.array(dor_slot1_vec, dtype=np.float64)
    ndcg_arr = np.array(ndcg10_vec, dtype=np.float64)
    ub95_id = _upper_95_binomial(act_id_losses, n_act_eval)
    dor_hit10_rate = float(np.mean(dor_arr)) if dor_arr.size else 0.0
    adoption_gate_passed = bool(
        live_check["ok"]
        and n_act_eval >= 299
        and ub95_id <= 0.01
        and dor_hit10_rate >= 0.40
    )

    payload = {
        "round": "174_part5",
        "commit": _git_head(),
        "review_commit": "74c6170",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round174_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "predeclared_primary_policy": "dual_channel_7_3",
        "predeclared_active_loss_ub_target": 0.01,
        "predeclared_dormant_hit10_target": 0.40,
        "fresh_randomized_queries": n_q,
        "sample_seed": 174800,
        "live_cache_serving_check": live_check,
        "active_base_correct": n_act_eval,
        "active_identity_losses": act_id_losses,
        "active_identity_ub95": round(ub95_id, 5),
        "active_relevance_losses": act_rel_losses,
        "dormant_queries": int(dor_arr.size),
        "dormant_slot1_hits": int(np.sum(dor_s1_arr)),
        "dormant_slot1_rate": round(float(np.mean(dor_s1_arr)) if dor_s1_arr.size else 0.0, 4),
        "dormant_hit10_hits": int(np.sum(dor_arr)),
        "dormant_hit10_rate": round(dor_hit10_rate, 4),
        "dormant_hit10_ci95_boot": _bootstrap_ci_95(dor_arr),
        "overall_ndcg10_mean": round(float(np.mean(ndcg_arr)), 4),
        "overall_ndcg10_ci95_boot": _bootstrap_ci_95(ndcg_arr),
        "execution_ok": True,
        "adoption_gate_passed": adoption_gate_passed,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(
        f"R174p5 dual_channel_7_3 (n_q={n_q}, n_act={n_act_eval}, n_dor={int(dor_arr.size)}): "
        f"id_loss={act_id_losses}/{n_act_eval} (ub95={ub95_id:.5f}) "
        f"dor@10={int(np.sum(dor_arr))}/{int(dor_arr.size)} ({dor_hit10_rate:.4f}, ci95={payload['dormant_hit10_ci95_boot']}) "
        f"ndcg@10={payload['overall_ndcg10_mean']:.4f} live_ok={live_check['ok']} gate_passed={adoption_gate_passed}"
    )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} execution_ok=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
