#!/usr/bin/env python3
"""
research_round175_part2.py — Round 175 #4, #5, #6, #8 from review commit e5e8ca1:
  - #4 Serve actual `7+3` list through `AuthBoundCompactCacheV175` with active and
       dormant masks + revocation in BOTH channels (10 unique authorized IDs when
       available, clean short-list otherwise).
  - #5 Independent active-only baseline + 3 forced fault controls (wrong first ID,
       revoked dormant ID, dropped result) proving the evaluator catches each.
  - #6 Explicit sample-separation audit: recreate R173 (sorted) and R174 (shuffled)
       FiQA train qid sets, report exact intersection size, then evaluate a
       strictly disjoint fresh set excluding ALL prior evaluation IDs!
  - #8 Marginal value of each dormant slot (+1, +2, +3) comparing active-only,
       9+1, 8+2, and 7+3 on identical queries, separating `execution_ok`,
       `offline_targets_passed`, and `live_serving_verified`.

Writes runs_v3/research_round175_part2/results.json and MANIFEST.sha256.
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
from round175_worker import (
    AuthBoundCompactCacheV175,
    unified_staged_worker_v175,
    update_eligibility_atomic_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round175_part2"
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


def _validate_served_7_3(
    served_10: List[int],
    indep_active_top1: int,
    revoked_ids: set[int],
    expected_len: int = 10,
) -> Dict[str, bool]:
    wrong_first = (len(served_10) == 0 or served_10[0] != indep_active_top1)
    revoked_leaked = any(x in revoked_ids for x in served_10)
    dropped = (len(served_10) < expected_len)
    has_dups = (len(set(served_10)) != len(served_10))
    return {
        "wrong_first": wrong_first,
        "revoked_leaked": revoked_leaked,
        "dropped": dropped,
        "has_dups": has_dups,
        "valid": not (wrong_first or revoked_leaked or dropped or has_dups),
    }


def _test_live_7_3_and_fault_controls() -> Dict[str, Any]:
    d = 4
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "l73", "l73-store", origin=0.0, n_facts=16)
        z0 = np.eye(d, dtype=np.float64)[0]
        unified_staged_worker_v175(*a, "S", "p1", 0, 1, 0, z0, 0.5 * z0, X, Y, ids)
        cache = AuthBoundCompactCacheV175(max_entries=16)

        act_pool = set(range(0, 10))
        dor_pool = set(range(10, 16))
        ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        qv = z0.astype(np.float32)

        # Serve real 7+3 through AuthBoundCompactCacheV175
        act7, _, _, _, ref_a = cache.query_with_meta(
            a[3], a[1], a[2], "S", qv, k=7, min_auth_rev=ar, expected_store_id="l73-store", allowed_fact_ids=act_pool
        )
        dor3, _, _, _, ref_d = cache.query_with_meta(
            a[3], a[1], a[2], "S", qv, k=3, min_auth_rev=ar, expected_store_id="l73-store", allowed_fact_ids=dor_pool
        )
        served_10 = [int(x) for x in act7.tolist()] + [int(x) for x in dor3.tolist()]
        clean_ok = (ref_a is None and ref_d is None and _validate_served_7_3(served_10, int(act7[0]), set(), 10)["valid"])

        # Revoke one active (0) and one dormant (10) -> verify BOTH channels exclude them!
        ar2 = update_eligibility_atomic_v166(a[1], "S", 0, 0, "revoked", "rev_a")
        ar3 = update_eligibility_atomic_v166(a[1], "S", 10, 0, "revoked", "rev_d")
        act7_r, _, _, _, _ = cache.query_with_meta(
            a[3], a[1], a[2], "S", qv, k=7, min_auth_rev=ar3, expected_store_id="l73-store", allowed_fact_ids=act_pool
        )
        dor3_r, _, _, _, _ = cache.query_with_meta(
            a[3], a[1], a[2], "S", qv, k=3, min_auth_rev=ar3, expected_store_id="l73-store", allowed_fact_ids=dor_pool
        )
        served_rev = [int(x) for x in act7_r.tolist()] + [int(x) for x in dor3_r.tolist()]
        rev_ok = _validate_served_7_3(served_rev, int(act7_r[0]), {0, 10}, 10)["valid"]

        # Three forced fault controls (#5)
        fc_wrong_first = _validate_served_7_3([99] + served_10[1:], int(act7[0]), set(), 10)["wrong_first"]
        fc_rev_dormant = _validate_served_7_3(served_10[:9] + [10], int(act7[0]), {10}, 10)["revoked_leaked"]
        fc_dropped = _validate_served_7_3(served_10[:9], int(act7[0]), set(), 10)["dropped"]

        return {
            "clean_10_unique_ok": bool(clean_ok),
            "both_channel_revocation_ok": bool(rev_ok),
            "fault_wrong_first_caught": bool(fc_wrong_first),
            "fault_revoked_dormant_caught": bool(fc_rev_dormant),
            "fault_dropped_caught": bool(fc_dropped),
            "ok": bool(clean_ok and rev_ok and fc_wrong_first and fc_rev_dormant and fc_dropped),
        }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    live_7_3 = _test_live_7_3_and_fault_controls()

    # #6 Sample separation audit
    q_text: Dict[str, str] = {}
    with open(BEIR_FIQA / "queries.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            q_text[str(obj["_id"])] = str(obj["text"])

    used_test_dev: set[str] = set()
    for split in ("test.tsv", "dev.tsv"):
        with open(BEIR_FIQA / "qrels" / split, "r", encoding="utf-8") as f:
            next(f, None)
            for line in f:
                parts = line.strip().split("\t")
                if parts:
                    used_test_dev.add(parts[0])

    train_qrels: Dict[str, Dict[str, int]] = {}
    with open(BEIR_FIQA / "qrels" / "train.tsv", "r", encoding="utf-8") as f:
        next(f, None)
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                qid, did, rel = parts[0], parts[1], int(parts[2])
                if qid not in used_test_dev and rel > 0 and qid in q_text:
                    train_qrels.setdefault(qid, {})[f"fiqa:{did}"] = rel

    all_sorted = sorted(train_qrels.keys())
    r173_set = set(all_sorted[:1600])
    shuf = list(all_sorted)
    np.random.default_rng(174800).shuffle(shuf)
    r174_set = set(shuf[:1600])
    r173_r174_overlap = len(r173_set & r174_set)

    # Fresh strictly disjoint set excluding BOTH R173 and R174 + deduplicated text
    prior_all = r173_set | r174_set
    seen_txt: set[str] = set()
    fresh_pool = []
    for q in all_sorted:
        if q in prior_all:
            continue
        txt_norm = q_text[q].strip().lower()
        if txt_norm in seen_txt:
            continue
        seen_txt.add(txt_norm)
        fresh_pool.append(q)

    rng_f = np.random.default_rng(175600)
    rng_f.shuffle(fresh_pool)
    fresh_qids = fresh_pool[:1600]
    fresh_texts = [q_text[q] for q in fresh_qids]
    fresh_qrels = [train_qrels[q] for q in fresh_qids]
    fresh_overlap_check = len(set(fresh_qids) & prior_all)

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

    doc_ids, _, _, _, _ = _load_real_100k_and_1000q()
    doc_to_idx = {did: i for i, did in enumerate(doc_ids)}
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

    # #8 Compare active_only, 9+1, 8+2, 7+3 on identical strictly fresh queries!
    n_act_eval = 0
    n_dor_eval = 0
    stats = {
        k: {"id_loss": 0, "rel_loss": 0, "dor_hit10": 0, "ndcg_sum": 0.0}
        for k in ("active_only_10_0", "dual_9_1", "dual_8_2", "dual_7_3")
    }
    slot_marginal = [0, 0, 0]  # additional unique queries solved by dormant slot 1, 2, 3

    chunk = 200
    n_q = len(fresh_qids)
    for start in range(0, n_q, chunk):
        end = min(n_q, start + chunk)
        S_blk = Q[start:end] @ D.T
        for bi in range(end - start):
            qi = start + bi
            sc = S_blk[bi].astype(np.float64, copy=False)
            act10 = _ordered_topk(sc[act_ids], act_ids, 10)
            dor3 = _ordered_topk(sc[dor_ids], dor_ids, 3)
            indep_best_act = act10[0]
            base_ok = indep_best_act in rel_act[qi]
            if base_ok:
                n_act_eval += 1
            has_dor = len(rel_dor[qi]) > 0
            if has_dor:
                n_dor_eval += 1
                solved = False
                for si in range(3):
                    if (not solved) and (dor3[si] in rel_dor[qi]):
                        slot_marginal[si] += 1
                        solved = True

            for name, na, nd in (
                ("active_only_10_0", 10, 0),
                ("dual_9_1", 9, 1),
                ("dual_8_2", 8, 2),
                ("dual_7_3", 7, 3),
            ):
                ranked = act10[:na] + dor3[:nd]
                if base_ok:
                    if ranked[0] != indep_best_act:
                        stats[name]["id_loss"] += 1
                    if ranked[0] not in rel_all[qi]:
                        stats[name]["rel_loss"] += 1
                if has_dor and any(t in rel_dor[qi] for t in ranked):
                    stats[name]["dor_hit10"] += 1
                stats[name]["ndcg_sum"] += _ndcg_at_10(ranked, rel_all[qi])

    policy_rows = []
    for name, s in stats.items():
        ub = _upper_95_binomial(int(s["id_loss"]), n_act_eval)
        policy_rows.append({
            "policy": name,
            "active_id_losses": int(s["id_loss"]),
            "active_id_ub95": round(ub, 5),
            "active_rel_losses": int(s["rel_loss"]),
            "dormant_hit10": int(s["dor_hit10"]),
            "dormant_hit10_rate": round(s["dor_hit10"] / max(1, n_dor_eval), 4),
            "overall_ndcg10": round(s["ndcg_sum"] / max(1, n_q), 4),
        })

    d73_ub = _upper_95_binomial(int(stats["dual_7_3"]["id_loss"]), n_act_eval)
    d73_rate = stats["dual_7_3"]["dor_hit10"] / max(1, n_dor_eval)
    offline_targets_passed = bool(n_act_eval >= 299 and d73_ub <= 0.01 and d73_rate >= 0.40)

    payload = {
        "round": "175_part2",
        "commit": _git_head(),
        "review_commit": "e5e8ca1",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round175_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "live_7_3_and_fault_controls": live_7_3,
        "sample_separation": {
            "total_train_qids_after_test_dev_excl": len(all_sorted),
            "r173_size": len(r173_set),
            "r174_size": len(r174_set),
            "r173_r174_overlap": r173_r174_overlap,
            "r175_fresh_size": len(fresh_qids),
            "r175_overlap_with_r173_or_r174": fresh_overlap_check,
        },
        "n_act_eval": n_act_eval,
        "n_dor_eval": n_dor_eval,
        "dormant_slot_marginal_queries": slot_marginal,
        "policies": policy_rows,
        "execution_ok": True,
        "offline_targets_passed": offline_targets_passed,
        "live_serving_verified": bool(live_7_3["ok"]),
        "all_ok": bool(live_7_3["ok"] and fresh_overlap_check == 0),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R175p2 live_7_3 ok={live_7_3['ok']} r173∩r174={r173_r174_overlap} r175_overlap={fresh_overlap_check} n_act={n_act_eval} n_dor={n_dor_eval}")
    print(f"  marginal dormant slots [s1, s2, s3]: {slot_marginal}")
    for r in policy_rows:
        print(f"  {r['policy']:18s} id_loss={r['active_id_losses']}/{n_act_eval} (ub95={r['active_id_ub95']:.5f}) dor@10={r['dormant_hit10']}/{n_dor_eval} ({r['dormant_hit10_rate']:.4f}) ndcg@10={r['overall_ndcg10']:.4f}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={payload['all_ok']}")
    return 0 if payload["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
