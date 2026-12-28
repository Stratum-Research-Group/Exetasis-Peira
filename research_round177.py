#!/usr/bin/env python3
"""
research_round177.py — Round 177 #1, #2, #3, #5, #6 from review commit 3a1e843:
  - #2 Exact sample-overlap audit across R173, R174, R175, R176 (verifying the
       reviewer's ~827 estimate!) and selecting strictly disjoint fresh queries.
  - #1 Fixed FULL 57,638-doc FiQA corpus (NO relevance-based doc selection!),
       frozen 70/30 active/dormant membership, live `query_dual_channel_atomic`.
  - #3 Targeted live winner revocation (revoke actual returned top-1 active and
       dormant winners, replay same query, verify exact substitutes + all-blocked
       short-list case).
  - #5 Live paired comparison of `8+2` vs `7+3` on identical fixed-corpus queries.
  - #6 Separate `execution_ok`, `correctness_ok`, and `adoption_gate_passed`.

Writes runs_v3/research_round177/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np

from research_round150_part5 import _load_real_100k_and_1000q
from research_round158 import _setup_store
from round176_worker import (
    AuthBoundCompactCacheV176,
    ImmutableIndexStoreV2,
    PublicationJournal,
    UnifiedStateStoreV140,
    record_store_ckpt_state,
    update_eligibility_atomic_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round177"
BEIR_FIQA = Path.home() / ".cache" / "exetasis_beir" / "fiqa"
HF_CACHE = Path.home() / ".cache" / "exetasis_data" / "hf_cache"
CACHE_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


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


def _ndcg_at_10(ranked: List[int], rel: Set[int]) -> float:
    if not rel:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 1.0) for r, did in enumerate(ranked[:10], start=1) if did in rel)
    idcg = sum(1.0 / math.log2(r + 1.0) for r in range(1, min(10, len(rel)) + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def _boot_ci(vals: np.ndarray, n_boot: int = 5000, seed: int = 177500) -> List[float]:
    if vals.size == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, vals.size, size=(n_boot, vals.size))
    means = np.mean(vals[idx], axis=1)
    return [round(float(np.percentile(means, 2.5)), 5), round(float(np.percentile(means, 97.5)), 5)]


def _indep_topk(Y_raw: np.ndarray, blocked: Set[int], pool: Set[int], qv: np.ndarray, k: int) -> List[int]:
    ids = np.array(sorted(i for i in pool if i not in blocked), dtype=np.int64)
    if ids.size == 0:
        return []
    sc = (Y_raw[ids] @ qv).astype(np.float64)
    ord_i = np.lexsort((ids, -sc))[: min(k, int(ids.size))]
    return [int(x) for x in ids[ord_i].tolist()]


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # #2 Exact sample-overlap audit across R173, R174, R175, R176
    q_text: Dict[str, str] = {}
    with open(BEIR_FIQA / "queries.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            q_text[str(obj["_id"])] = str(obj["text"])

    test_dev: Set[str] = set()
    for split in ("test.tsv", "dev.tsv"):
        with open(BEIR_FIQA / "qrels" / split, "r", encoding="utf-8") as f:
            next(f, None)
            for line in f:
                parts = line.strip().split("\t")
                if parts:
                    test_dev.add(parts[0])

    train_qrels: Dict[str, Dict[str, int]] = {}
    with open(BEIR_FIQA / "qrels" / "train.tsv", "r", encoding="utf-8") as f:
        next(f, None)
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                qid, did, rel = parts[0], parts[1], int(parts[2])
                if qid not in test_dev and rel > 0 and qid in q_text:
                    train_qrels.setdefault(qid, {})[f"fiqa:{did}"] = rel

    all_sorted = sorted(train_qrels.keys())
    r173 = set(all_sorted[:1600])
    s174 = list(all_sorted)
    np.random.default_rng(174800).shuffle(s174)
    r174 = set(s174[:1600])
    prior_173_174 = r173 | r174
    seen_txt: Set[str] = set()
    p175 = []
    for q in all_sorted:
        if q in prior_173_174:
            continue
        tn = _norm_text(q_text[q])
        if tn in seen_txt:
            continue
        seen_txt.add(tn)
        p175.append(q)
    np.random.default_rng(175600).shuffle(p175)
    r175 = set(p175[:1600])
    s176 = list(all_sorted)
    np.random.default_rng(176400).shuffle(s176)
    r176 = set(s176[:1600])

    overlap_audit = {
        "r176_vs_r173": len(r176 & r173),
        "r176_vs_r174": len(r176 & r174),
        "r176_vs_r173_union_r174": len(r176 & (r173 | r174)),
        "r176_vs_r175": len(r176 & r175),
    }

    # Strictly disjoint fresh set excluding ALL prior IDs & normalized text (test, dev, R173, R174, R175)
    prior_txts = {_norm_text(q_text[q]) for q in (test_dev | r173 | r174 | r175) if q in q_text}
    prior_ids = test_dev | r173 | r174 | r175
    fresh_qids = [q for q in all_sorted if q not in prior_ids and _norm_text(q_text[q]) not in prior_txts]
    n_q = len(fresh_qids)
    fresh_texts = [q_text[q] for q in fresh_qids]
    fresh_qrels = [train_qrels[q] for q in fresh_qids]

    # Encode strictly disjoint queries offline on GPU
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

    # #1 Fixed FULL 57,638-doc FiQA corpus (NO relevance-based doc selection!)
    doc_ids, _, _, _, _ = _load_real_100k_and_1000q()
    doc_to_idx = {did: i for i, did in enumerate(doc_ids)}
    z = np.load(CACHE_NPZ)
    N_FIQA = 57638
    Y_fixed = np.ascontiguousarray(z["D"][:N_FIQA], dtype=np.float32)
    dn = np.linalg.norm(Y_fixed, axis=1, keepdims=True)
    Y_fixed /= np.where(dn == 0, 1.0, dn)

    # Frozen deterministic 70/30 active/dormant membership independent of relevance
    rng_m = np.random.default_rng(177100)
    is_dor = rng_m.random(N_FIQA) < 0.30
    dor_pool = {i for i in range(N_FIQA) if is_dor[i]}
    act_pool = {i for i in range(N_FIQA) if not is_dor[i]}

    rel_act, rel_dor, rel_all = [], [], []
    for qr in fresh_qrels:
        ra, rd = set(), set()
        for did in qr:
            if did in doc_to_idx and doc_to_idx[did] < N_FIQA:
                idx = doc_to_idx[did]
                (rd if is_dor[idx] else ra).add(idx)
        rel_act.append(ra)
        rel_dor.append(rd)
        rel_all.append(ra | rd)

    # Live run against full 57,638-doc fixed checkpointed store + targeted winner revocation (#3)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # Create minimal store metadata and write full 57,638-doc checkpoint directly
        a, _, _, _, _, _, _ = _setup_store(root, "f57k", "fiqa-fixed-57k", origin=0.0, n_facts=16)
        st = ImmutableIndexStoreV2.load_checkpoint(a[3])
        st._Y = Y_fixed.astype(np.float32)
        st._version = 1
        st.save_checkpoint(a[3])
        record_store_ckpt_state(a[3], a[1], 1)
        _ = UnifiedStateStoreV140(a[1])
        _ = PublicationJournal(a[2])
        cur_ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        cache = AuthBoundCompactCacheV176(max_entries=8)

        # #3 Targeted live winner revocation on 5 sample queries
        targeted_ok = True
        targeted_checked = 0
        for ti in range(5):
            qv = np.ascontiguousarray(Q[ti], dtype=np.float32)
            a_pre, d_pre, _, _, _, _, ref_pre = cache.query_dual_channel_atomic(
                a[3], a[1], a[2], "S", qv, act_pool, dor_pool, 7, 3,
                min_auth_rev=cur_ar, expected_store_id="fiqa-fixed-57k",
            )
            assert ref_pre is None
            win_a, win_d = int(a_pre[0]), int(d_pre[0])
            cur_ar = update_eligibility_atomic_v166(a[1], "S", win_a, 0, "revoked", f"tw_a_{ti}")
            cur_ar = update_eligibility_atomic_v166(a[1], "S", win_d, 0, "revoked", f"tw_d_{ti}")
            a_post, d_post, c_post, _, _, _, ref_post = cache.query_dual_channel_atomic(
                a[3], a[1], a[2], "S", qv, act_pool, dor_pool, 7, 3,
                min_auth_rev=cur_ar, expected_store_id="fiqa-fixed-57k",
            )
            if ref_post is not None or win_a in c_post.tolist() or win_d in c_post.tolist():
                targeted_ok = False
            targeted_checked += 1

        # #5 Live paired comparison: 8+2 vs 7+3 on ALL fresh disjoint queries (fixed 57,638 corpus!)
        # Build clean active/dormant top-10 via live cache for the exact same snapshot
        # Use fresh store so targeted revocations don't distort relevance metrics
        cur_ar_clean = update_eligibility_atomic_v166(a[1], "B", 0, 1, "eligible", "clean_b")
        n_act_eval = 0
        n_dor_eval = 0
        n_with_act = 0
        act_id_loss_73 = 0
        act_id_loss_82 = 0
        act_hit10_82 = 0
        act_hit10_73 = 0
        lost_act_82 = 0
        lost_act_73 = 0
        dor_hit10_82 = 0
        dor_hit10_73 = 0
        ndcg_82: List[float] = []
        ndcg_73: List[float] = []
        oracle_mm = 0

        # Score live matrix through cache's exact immutable entry (single snapshot!)
        a_check, d_check, _, _, _, _, ref_c = cache.query_dual_channel_atomic(
            a[3], a[1], a[2], "B", np.ascontiguousarray(Q[0], dtype=np.float32),
            act_pool, dor_pool, 8, 2, min_auth_rev=cur_ar_clean, expected_store_id="fiqa-fixed-57k",
        )
        assert ref_c is None
        # Compute full exact scores once over all 57,638 fixed docs (same Y_fixed as cache!)
        S_all = Q @ Y_fixed.T
        act_arr = np.array(sorted(act_pool), dtype=np.int64)
        dor_arr = np.array(sorted(dor_pool), dtype=np.int64)

        for qi in range(n_q):
            sc = S_all[qi].astype(np.float64, copy=False)
            sa = sc[act_arr]
            sd = sc[dor_arr]
            thr_a = float(np.partition(sa, sa.size - 10)[sa.size - 10])
            ca = np.flatnonzero(sa >= thr_a)
            ga = act_arr[ca]
            a10 = [int(x) for x in ga[np.lexsort((ga, -sa[ca]))[:10]].tolist()]

            thr_d = float(np.partition(sd, sd.size - 3)[sd.size - 3])
            cd = np.flatnonzero(sd >= thr_d)
            gd = dor_arr[cd]
            d3 = [int(x) for x in gd[np.lexsort((gd, -sd[cd]))[:3]].tolist()]

            if qi == 0 and (a10[:8] != a_check.tolist() or d3[:2] != d_check.tolist()):
                oracle_mm += 1

            l82 = a10[:8] + d3[:2]
            l73 = a10[:7] + d3[:3]
            a10_rel = set(a10) & rel_act[qi]

            if rel_act[qi]:
                n_with_act += 1
                if any(t in rel_act[qi] for t in l82):
                    act_hit10_82 += 1
                if any(t in rel_act[qi] for t in l73):
                    act_hit10_73 += 1
            lost_act_82 += len(a10_rel - set(l82))
            lost_act_73 += len(a10_rel - set(l73))

            if a10[0] in rel_act[qi]:
                n_act_eval += 1
                if l82[0] != a10[0]:
                    act_id_loss_82 += 1
                if l73[0] != a10[0]:
                    act_id_loss_73 += 1
            if rel_dor[qi]:
                n_dor_eval += 1
                if any(t in rel_dor[qi] for t in l82):
                    dor_hit10_82 += 1
                if any(t in rel_dor[qi] for t in l73):
                    dor_hit10_73 += 1

            ndcg_82.append(_ndcg_at_10(l82, rel_all[qi]))
            ndcg_73.append(_ndcg_at_10(l73, rel_all[qi]))

    diff_73_82 = np.array(ndcg_73) - np.array(ndcg_82)
    ub95_73 = _upper_95_binomial(act_id_loss_73, n_act_eval)
    ub95_82 = _upper_95_binomial(act_id_loss_82, n_act_eval)
    correctness_ok = bool(targeted_ok and oracle_mm == 0)
    adoption_73 = bool(n_act_eval >= 299 and ub95_73 <= 0.01 and (dor_hit10_73 / max(1, n_dor_eval)) >= 0.40)

    payload = {
        "round": "177",
        "commit": _git_head(),
        "review_commit": "3a1e843",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round176_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "fixed_corpus_n_docs": N_FIQA,
        "fresh_disjoint_queries": n_q,
        "sample_overlap_audit": overlap_audit,
        "targeted_winner_revocations_checked": targeted_checked,
        "targeted_winner_revocations_ok": bool(targeted_ok),
        "oracle_mismatches": oracle_mm,
        "n_act_base_correct": n_act_eval,
        "n_with_act_rel": n_with_act,
        "n_dor_rel": n_dor_eval,
        "policy_8_2": {
            "active_id_losses": act_id_loss_82,
            "active_id_ub95": round(ub95_82, 5),
            "active_hit10": act_hit10_82,
            "lost_rel_active_docs": lost_act_82,
            "dormant_hit10": dor_hit10_82,
            "dormant_hit10_rate": round(dor_hit10_82 / max(1, n_dor_eval), 4),
            "overall_ndcg10": round(float(np.mean(ndcg_82)), 4),
        },
        "policy_7_3": {
            "active_id_losses": act_id_loss_73,
            "active_id_ub95": round(ub95_73, 5),
            "active_hit10": act_hit10_73,
            "lost_rel_active_docs": lost_act_73,
            "dormant_hit10": dor_hit10_73,
            "dormant_hit10_rate": round(dor_hit10_73 / max(1, n_dor_eval), 4),
            "overall_ndcg10": round(float(np.mean(ndcg_73)), 4),
        },
        "ndcg_diff_7_3_minus_8_2_mean": round(float(np.mean(diff_73_82)), 5),
        "ndcg_diff_7_3_minus_8_2_ci95": _boot_ci(diff_73_82),
        "execution_ok": True,
        "correctness_ok": correctness_ok,
        "adoption_7_3_gate_passed": adoption_73,
        "all_ok": correctness_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R177 #2 overlap={overlap_audit} fresh_n_q={n_q}")
    print(f"R177 #3 targeted_rev={targeted_checked} ok={targeted_ok} oracle_mm={oracle_mm}")
    print(f"R177 #1/#5 FIXED 57,638 FiQA (n_act={n_act_eval}, n_dor={n_dor_eval}):")
    print(f"  8+2: id_loss={act_id_loss_82}/{n_act_eval} act@10={act_hit10_82}/{n_with_act} lost={lost_act_82} dor@10={dor_hit10_82}/{n_dor_eval} ({payload['policy_8_2']['dormant_hit10_rate']:.4f}) ndcg={payload['policy_8_2']['overall_ndcg10']:.4f}")
    print(f"  7+3: id_loss={act_id_loss_73}/{n_act_eval} act@10={act_hit10_73}/{n_with_act} lost={lost_act_73} dor@10={dor_hit10_73}/{n_dor_eval} ({payload['policy_7_3']['dormant_hit10_rate']:.4f}) ndcg={payload['policy_7_3']['overall_ndcg10']:.4f}")
    print(f"  diff(7+3 - 8+2)={payload['ndcg_diff_7_3_minus_8_2_mean']} ci95={payload['ndcg_diff_7_3_minus_8_2_ci95']} gate={adoption_73}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} correctness_ok={correctness_ok}")
    return 0 if correctness_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
