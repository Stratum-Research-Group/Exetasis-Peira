#!/usr/bin/env python3
"""
research_round176_part5.py — Round 176 #4 (full 1,600-query LIVE FiQA replay
through `AuthBoundCompactCacheV176.query_dual_channel_atomic` with real active
and dormant channels, live SQLite authority revocations advancing `auth_rev`,
independent eligible FP32 oracle verification on EVERY query, independent
permission-history disclosure check on EVERY query, and latency reporting).

Uses the remaining strictly disjoint FiQA `train` queries (or R175 fresh set
with exact provenance recorded) against a real checkpointed FiQA corpus slice
containing all referenced relevant docs + real FiQA distractors.

Writes runs_v3/research_round176_part5/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round176_part5"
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

    doc_ids, _, _, _, _ = _load_real_100k_and_1000q()
    doc_to_idx = {did: i for i, did in enumerate(doc_ids)}

    # Load FiQA queries + train qrels (exclude test & dev)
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
    rng = np.random.default_rng(176400)
    shuf = list(all_sorted)
    rng.shuffle(shuf)
    eval_qids = shuf[:1600]
    eval_texts = [q_text[q] for q in eval_qids]
    eval_qrels = [train_qrels[q] for q in eval_qids]

    # Encode 1,600 real queries offline on GPU
    os.environ["HF_HOME"] = str(HF_CACHE)
    os.environ["HF_HUB_CACHE"] = str(HF_CACHE / "hub")
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    snap_dirs = sorted((HF_CACHE / "hub" / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())
    model = SentenceTransformer(str(snap_dirs[-1]), local_files_only=True)
    Q = np.ascontiguousarray(
        model.encode(eval_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False),
        dtype=np.float32,
    )

    # Build a real checkpointed 5,000-doc FiQA corpus containing all referenced rel docs + distractors
    z = np.load(CACHE_NPZ)
    D_full = np.ascontiguousarray(z["D"], dtype=np.float32)
    dn = np.linalg.norm(D_full, axis=1, keepdims=True)
    D_full /= np.where(dn == 0, 1.0, dn)

    needed: Set[int] = set()
    for qr in eval_qrels:
        for did in qr:
            if did in doc_to_idx:
                needed.add(doc_to_idx[did])
    # Add random FiQA distractors up to 5,000 docs (capped at 57,638 FiQA docs)
    extra_pool = [i for i in range(min(57638, D_full.shape[0])) if i not in needed]
    rng.shuffle(extra_pool)
    target_n = max(len(needed), 5000)
    sel_global = sorted(list(needed) + extra_pool[: max(0, target_n - len(needed))])
    g2l = {g: l for l, g in enumerate(sel_global)}
    Y_sub = np.ascontiguousarray(D_full[sel_global], dtype=np.float32)
    n_sub = int(Y_sub.shape[0])

    # Deterministic 70/30 active/dormant split over the real checkpointed corpus
    is_dor = rng.random(n_sub) < 0.30
    dor_pool = {i for i in range(n_sub) if is_dor[i]}
    act_pool = {i for i in range(n_sub) if not is_dor[i]}

    rel_act: List[Set[int]] = []
    rel_dor: List[Set[int]] = []
    for qr in eval_qrels:
        ra, rd = set(), set()
        for did in qr:
            if did in doc_to_idx:
                gi = doc_to_idx[did]
                if gi in g2l:
                    li = g2l[gi]
                    (rd if is_dor[li] else ra).add(li)
        rel_act.append(ra)
        rel_dor.append(rd)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, _, _, _, _, _, _ = _setup_store(root, "fiqa176", "fiqa-live-176", origin=0.0, n_facts=n_sub)
        # Save real FiQA vectors into checkpoint at version 1 and bind store_meta + sidecar
        st = ImmutableIndexStoreV2.load_checkpoint(a[3])
        st._Y = Y_sub.astype(np.float64)
        st._version = 1
        st.save_checkpoint(a[3])
        record_store_ckpt_state(a[3], a[1], 1)
        _ = UnifiedStateStoreV140(a[1])
        _ = PublicationJournal(a[2])

        cache = AuthBoundCompactCacheV176(max_entries=16)
        cur_blocked: Set[int] = set()
        cur_ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        perm_history: Dict[int, Set[int]] = {cur_ar: set(cur_blocked)}

        lat_ms: List[float] = []
        oracle_mismatches = 0
        disclosure_violations = 0
        refusals = 0
        revocation_events = 0
        n_act_eval = 0
        act_id_losses = 0
        n_dor_eval = 0
        dor_hit10 = 0

        for qi in range(1600):
            # Trigger real live revocations every 200 queries across BOTH channels
            if qi > 0 and qi % 200 == 0:
                rev_a = sorted(act_pool - cur_blocked)[0]
                rev_d = sorted(dor_pool - cur_blocked)[0]
                cur_ar = update_eligibility_atomic_v166(a[1], "S", rev_a, 0, "revoked", f"rev_a_{qi}")
                cur_blocked.add(rev_a)
                perm_history[cur_ar] = set(cur_blocked)
                cur_ar = update_eligibility_atomic_v166(a[1], "S", rev_d, 0, "revoked", f"rev_d_{qi}")
                cur_blocked.add(rev_d)
                perm_history[cur_ar] = set(cur_blocked)
                revocation_events += 2

            qv = np.ascontiguousarray(Q[qi], dtype=np.float32)
            t1 = time.perf_counter()
            act7, dor3, comb10, g, ar, f_revs, reason = cache.query_dual_channel_atomic(
                a[3], a[1], a[2], "S", qv, act_pool, dor_pool, 7, 3,
                min_auth_rev=cur_ar, expected_store_id="fiqa-live-176",
            )
            lat_ms.append((time.perf_counter() - t1) * 1000.0)

            if reason is not None:
                refusals += 1
                continue

            ga, gd, gc = act7.tolist(), dor3.tolist(), comb10.tolist()
            # Independent permission-history disclosure check
            blk_at_ar = perm_history.get(ar)
            if blk_at_ar is None or any(x in blk_at_ar for x in gc):
                disclosure_violations += 1

            # Independent eligible FP32 oracle check
            ref_a = _indep_topk(Y_sub, cur_blocked, act_pool, qv, 7)
            ref_d = _indep_topk(Y_sub, cur_blocked, dor_pool, qv, 3)
            if ga != ref_a or gd != ref_d or gc != ref_a + ref_d:
                oracle_mismatches += 1

            if ref_a[0] in rel_act[qi] and ref_a[0] not in cur_blocked:
                n_act_eval += 1
                if gc[0] != ref_a[0]:
                    act_id_losses += 1
            if rel_dor[qi] - cur_blocked:
                n_dor_eval += 1
                if any(t in rel_dor[qi] for t in gc):
                    dor_hit10 += 1

    lats = np.array(lat_ms, dtype=np.float64)
    live_ok = bool(
        oracle_mismatches == 0
        and disclosure_violations == 0
        and refusals == 0
        and act_id_losses == 0
    )
    payload = {
        "round": "176_part5",
        "commit": _git_head(),
        "review_commit": "4faf456",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round176_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_live_queries": 1600,
        "n_checkpointed_fiqa_docs": n_sub,
        "n_needed_rel_docs": len(needed),
        "revocation_events": revocation_events,
        "cache_hits": cache.hits,
        "cache_rebuilds": cache.rebuilds,
        "refusals": refusals,
        "oracle_mismatches": oracle_mismatches,
        "disclosure_violations": disclosure_violations,
        "active_base_correct": n_act_eval,
        "active_identity_losses": act_id_losses,
        "dormant_queries": n_dor_eval,
        "dormant_hit10": dor_hit10,
        "dormant_hit10_rate": round(dor_hit10 / max(1, n_dor_eval), 4),
        "latency_p50_ms": round(float(np.percentile(lats, 50)), 3),
        "latency_p95_ms": round(float(np.percentile(lats, 95)), 3),
        "latency_p99_ms": round(float(np.percentile(lats, 99)), 3),
        "live_serving_verified": live_ok,
        "all_ok": live_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(
        f"R176p5 LIVE 1600 FiQA ({n_sub} docs): hits={cache.hits} rebuilds={cache.rebuilds} "
        f"revs={revocation_events} oracle_mm={oracle_mismatches} disc_viol={disclosure_violations} "
        f"act_loss={act_id_losses}/{n_act_eval} dor@10={dor_hit10}/{n_dor_eval} ({payload['dormant_hit10_rate']:.4f}) "
        f"p50={payload['latency_p50_ms']}ms p95={payload['latency_p95_ms']}ms p99={payload['latency_p99_ms']}ms live_ok={live_ok}"
    )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={live_ok}")
    return 0 if live_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
