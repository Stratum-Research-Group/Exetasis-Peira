#!/usr/bin/env python3
"""
research_round179_part3.py — Round 179 #3 (full LIVE 2,294-response API sweep:
1,147 queries x 2 policies (`8+2` and `7+3`) through
`AuthBoundCompactCacheV179.query_dual_channel_authoritative` against the fixed
57,638-doc FiQA corpus with authoritative SQLite membership, independent FP32
oracle verification of every displayed position, and strict I/A/R evaluation!).

Writes runs_v3/research_round179_part3/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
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
from round179_worker import (
    AuthBoundCompactCacheV179,
    ImmutableIndexStoreV2,
    PublicationJournal,
    UnifiedStateStoreV140,
    evaluate_migration_metrics_v179,
    publish_membership_snapshot_v179,
    record_store_ckpt_state,
    update_eligibility_atomic_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round179_part3"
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


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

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
    seen_txt: Set[str] = set()
    p175 = []
    for q in all_sorted:
        if q in (r173 | r174):
            continue
        tn = _norm_text(q_text[q])
        if tn in seen_txt:
            continue
        seen_txt.add(tn)
        p175.append(q)
    np.random.default_rng(175600).shuffle(p175)
    r175 = set(p175[:1600])
    prior_txts = {_norm_text(q_text[q]) for q in (test_dev | r173 | r174 | r175) if q in q_text}
    eval_qids = [q for q in all_sorted if q not in (test_dev | r173 | r174 | r175) and _norm_text(q_text[q]) not in prior_txts]
    n_q = len(eval_qids)
    eval_texts = [q_text[q] for q in eval_qids]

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

    N_FIQA = 57638
    z = np.load(CACHE_NPZ)
    Y_fixed = np.ascontiguousarray(z["D"][:N_FIQA], dtype=np.float32)
    dn = np.linalg.norm(Y_fixed, axis=1, keepdims=True)
    Y_fixed /= np.where(dn == 0, 1.0, dn)

    rng_m = np.random.default_rng(177100)
    is_dor = rng_m.random(N_FIQA) < 0.30
    dor_arr = np.flatnonzero(is_dor)
    act_arr = np.flatnonzero(~is_dor)
    dor_pool = {int(x) for x in dor_arr.tolist()}
    act_pool = {int(x) for x in act_arr.tolist()}

    # Independent FP32 reference matrix scores (computed once outside cache)
    S_ref = Q @ Y_fixed.T
    ref_82_a, ref_82_d = [], []
    ref_73_a, ref_73_d = [], []
    for qi in range(n_q):
        sc = S_ref[qi].astype(np.float64, copy=False)
        sa, sd = sc[act_arr], sc[dor_arr]
        ta = float(np.partition(sa, sa.size - 8)[sa.size - 8])
        ca = np.flatnonzero(sa >= ta)
        ga = act_arr[ca]
        a8 = [int(x) for x in ga[np.lexsort((ga, -sa[ca]))[:8]].tolist()]
        td = float(np.partition(sd, sd.size - 3)[sd.size - 3])
        cd = np.flatnonzero(sd >= td)
        gd = dor_arr[cd]
        d3 = [int(x) for x in gd[np.lexsort((gd, -sd[cd]))[:3]].tolist()]
        ref_82_a.append(a8)
        ref_82_d.append(d3[:2])
        ref_73_a.append(a8[:7])
        ref_73_d.append(d3)

    # Run ALL 2,294 calls through live authoritative API!
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, _, _, _, _, _, _ = _setup_store(root, "live2294", "live-2294", origin=0.0, n_facts=16)
        st = ImmutableIndexStoreV2.load_checkpoint(a[3])
        st._Y = Y_fixed.astype(np.float32)
        st._version = 1
        st.save_checkpoint(a[3])
        record_store_ckpt_state(a[3], a[1], 1)
        _ = UnifiedStateStoreV140(a[1])
        _ = PublicationJournal(a[2])
        publish_membership_snapshot_v179(a[1], "live-2294", "S", 1, act_pool, dor_pool)
        cur_ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        cache = AuthBoundCompactCacheV179(max_entries=8)

        records: List[Dict[str, Any]] = []
        lat_ms: List[float] = []
        for qi in range(n_q):
            qv = np.ascontiguousarray(Q[qi], dtype=np.float32)
            for k_a, k_d, exp_a, exp_d in (
                (8, 2, ref_82_a[qi], ref_82_d[qi]),
                (7, 3, ref_73_a[qi], ref_73_d[qi]),
            ):
                t1 = time.perf_counter()
                ga, gd, gc, g, ar, mv, _, reason = cache.query_dual_channel_authoritative(
                    a[3], a[1], a[2], "S", qv, 1, k_a, k_d,
                    min_auth_rev=cur_ar, expected_store_id="live-2294",
                    expected_membership_ver=1, expected_gen=1,
                )
                lat_ms.append((time.perf_counter() - t1) * 1000.0)
                records.append({
                    "got_gen": g, "exp_gen": 1,
                    "got_mv": mv, "exp_mv": 1,
                    "got_act": ga.tolist(), "exp_act": exp_a,
                    "got_dor": gd.tolist(), "exp_dor": exp_d,
                    "reason": reason, "expected_refusal": False,
                })

    metrics = evaluate_migration_metrics_v179(records, min_availability=1.0)
    lats = np.array(lat_ms, dtype=np.float64)
    payload = {
        "round": "179_part3",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round179_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_queries": n_q,
        "total_live_responses": len(records),
        "fixed_corpus_n_docs": N_FIQA,
        "cache_hits": cache.hits,
        "cache_rebuilds": cache.rebuilds,
        "latency_p50_ms": round(float(np.percentile(lats, 50)), 3),
        "latency_p95_ms": round(float(np.percentile(lats, 95)), 3),
        "latency_p99_ms": round(float(np.percentile(lats, 99)), 3),
        "iar_metrics": metrics,
        "all_ok": bool(metrics["passed"] and len(records) == 2294),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R179p3 LIVE {len(records)} responses (N={N_FIQA}): I={metrics['integrity_I']} A={metrics['availability_A']} hits={cache.hits} rebuilds={cache.rebuilds} p50={payload['latency_p50_ms']}ms p99={payload['latency_p99_ms']}ms passed={metrics['passed']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={payload['all_ok']}")
    return 0 if payload["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
