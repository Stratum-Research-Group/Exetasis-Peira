#!/usr/bin/env python3
"""
research_round250_part7_concurrent_adaptive_serving.py — Round 250 Part 7 (#14)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Benchmark the actual inverted-list SQ4 routing policy under QUEUED concurrent
  requests (`concurrency in {1, 4, 8}`) and LIVE authorization churn (20%
  initially revoked, atomic mask snapshot toggled by writer every 10 reqs):
    - Compares `adaptive(tau=1.75*sigma_cos, p_min=8, p_max=80, C=50)` vs
      `fixed_p48` (`C=50`) on BEIR `scidocs` (25,657 docs, 1,000 real queries,
      `all-MiniLM-L6-v2`, `k=128`).
    - Measures pooled end-to-end latency (`p50`/`p95`/`p99` ms including queue
      wait), throughput (QPS), mean physical decoded bytes/query, and verifies
      ZERO revoked disclosures against the snapshot captured at request start.

Writes runs_v3/research_round250_part7_concurrent_adaptive_serving/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round250_part7_concurrent_adaptive_serving"
SCIDOCS_DIR = Path.home() / ".cache" / "exetasis_beir" / "scidocs"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

CONCURRENCY_LEVELS = [1, 4, 8]
FROZEN_K = 128
FROZEN_K_SIGMA = 1.75
FROZEN_P_MIN = 8
FROZEN_P_MAX = 80
FROZEN_C = 50
FIXED_P = 48
CHURN_EVERY = 10
CHURN_DOCS = 250


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_scidocs() -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, float]]]:
    doc_ids, doc_texts = [], []
    with (SCIDOCS_DIR / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            doc_texts.append(f"{title} {body}".strip() if title else body)
    q_all: Dict[str, str] = {}
    with (SCIDOCS_DIR / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_all[str(row["_id"])] = str(row["text"])
    qrels: Dict[str, Dict[str, float]] = {}
    with (SCIDOCS_DIR / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
        f.readline()
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            qid, did, sc = parts[0], parts[1], float(parts[2])
            if sc > 0 and qid in q_all:
                qrels.setdefault(qid, {})[did] = sc
    q_ids = sorted(qrels.keys())
    return doc_ids, doc_texts, q_ids, [q_all[q] for q in q_ids], qrels


def _spherical_kmeans(X: np.ndarray, k: int, seed: int, iters: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    cents = X[rng.choice(X.shape[0], size=k, replace=False)].copy()
    for _ in range(iters):
        labels = np.argmax(X @ cents.T, axis=1).astype(np.int32)
        for c in range(k):
            idx = np.flatnonzero(labels == c)
            if idx.size > 0:
                m = np.mean(X[idx], axis=0)
                nm = float(np.linalg.norm(m))
                if nm > 1e-12:
                    cents[c] = m / nm
    return cents.astype(np.float32), np.argmax(X @ cents.T, axis=1).astype(np.int32)


def _pack_sq4(V: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    sc = np.maximum(np.max(np.abs(V), axis=1), 1e-12) / 7.0
    q4 = np.clip(np.round(V / sc[:, None]), -7, 7).astype(np.int8) + 8
    return ((q4[:, 0::2] << 4) | q4[:, 1::2]).astype(np.uint8), sc.astype(np.float16)


def _decode_dot(packed: np.ndarray, scale: np.ndarray, q: np.ndarray) -> np.ndarray:
    hi = ((packed >> 4) & 0x0F).astype(np.float32) - 8.0
    lo = (packed & 0x0F).astype(np.float32) - 8.0
    return (hi @ q[0::2] + lo @ q[1::2]) * scale.astype(np.float32)


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _, doc_texts, _, q_texts, _ = _load_scidocs()

    snap = sorted((HUB / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())[0]
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
    X = model.encode(doc_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q = model.encode(q_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    n, d = X.shape
    n_q = Q.shape[0]
    cids = np.arange(FROZEN_K, dtype=np.int32)
    cent_bytes = int(FROZEN_K * d * 4)

    rng_s = np.random.default_rng(25007)
    sub = X[rng_s.choice(n, size=min(1000, n), replace=False)]
    S = sub @ sub.T
    sig_cos = float(np.std(S[np.triu_indices(sub.shape[0], k=1)]))
    tau = FROZEN_K_SIGMA * sig_cos

    seed = int.from_bytes(hashlib.sha256(b"r250_p7_scidocs_minilm").digest()[:4], "big")
    cents, labels = _spherical_kmeans(X, FROZEN_K, seed=seed, iters=12)
    R = X - cents[labels]
    lists, list_bytes = [], []
    for c in range(FROZEN_K):
        idx = np.flatnonzero(labels == c).astype(np.int32)
        if idx.size == 0:
            lists.append((idx, np.empty((0, d // 2), dtype=np.uint8), np.empty(0, dtype=np.float16)))
            list_bytes.append(0)
        else:
            pc, sc = _pack_sq4(R[idx])
            lists.append((idx, pc, sc))
            list_bytes.append(int(idx.nbytes + pc.nbytes + sc.nbytes))

    def _serve_one(qi: int, mode: str, rev_snap: np.ndarray, t_enqueue: float) -> Tuple[float, int, int]:
        q = Q[qi]
        cs = cents @ q
        if mode == "adaptive_1p75s":
            sel = np.flatnonzero((float(np.max(cs)) - cs) <= tau)
            if sel.size < FROZEN_P_MIN:
                sel = cids[np.lexsort((cids, -cs))[:FROZEN_P_MIN]]
            elif sel.size > FROZEN_P_MAX:
                sel = cids[np.lexsort((cids, -cs))[:FROZEN_P_MAX]]
        else:
            sel = cids[np.lexsort((cids, -cs))[:FIXED_P]]
        cid_l, csc_l, pb = [], [], cent_bytes
        for c in sel:
            ci = int(c)
            idx_c, pc_c, sc_c = lists[ci]
            if idx_c.size == 0:
                continue
            auth = ~rev_snap[idx_c]
            if not np.any(auth):
                continue
            pb += list_bytes[ci]
            cid_l.append(idx_c[auth])
            csc_l.append(float(cs[ci]) + _decode_dot(pc_c[auth], sc_c[auth], q))
        if not cid_l:
            return (time.perf_counter() - t_enqueue) * 1000.0, pb, 0
        all_ids = np.concatenate(cid_l)
        all_sc = np.concatenate(csc_l)
        cand = all_ids[np.lexsort((all_ids, -all_sc))[:FROZEN_C]]
        pb += int(cand.size * d * 4)
        top10 = cand[np.lexsort((cand, -(X[cand] @ q)))[:10]]
        disc = int(np.any(rev_snap[top10]))
        return (time.perf_counter() - t_enqueue) * 1000.0, pb, disc

    runs: List[Dict[str, Any]] = []
    for conc in CONCURRENCY_LEVELS:
        for mode in ("adaptive_1p75s", "fixed_p48"):
            rng = np.random.default_rng(250070 + conc)
            rev_cur = rng.random(n) < 0.20
            rev_lock = threading.Lock()
            # Warmup
            _serve_one(0, mode, rev_cur.copy(), time.perf_counter())

            t_wall0 = time.perf_counter()
            futs = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
                for qi in range(n_q):
                    if qi > 0 and qi % CHURN_EVERY == 0:
                        with rev_lock:
                            nxt = rev_cur.copy()
                            toggle = rng.choice(n, size=CHURN_DOCS, replace=False)
                            nxt[toggle] = ~nxt[toggle]
                            rev_cur = nxt
                    with rev_lock:
                        snap_m = rev_cur
                    futs.append(ex.submit(_serve_one, qi, mode, snap_m, time.perf_counter()))
                outs = [f.result() for f in futs]
            wall_s = time.perf_counter() - t_wall0
            lats = np.array([o[0] for o in outs], dtype=np.float64)
            bytes_a = np.array([o[1] for o in outs], dtype=np.float64)
            disc = int(sum(o[2] for o in outs))
            rec = {
                "concurrency": conc,
                "mode": mode,
                "n_queries": n_q,
                "qps": round(n_q / wall_s, 1),
                "mean_mb": round(float(np.mean(bytes_a)) / 1e6, 3),
                "e2e_p50_ms": round(float(np.percentile(lats, 50)), 3),
                "e2e_p95_ms": round(float(np.percentile(lats, 95)), 3),
                "e2e_p99_ms": round(float(np.percentile(lats, 99)), 3),
                "disclosures": disc,
            }
            runs.append(rec)
            print(
                f"  conc={conc} {mode:14s}: qps={rec['qps']:6.1f} mb={rec['mean_mb']} "
                f"p50={rec['e2e_p50_ms']}ms p95={rec['e2e_p95_ms']}ms p99={rec['e2e_p99_ms']}ms disc={disc}",
                flush=True,
            )

    total_disc = sum(r["disclosures"] for r in runs)
    payload: Dict[str, Any] = {
        "round": "250_part7_concurrent_adaptive_serving",
        "commit": _git_head(),
        "review_commit": "a215434",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "corpus": "scidocs",
        "n_docs": n,
        "n_queries": n_q,
        "tau_1p75_sigma": round(tau, 4),
        "total_disclosures": total_disc,
        "runs": runs,
        "all_ok": bool(total_disc == 0),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R250p7 ok={payload['all_ok']} total_disclosures={total_disc} elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if payload["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
