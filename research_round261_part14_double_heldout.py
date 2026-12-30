#!/usr/bin/env python3
"""
research_round261_part14_double_heldout.py — Round 261 Part 14 (#45)
referencing frozen `round241_worker.py` and `round261_worker.py`.

Covers Round 261 Batch E item #45 from review c1fd54b:
  Double-held-out generalization on an UNSEEN corpus (`beir_nfcorpus`, 3,633 docs)
  AND an UNSEEN encoder (`BAAI/bge-small-en-v1.5`, 384-d) — neither used in
  Round 261 Parts 3, 9–13.
  Tests whether our frozen hypotheses generalize without re-tuning:
    1. Causal selector (`#40`): `N_docs = 3,633 < 10,000` -> selects `cpu_exact`.
    2. IVF `K=128, p=32` beats `K=64, p=16` on `recall@10` at matched `25%` probe
       fraction across 3 fresh spherical k-means seeds.
    3. Reports `mean_cos`, `cov_eff_rank`, `list_cv`, `cpu_exact_p50_ms`, and
       `ivf` `p50`/`p99`/`recall@10`.

Writes runs_v3/research_round261_part14_double_heldout/results.json
and MANIFEST.sha256.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from sentence_transformers import SentenceTransformer  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round261_part14_double_heldout"
CORPUS_DIR = Path.home() / ".cache" / "exetasis_beir" / "nfcorpus"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

SEEDS = [261141, 261142, 261143]


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_nfcorpus() -> Tuple[List[str], List[str]]:
    doc_texts: List[str] = []
    with (CORPUS_DIR / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            doc_texts.append(f"{title} {body}".strip() if title else body)
    q_all: Dict[str, str] = {}
    with (CORPUS_DIR / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_all[str(row["_id"])] = str(row["text"])
    q_ids = set()
    with (CORPUS_DIR / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
        f.readline()
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3 and float(parts[2]) > 0 and parts[0] in q_all:
                q_ids.add(parts[0])
    q_texts = [q_all[q] for q in sorted(q_ids)]
    return doc_texts, q_texts


def _spherical_kmeans(X: np.ndarray, k: int, seed: int, iters: int = 8) -> Tuple[np.ndarray, List[np.ndarray], float]:
    rng = np.random.default_rng(seed)
    cents = X[rng.choice(X.shape[0], size=k, replace=False)].copy()
    Xg = torch.from_numpy(X).to(device="cuda")
    Cg = torch.from_numpy(cents).to(device="cuda")
    for _ in range(iters):
        labels = torch.argmax(Xg @ Cg.T, dim=1)
        new_C = torch.zeros_like(Cg)
        new_C.index_add_(0, labels, Xg)
        norms = torch.norm(new_C, dim=1, keepdim=True)
        empty = (norms.squeeze(1) < 1e-8)
        if empty.any():
            new_C[empty] = Cg[empty]
            norms = torch.norm(new_C, dim=1, keepdim=True)
        Cg = new_C / norms
    labels_np = torch.argmax(Xg @ Cg.T, dim=1).cpu().numpy()
    cents_np = Cg.cpu().numpy().astype(np.float32)
    lists = [np.where(labels_np == c)[0].astype(np.int32) for c in range(k)]
    sizes = np.array([len(lst) for lst in lists], dtype=np.float64)
    list_cv = float(np.std(sizes) / max(np.mean(sizes), 1e-9))
    return cents_np, lists, list_cv


def _eval_online(
    D: np.ndarray, Q: np.ndarray, cents: np.ndarray, lists: List[np.ndarray], p: int, exact_top10: np.ndarray
) -> Dict[str, Any]:
    lats = []
    hits = 0
    for i in range(Q.shape[0]):
        q = Q[i]
        t0 = time.perf_counter()
        cs = cents @ q
        top_c = np.argpartition(-cs, p)[:p]
        cand = np.concatenate([lists[int(c)] for c in top_c])
        sc = D[cand] @ q
        top10 = cand[np.argpartition(-sc, min(10, len(sc) - 1))[:10]]
        lats.append((time.perf_counter() - t0) * 1000.0)
        hits += len(set(top10.tolist()) & set(exact_top10[i].tolist()))
    la = np.array(lats)
    return {
        "p50_ms": round(float(np.percentile(la, 50)), 3),
        "p99_ms": round(float(np.percentile(la, 99)), 3),
        "recall_at_10_pct": round(100.0 * hits / (Q.shape[0] * 10.0), 2),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc_texts, q_texts = _load_nfcorpus()

    snap = sorted((HUB / "models--BAAI--bge-small-en-v1.5" / "snapshots").iterdir())[0]
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
    D = model.encode(doc_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q = model.encode(q_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    mean_cos = float(np.mean(Q @ D[:1000].T))
    # Effective rank
    Xc = D[:2000].astype(np.float64)
    Xc -= Xc.mean(axis=0, keepdims=True)
    eig = np.maximum(np.linalg.eigvalsh((Xc.T @ Xc) / max(Xc.shape[0] - 1, 1)), 0.0)
    pr = eig / max(eig.sum(), 1e-12)
    pr = pr[pr > 1e-12]
    eff_rank = float(math.exp(-float(np.sum(pr * np.log(pr)))))

    exact_top10 = np.argsort(-(Q @ D.T), axis=1)[:, :10]
    # CPU exact baseline timing (causal selector picks cpu_exact for N < 10k)
    ex_lats = []
    for i in range(Q.shape[0]):
        qt0 = time.perf_counter()
        sc = D @ Q[i]
        _ = np.argpartition(-sc, 10)[:10]
        ex_lats.append((time.perf_counter() - qt0) * 1000.0)
    cpu_exact_p50 = float(np.percentile(ex_lats, 50))
    cpu_exact_p99 = float(np.percentile(ex_lats, 99))

    seed_rows = []
    for seed in SEEDS:
        c64, l64, cv64 = _spherical_kmeans(D, 64, seed)
        c128, l128, cv128 = _spherical_kmeans(D, 128, seed + 100)
        r64 = _eval_online(D, Q, c64, l64, 16, exact_top10)
        r128 = _eval_online(D, Q, c128, l128, 32, exact_top10)
        seed_rows.append({
            "seed": seed,
            "list_cv_k64": round(cv64, 4),
            "list_cv_k128": round(cv128, 4),
            "k64_p16": r64,
            "k128_p32": r128,
            "k128_beats_k64_recall": r128["recall_at_10_pct"] > r64["recall_at_10_pct"],
        })

    mean_k128_p50 = float(np.mean([r["k128_p32"]["p50_ms"] for r in seed_rows]))
    cpu_exact_wins_speed = cpu_exact_p50 <= mean_k128_p50
    k128_wins_all_recall = all(r["k128_beats_k64_recall"] for r in seed_rows)

    out = {
        "round": "261_part14_double_heldout",
        "commit": _git_head(),
        "review_commit": "c1fd54b",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v261_sha256": _sha256_file(REPO_ROOT / "round261_worker.py"),
        "corpus": "beir_nfcorpus_test_unseen",
        "encoder": "BAAI/bge-small-en-v1.5_unseen",
        "n_docs": int(D.shape[0]),
        "n_queries": int(Q.shape[0]),
        "dim": int(D.shape[1]),
        "mean_cos": round(mean_cos, 4),
        "cov_eff_rank": round(eff_rank, 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "cpu_exact_baseline": {
            "p50_ms": round(cpu_exact_p50, 3),
            "p99_ms": round(cpu_exact_p99, 3),
            "recall_at_10_pct": 100.0,
        },
        "seeds": seed_rows,
        "hypotheses_transferred": {
            "causal_selector_cpu_exact_optimal": cpu_exact_wins_speed,
            "k128_beats_k64_recall_all_3_seeds": k128_wins_all_recall,
        },
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
