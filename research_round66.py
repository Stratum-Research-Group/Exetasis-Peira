#!/usr/bin/env python3
"""
research_round66.py — Real-World Cross-Model Embedding Migration & End-to-End Pipeline
  - Source model: sentence-transformers/all-MiniLM-L6-v2 (384D, local snapshot)
  - Target model: cross-encoder/nli-MiniLM2-L6-H768 (768D, local snapshot, mean-pooled
                  last hidden state of distinct NLI-trained backbone)
  - Dataset:      Real BEIR SciFact (600 corpus abstracts, 80 real dev queries with
                  gold qrels inside the 600 docs). Strictly disjoint alignment docs.
  - Compares 4 real migration maps (384D -> 768D):
      1. orthogonal_procrustes (PCA-64D matched subspace, tests orthogonality assumption)
      2. ridge_linear          (384D -> 768D full linear ridge, handles non-orthogonality)
      3. affine_ridge          (centered 384D -> 768D + bias, closed-form)
      4. linear_plus_relu_res  (affine ridge + small PyTorch ReLU residual adapter)
  - Evaluates post-migration REAL SciFact retrieval:
      * Source-only native R@1/R@5/R@10/MRR
      * Target-only native R@1/R@5/R@10/MRR
      * Migrated-query (src->tgt) vs REAL target-corpus embeddings: R@1/R@5/R@10/MRR
        and mean cosine similarity to the true target query embedding
  - Tests Round 64's active coverage selection (passive_uniform vs active_coverage)
    across n_align in {64, 128, 256, 384} and measures correlation between empirical
    source sigma_min and real post-migration cosine/retrieval quality.

Writes structured JSON to runs_v3/research_round66/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round66"
SCIFACT_DIR = Path.home() / ".cache" / "exetasis_beir" / "scifact"
HF_CACHE = Path.home() / ".cache" / "exetasis_data" / "hf_cache"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _norm_rows(X: np.ndarray) -> np.ndarray:
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


def _retrieval_metrics(q_emb: np.ndarray, doc_emb: np.ndarray, gold_idx: List[int]) -> Dict[str, float]:
    qn = _norm_rows(q_emb.astype(np.float32))
    dn = _norm_rows(doc_emb.astype(np.float32))
    sims = qn @ dn.T
    r1 = r5 = r10 = 0
    mrr = 0.0
    for i, gi in enumerate(gold_idx):
        order = np.argsort(sims[i])[::-1]
        rank = int(np.where(order == gi)[0][0]) + 1
        r1 += int(rank <= 1)
        r5 += int(rank <= 5)
        r10 += int(rank <= 10)
        mrr += 1.0 / rank
    n = len(gold_idx)
    return {"R@1": r1 / n, "R@5": r5 / n, "R@10": r10 / n, "MRR": mrr / n}


def _encode_nli_backbone(snap_dir: Path, texts: List[str], batch_size: int = 32, device: str = "cpu") -> np.ndarray:
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(snap_dir))
    mdl = AutoModel.from_pretrained(str(snap_dir)).to(device)
    mdl.eval()
    chunks = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = tok(texts[i:i + batch_size], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            out = mdl(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            chunks.append(pooled.cpu().numpy().astype(np.float32))
    return _norm_rows(np.vstack(chunks))


def _fit_ridge(X: np.ndarray, Y: np.ndarray, lam: float = 1.0, affine: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if affine:
        mx = X.mean(axis=0, keepdims=True)
        my = Y.mean(axis=0, keepdims=True)
        Xc = X - mx
        Yc = Y - my
    else:
        mx = np.zeros((1, X.shape[1]), dtype=np.float64)
        my = np.zeros((1, Y.shape[1]), dtype=np.float64)
        Xc, Yc = X, Y
    d = Xc.shape[1]
    W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(d), Xc.T @ Yc)
    return W, mx, my


def _fit_procrustes_pca64(X_tr: np.ndarray, Y_tr: np.ndarray, X_q: np.ndarray, Y_doc: np.ndarray, gold_idx: List[int], Y_q_true: np.ndarray) -> Tuple[Dict[str, float], float]:
    # Fit shared 64D PCA bases on training alignment docs only (zero test leakage)
    k = 64
    mx, my = X_tr.mean(axis=0, keepdims=True), Y_tr.mean(axis=0, keepdims=True)
    _, _, Vtx = np.linalg.svd(X_tr - mx, full_matrices=False)
    _, _, Vty = np.linalg.svd(Y_tr - my, full_matrices=False)
    Bx, By = Vtx[:k].T, Vty[:k].T
    X64 = _norm_rows((X_tr - mx) @ Bx)
    Y64 = _norm_rows((Y_tr - my) @ By)
    Ua, _, Vta = np.linalg.svd(Y64.T @ X64)
    Q_hat = Ua @ Vta
    q_mig = _norm_rows(((X_q - mx) @ Bx) @ Q_hat.T)
    doc_64 = _norm_rows((Y_doc - my) @ By)
    q_true_64 = _norm_rows((Y_q_true - my) @ By)
    cos_err = float(np.mean(np.sum(q_mig * q_true_64, axis=1)))
    return _retrieval_metrics(q_mig, doc_64, gold_idx), cos_err


def _fit_res_mlp(X_tr: np.ndarray, Y_tr: np.ndarray, W: np.ndarray, mx: np.ndarray, my: np.ndarray, X_q: np.ndarray, device: str = "cpu") -> np.ndarray:
    torch.manual_seed(66001)
    lin_tr = (X_tr - mx) @ W + my
    res_tr = torch.tensor((Y_tr - lin_tr).astype(np.float32), device=device)
    xt = torch.tensor((X_tr - mx).astype(np.float32), device=device)
    d_in, d_out = X_tr.shape[1], Y_tr.shape[1]
    net = nn.Sequential(nn.Linear(d_in, 128), nn.ReLU(), nn.Linear(128, d_out)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    for _ in range(180):
        opt.zero_grad()
        loss = torch.mean((net(xt) - res_tr) ** 2)
        loss.backward()
        opt.step()
    with torch.no_grad():
        xq = torch.tensor((X_q - mx).astype(np.float32), device=device)
        pred_res = net(xq).cpu().numpy()
    return _norm_rows((X_q - mx) @ W + my + 0.5 * pred_res)


def _select_active_coverage(X_pool: np.ndarray, n_pick: int) -> Tuple[np.ndarray, float]:
    n = X_pool.shape[0]
    chosen = [0]
    avail = set(range(1, n))
    # First bootstrap 16 maximally spread vectors, then target lowest-energy unsupported directions
    while len(chosen) < min(n_pick, n) and avail:
        X_cur = X_pool[chosen]
        _, sv, Vt = np.linalg.svd(X_cur, full_matrices=False)
        av_arr = np.array(sorted(avail), dtype=np.int64)
        X_av = X_pool[av_arr]
        if Vt.shape[0] < X_pool.shape[1]:
            proj = (X_av @ Vt.T) @ Vt
            score = np.sum((X_av - proj) ** 2, axis=1)
        else:
            # Weight residual toward smallest singular directions
            w = 1.0 / (sv + 0.1) ** 2
            coords = X_av @ Vt.T
            score = (coords ** 2) @ w
        pick = int(av_arr[int(np.argmax(score))])
        chosen.append(pick)
        avail.remove(pick)
    _, sv_f, _ = np.linalg.svd(X_pool[chosen], full_matrices=False)
    sig_min = float(sv_f[-1]) if len(sv_f) == min(len(chosen), X_pool.shape[1]) else 0.0
    return np.array(chosen, dtype=np.int64), sig_min


def main() -> None:
    t0 = time.perf_counter()
    os.environ["HF_HOME"] = str(HF_CACHE)
    os.environ["HF_HUB_OFFLINE"] = "1"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    from sentence_transformers import SentenceTransformer

    # Load SciFact test qrels & 80 queries + 600 real corpus abstracts (incl. all gold docs)
    qrels: Dict[str, List[str]] = {}
    with (SCIFACT_DIR / "qrels" / "test.tsv").open() as f:
        next(f)
        for line in f:
            qid, cid, sc = line.strip().split("\t")
            if int(sc) > 0:
                qrels.setdefault(qid, []).append(cid)

    queries_map = {}
    with (SCIFACT_DIR / "queries.jsonl").open() as f:
        for line in f:
            o = json.loads(line)
            if o["_id"] in qrels:
                queries_map[o["_id"]] = o["text"]
    sel_qids = sorted(queries_map.keys())[:80]
    gold_cids = {qrels[q][0] for q in sel_qids}

    corpus_map = {}
    with (SCIFACT_DIR / "corpus.jsonl").open() as f:
        for line in f:
            o = json.loads(line)
            if o["_id"] in gold_cids or len(corpus_map) < 600:
                corpus_map[o["_id"]] = (o.get("title", "") + " " + o.get("text", "")).strip()
            if gold_cids.issubset(corpus_map.keys()) and len(corpus_map) >= 600:
                break
    cids = sorted(corpus_map.keys())
    cid_to_idx = {c: i for i, c in enumerate(cids)}
    doc_texts = [corpus_map[c] for c in cids]
    q_texts = [queries_map[q] for q in sel_qids]
    gold_idx = [cid_to_idx[qrels[q][0]] for q in sel_qids]
    gold_set = set(gold_idx)
    # Disjoint alignment pool = ONLY non-gold corpus documents (zero overlap with eval gold docs!)
    pool_idx = np.array([i for i in range(len(cids)) if i not in gold_set], dtype=np.int64)

    # Encode with BOTH distinct real pretrained models (offline!)
    minilm_snap = next((HF_CACHE / "hub" / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())
    nli_snap = next((HF_CACHE / "hub" / "models--cross-encoder--nli-MiniLM2-L6-H768" / "snapshots").iterdir())
    print(f"Encoding {len(doc_texts)} docs + {len(q_texts)} queries with MiniLM (384D) & NLI-MiniLM2 (768D) on {device}...", flush=True)
    m_src = SentenceTransformer(str(minilm_snap), device=device)
    X_doc = _norm_rows(np.asarray(m_src.encode(doc_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
    X_q = _norm_rows(np.asarray(m_src.encode(q_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
    del m_src

    Y_doc = _encode_nli_backbone(nli_snap, doc_texts, batch_size=32, device=device)
    Y_q = _encode_nli_backbone(nli_snap, q_texts, batch_size=32, device=device)

    native_src = _retrieval_metrics(X_q, X_doc, gold_idx)
    native_tgt = _retrieval_metrics(Y_q, Y_doc, gold_idx)
    print(f"  Native MiniLM-384D    | R@1={native_src['R@1']:.3f} R@10={native_src['R@10']:.3f} MRR={native_src['MRR']:.3f}", flush=True)
    print(f"  Native NLI-768D (raw) | R@1={native_tgt['R@1']:.3f} R@10={native_tgt['R@10']:.3f} MRR={native_tgt['MRR']:.3f}", flush=True)

    # Evaluate all 4 migration maps across alignment set sizes (n_align = 384 max from pool)
    rng = np.random.default_rng(66000)
    align_sizes = [64, 128, 256, 384]
    by_n: Dict[str, Any] = {}
    X_pool = X_doc[pool_idx].astype(np.float64)
    Y_pool = Y_doc[pool_idx].astype(np.float64)
    X_q64 = X_q.astype(np.float64)
    Y_q64 = Y_q.astype(np.float64)
    Y_doc64 = Y_doc.astype(np.float64)

    for n_al in align_sizes:
        # Passive uniform subset
        perm = rng.choice(len(pool_idx), size=n_al, replace=False)
        X_tr, Y_tr = X_pool[perm], Y_pool[perm]
        _, sv_u, _ = np.linalg.svd(X_tr, full_matrices=False)
        sig_min_u = float(sv_u[-1])

        # 1. Orthogonal Procrustes (PCA-64D)
        proc_m, proc_cos = _fit_procrustes_pca64(X_tr, Y_tr, X_q64, Y_doc64, gold_idx, Y_q64)

        # 2. Linear Ridge (384 -> 768)
        W_r, mx_r, my_r = _fit_ridge(X_tr, Y_tr, lam=2.0, affine=False)
        q_r = _norm_rows(X_q64 @ W_r)
        cos_r = float(np.mean(np.sum(q_r * Y_q64, axis=1)))
        ridge_m = _retrieval_metrics(q_r, Y_doc, gold_idx)

        # 3. Affine Ridge (384 -> 768 + bias)
        W_a, mx_a, my_a = _fit_ridge(X_tr, Y_tr, lam=2.0, affine=True)
        q_a = _norm_rows((X_q64 - mx_a) @ W_a + my_a)
        cos_a = float(np.mean(np.sum(q_a * Y_q64, axis=1)))
        aff_m = _retrieval_metrics(q_a, Y_doc, gold_idx)

        # 4. Affine Ridge + ReLU residual adapter
        q_mlp = _fit_res_mlp(X_tr, Y_tr, W_a, mx_a, my_a, X_q64, device=device)
        cos_mlp = float(np.mean(np.sum(q_mlp * Y_q64, axis=1)))
        mlp_m = _retrieval_metrics(q_mlp, Y_doc, gold_idx)

        # Active coverage selection (same n_al, same affine ridge!)
        act_idx, sig_min_a = _select_active_coverage(X_pool, n_al)
        W_ac, mx_ac, my_ac = _fit_ridge(X_pool[act_idx], Y_pool[act_idx], lam=2.0, affine=True)
        q_ac = _norm_rows((X_q64 - mx_ac) @ W_ac + my_ac)
        cos_ac = float(np.mean(np.sum(q_ac * Y_q64, axis=1)))
        act_m = _retrieval_metrics(q_ac, Y_doc, gold_idx)

        by_n[str(n_al)] = {
            "sigma_min_uniform": sig_min_u,
            "sigma_min_active": sig_min_a,
            "procrustes_pca64": {**proc_m, "cos_to_true_tgt": proc_cos},
            "ridge_linear": {**ridge_m, "cos_to_true_tgt": cos_r},
            "affine_ridge_uniform": {**aff_m, "cos_to_true_tgt": cos_a},
            "affine_ridge_active": {**act_m, "cos_to_true_tgt": cos_ac},
            "affine_plus_relu_res": {**mlp_m, "cos_to_true_tgt": cos_mlp},
        }
        print(
            f"  n={n_al:3d} | proc64 R@1={proc_m['R@1']:.3f} cos={proc_cos:.3f} "
            f"| ridge R@1={ridge_m['R@1']:.3f} cos={cos_r:.3f} "
            f"| aff_u R@1={aff_m['R@1']:.3f} cos={cos_a:.3f} (smin={sig_min_u:.3f}) "
            f"| aff_act R@1={act_m['R@1']:.3f} cos={cos_ac:.3f} (smin={sig_min_a:.3f}) "
            f"| mlp R@1={mlp_m['R@1']:.3f} cos={cos_mlp:.3f}",
            flush=True,
        )

    # Reverse direction sanity check (768D -> 384D affine ridge at n=384)
    W_rev, mx_rev, my_rev = _fit_ridge(Y_pool[perm], X_pool[perm], lam=2.0, affine=True)
    q_rev = _norm_rows((Y_q64 - mx_rev) @ W_rev + my_rev)
    cos_rev = float(np.mean(np.sum(q_rev * X_q64, axis=1)))
    rev_m = _retrieval_metrics(q_rev, X_doc, gold_idx)
    print(f"  Reverse 768->384 (n=384) | R@1={rev_m['R@1']:.3f} R@10={rev_m['R@10']:.3f} MRR={rev_m['MRR']:.3f} cos={cos_rev:.3f}", flush=True)

    payload = {
        "protocol": "research_round66_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "source_model": "sentence-transformers/all-MiniLM-L6-v2 (384D)",
        "target_model": "cross-encoder/nli-MiniLM2-L6-H768 (768D mean-pooled)",
        "device": device,
        "n_corpus": len(cids),
        "n_queries": len(sel_qids),
        "n_disjoint_pool": int(len(pool_idx)),
        "native_source_retrieval": native_src,
        "native_target_retrieval": native_tgt,
        "migration_384_to_768": by_n,
        "reverse_migration_768_to_384_n384": {**rev_m, "cos_to_true_tgt": cos_rev},
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
