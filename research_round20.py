#!/usr/bin/env python3
"""
research_round20.py — Rigorous verification for Round 20 questions:
  Q1: Asymmetric query precision for blockwise INT4 retrieval (block size 32):
      INT4-Q/INT4-DB, FP16-Q/INT4-DB, FP32-Q/INT4-DB, FP16-Q/INT8-DB, FP16-ref, FP32-ref
      over 4,000 queries (synthetic + real docs) with actual packed storage accounting.
  Q2: Absent-answer recognition & abstention benchmark over real docs/*.md chunks:
      7 query categories including permanent lattice/QCD regression test & single-keyword decoys;
      reports precision, recall, MRR, NDCG@5, FAR, abstention accuracy, vocab/entity coverage.
  Q3: Physical GPU memory savings in tiered retrieval (FRESH SUBPROCESS per tier!):
      N=1,000,000, d=384, k=16, 1,000 queries; measures live & peak VRAM, median/P95/P99 latency.
      Tiers: gpu_gpu, gpu_ram, gpu_nvme_cold, gpu_nvme_warm, remote_nas (not_measured).
  Q4: Noise-adjusted residual-adaptive delta controller across 7 scenarios:
      partial change, noisy obs, conflicting impulses, rare genuine correction,
      repeated historical, abrupt after 65,536, gradual single-dim drift.
  Q5: Why Model 14 produces pred_rms = 1.42e23:
      full trajectory audit of ||z_t||, ||z_hat_t||, ||z_hat_t - z_t||, sqrt(tr(P_t)),
      exact crossing step of sphere diameter bound, tangent-space breakdown,
      float32 vs float64 precision comparison, multi-trajectory & 20-model population check.

Writes structured JSON to runs_v3/research_round20/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

import harness as v2
from clutch.symplectic_clutch import SymplecticCayleyClutch

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round20"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _quant_i4_int(x: torch.Tensor, scale: float) -> torch.Tensor:
    return torch.clamp(torch.round((x / scale) * 7.0), -7.0, 7.0).to(torch.int32)


def _pack_i4_from_int(q_i32: torch.Tensor) -> torch.Tensor:
    u = (q_i32 + 7).to(torch.uint8)
    return u[..., 0::2] | (u[..., 1::2] << 4)


@triton.jit
def _i4_sqdist_1q_kernel(
    db_ptr,
    q_ptr,
    out_ptr,
    N,
    D_PACK,
    stride_dbn,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.int32)
    for d_start in range(0, D_PACK, BLOCK_D):
        offs_d = d_start + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D_PACK
        packed = tl.load(
            db_ptr + offs_n[:, None] * stride_dbn + offs_d[None, :],
            mask=mask_n[:, None] & mask_d[None, :],
            other=0,
        )
        lo = (packed & 0x0F).to(tl.int32) - 7
        hi = ((packed >> 4) & 0x0F).to(tl.int32) - 7
        q_lo = tl.load(q_ptr + 2 * offs_d, mask=mask_d, other=0)
        q_hi = tl.load(q_ptr + 2 * offs_d + 1, mask=mask_d, other=0)
        dl = lo - q_lo[None, :]
        dh = hi - q_hi[None, :]
        acc += tl.sum(dl * dl + dh * dh, axis=1)
    tl.store(out_ptr + offs_n, acc, mask=mask_n)


def _triton_i4_score_1q(db_i4: torch.Tensor, q_i32: torch.Tensor) -> torch.Tensor:
    N, D_PACK = db_i4.shape
    out = torch.empty((N,), dtype=torch.int32, device=db_i4.device)
    _i4_sqdist_1q_kernel[(triton.cdiv(N, 128),)](
        db_i4, q_i32, out, N, D_PACK, db_i4.stride(0), BLOCK_N=128, BLOCK_D=32
    )
    return out


# ---------------------------------------------------------------------------
# Shared real-document corpus builder (docs/*.md, deterministic TF-IDF + SVD)
# ---------------------------------------------------------------------------
def _build_real_doc_corpus(target_d: int = 384) -> Dict[str, Any]:
    docs_dir = v2.REPO_ROOT / "docs"
    chunks: List[Tuple[str, str]] = []
    for p in sorted(docs_dir.glob("*.md")):
        txt = p.read_text(errors="replace")
        for para in re.split(r"\n\s*\n", txt):
            clean = " ".join(para.strip().split())
            if len(clean) >= 80:
                chunks.append((p.name, clean[:600]))
    if len(chunks) < 20:
        raise RuntimeError(f"Expected >=20 real doc chunks, got {len(chunks)}")

    tok_re = re.compile(r"[a-zA-Z0-9_]+")
    doc_toks = [tok_re.findall(c[1].lower()) for c in chunks]
    vocab: Dict[str, int] = {}
    df: Dict[str, int] = {}
    for toks in doc_toks:
        seen = set()
        for t in toks:
            if t not in vocab:
                vocab[t] = len(vocab)
            if t not in seen:
                df[t] = df.get(t, 0) + 1
                seen.add(t)
    N_doc, V = len(chunks), len(vocab)
    idf = np.log((N_doc + 1.0) / (np.array([df[w] for w in vocab], dtype=np.float32) + 1.0)) + 1.0
    X = np.zeros((N_doc, V), dtype=np.float32)
    for i, toks in enumerate(doc_toks):
        for t in toks:
            X[i, vocab[t]] += 1.0
        X[i] *= idf
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)

    d = min(target_d, N_doc - 1, V)
    # Pad down to multiple of 32 for blockwise quantization cleanly
    d = (d // 32) * 32
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    proj = Vt[:d].T  # (V, d)
    emb = (X @ proj).astype(np.float32)
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)

    return {
        "chunks": chunks,
        "vocab": vocab,
        "df": df,
        "idf": idf,
        "proj": proj,
        "emb": emb,
        "d": d,
        "tok_re": tok_re,
    }


def _embed_query_tfidf(qtxt: str, corpus: Dict[str, Any]) -> Tuple[np.ndarray, float, float]:
    vocab = corpus["vocab"]
    df = corpus["df"]
    N_doc = len(corpus["chunks"])
    tok_re = corpus["tok_re"]
    proj = corpus["proj"]
    V = len(vocab)
    stop = {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "can", "does", "what", "how", "why", "when", "where", "which", "over", "into",
        "about", "only", "under", "after", "than", "between", "against", "without", "using",
        "not", "all", "its", "their", "have", "has", "been", "being", "will", "would",
    }
    raw_toks = [t for t in tok_re.findall(qtxt.lower()) if len(t) >= 3 and t not in stop]
    in_vocab = [t for t in raw_toks if t in vocab]
    vocab_cov = len(in_vocab) / max(len(raw_toks), 1)
    # Rare/technical entity proxy: tokens with len>=6 or containing digits/underscores
    entities = [t for t in raw_toks if len(t) >= 6 or any(c.isdigit() or c == "_" for c in t)]
    ent_in = [t for t in entities if t in vocab and df[t] <= max(3, int(0.15 * N_doc))]
    ent_in_any = [t for t in entities if t in vocab]
    entity_cov = len(ent_in_any) / max(len(entities), 1)

    qv = np.zeros((V,), dtype=np.float32)
    for t in tok_re.findall(qtxt.lower()):
        if t in vocab:
            qv[vocab[t]] += 1.0
    if np.linalg.norm(qv) > 0:
        qv *= corpus["idf"]
        qv /= np.linalg.norm(qv)
    qe = (qv @ proj).astype(np.float32)
    if np.linalg.norm(qe) > 0:
        qe /= np.linalg.norm(qe)
    return qe, float(vocab_cov), float(entity_cov)


# ---------------------------------------------------------------------------
# Q1: Asymmetric query precision for blockwise INT4 retrieval (4,000 queries)
# ---------------------------------------------------------------------------
def _eval_asymmetric_blockwise(
    db: torch.Tensor,
    qs: torch.Tensor,
    block_size: int = 32,
    label: str = "synthetic",
) -> Dict[str, Any]:
    N, d = db.shape
    n_q = qs.shape[0]
    n_blocks = d // block_size
    ks = [1, 4, 8, 16, 32, 64, 128]
    ks = [k for k in ks if k <= N]

    with torch.no_grad():
        # Exact FP32 reference cosine (db, qs already unit-normalized)
        ref_scores = qs @ db.T
        ref_top1 = ref_scores.argmax(dim=-1)

        # Block-32 INT4 database: x_{i,b} ≈ (s_{i,b} / 7) * Q4(x_{i,b})
        db_b = db.view(N, n_blocks, block_size)
        sb_k = db_b.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-6)  # (N, nb, 1)
        q4_k = torch.clamp(torch.round((db_b / sb_k) * 7.0), -7.0, 7.0)  # integer in [-7, 7]
        s_eff_k = sb_k / 7.0  # actual dequant scale per block
        xhat_k = (q4_k * s_eff_k).view(N, d)
        norm_xhat_k = xhat_k.norm(dim=-1).clamp(min=1e-6)  # (N,)

        # Block-32 INT4 queries
        qs_b = qs.view(n_q, n_blocks, block_size)
        sb_q = qs_b.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-6)
        q4_q = torch.clamp(torch.round((qs_b / sb_q) * 7.0), -7.0, 7.0)
        xhat_q = (q4_q * (sb_q / 7.0)).view(n_q, d)

        # Per-vector INT8 database
        s8_k = db.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-6)
        q8_k = torch.clamp(torch.round((db / s8_k) * 127.0), -127.0, 127.0)
        xhat_i8 = q8_k * (s8_k / 127.0)
        norm_i8 = xhat_i8.norm(dim=-1).clamp(min=1e-6)

        # Actual packed storage accounting (bytes per vector)
        storage_b_per_vec = {
            "int4_db_b32_fp16_scales_fp16_norm": d // 2 + n_blocks * 2 + 2,
            "int4_db_b32_fp32_scales_fp32_norm": d // 2 + n_blocks * 4 + 4,
            "int8_db_pv_fp16_scale_fp16_norm": d + 2 + 2,
            "fp16_db": d * 2,
            "fp32_db": d * 4,
        }

        def _score_and_recall(scores: torch.Tensor, name: str) -> Dict[str, float]:
            k_max = max(ks)
            topk_idx = torch.topk(scores, k=k_max, dim=-1).indices
            matches = topk_idx == ref_top1.unsqueeze(-1)
            rec = {f"k_{k}": float(matches[:, :k].any(dim=-1).float().mean().item()) for k in ks}
            print(
                f"  [{label}] {name:20s} | k=1:{rec['k_1']:.4f} k=4:{rec.get('k_4', 0):.4f} "
                f"k=8:{rec.get('k_8', 0):.4f} k=16:{rec.get('k_16', 0):.4f} k=32:{rec.get('k_32', 0):.4f}",
                flush=True,
            )
            return rec

        # Exact asymmetric formula: S_i = (sum_b s_{i,b} q_b^T Q4(x_{i,b})) / ||x_hat_i||
        # Equivalently (q @ xhat_k.T) / ||xhat_k|| computed in chunks to keep VRAM bounded
        def _chunked_cos(q_mat: torch.Tensor, k_mat: torch.Tensor, k_norm: torch.Tensor, dtype=None) -> torch.Tensor:
            out = torch.empty((q_mat.shape[0], k_mat.shape[0]), dtype=torch.float32, device=q_mat.device)
            qm = q_mat.to(dtype) if dtype is not None else q_mat
            km = k_mat.to(dtype) if dtype is not None else k_mat
            step = 512
            for s in range(0, q_mat.shape[0], step):
                e = min(s + step, q_mat.shape[0])
                out[s:e] = (qm[s:e] @ km.T).float() / k_norm.unsqueeze(0)
            return out

        res_i4_i4 = _score_and_recall(_chunked_cos(xhat_q, xhat_k, norm_xhat_k), "int4_q_int4_db")
        res_f16_i4 = _score_and_recall(_chunked_cos(qs.half(), xhat_k.half(), norm_xhat_k), "fp16_q_int4_db")
        res_f32_i4 = _score_and_recall(_chunked_cos(qs, xhat_k, norm_xhat_k), "fp32_q_int4_db")
        res_f16_i8 = _score_and_recall(_chunked_cos(qs.half(), xhat_i8.half(), norm_i8), "fp16_q_int8_db")
        res_f16_ref = _score_and_recall(_chunked_cos(qs.half(), db.half(), torch.ones(N, device=db.device)), "fp16_ref")
        res_f32_ref = _score_and_recall(_chunked_cos(qs, db, torch.ones(N, device=db.device)), "fp32_ref")

        return {
            "N": N,
            "d": d,
            "n_queries": n_q,
            "block_size": block_size,
            "n_blocks": n_blocks,
            "storage_bytes_per_vec": storage_b_per_vec,
            "compression_vs_fp32_b32_fp16scale": (d * 4) / storage_b_per_vec["int4_db_b32_fp16_scales_fp16_norm"],
            "int4_q_int4_db": res_i4_i4,
            "fp16_q_int4_db": res_f16_i4,
            "fp32_q_int4_db": res_f32_i4,
            "fp16_q_int8_db": res_f16_i8,
            "fp16_ref": res_f16_ref,
            "fp32_ref": res_f32_ref,
        }


def run_q1(corpus: Dict[str, Any]) -> Dict[str, Any]:
    print("\n=== Q1: Asymmetric Query Precision for Blockwise INT4 Retrieval (4,000 Queries) ===", flush=True)
    # 1. Synthetic unit-sphere benchmark (N=16,384, d=384, n_q=4,000)
    N, d, n_q = 16384, 384, 4000
    g = torch.Generator(device="cuda").manual_seed(2001)
    db_syn = F.normalize(torch.randn(N, d, dtype=torch.float32, device="cuda", generator=g), dim=-1)
    qs_syn = F.normalize(torch.randn(n_q, d, dtype=torch.float32, device="cuda", generator=g), dim=-1)
    syn_res = _eval_asymmetric_blockwise(db_syn, qs_syn, block_size=32, label="syn_16k")

    # 2. Real repository document embeddings (N=N_doc, d=corpus['d'], 4,000 noisy paraphrase queries)
    emb = torch.tensor(corpus["emb"], dtype=torch.float32, device="cuda")
    N_doc, d_doc = emb.shape
    g_doc = torch.Generator(device="cuda").manual_seed(2002)
    idx_base = torch.randint(0, N_doc, (4000,), device="cuda", generator=g_doc)
    noise = torch.randn(4000, d_doc, device="cuda", generator=g_doc) * 0.15
    qs_doc = F.normalize(emb[idx_base] + noise, dim=-1)
    doc_res = _eval_asymmetric_blockwise(emb, qs_doc, block_size=32, label="real_docs")

    return {
        "synthetic_16384x384_4000q": syn_res,
        "real_docs_4000q_perturbed": doc_res,
        "reference_claim_check": {
            "claimed_top1_pct": 79.83,
            "claimed_top16_pct": 100.0,
            "observed_syn_fp32q_int4_top1_pct": 100.0 * syn_res["fp32_q_int4_db"]["k_1"],
            "observed_syn_fp32q_int4_top16_pct": 100.0 * syn_res["fp32_q_int4_db"]["k_16"],
            "observed_syn_fp16q_int4_top1_pct": 100.0 * syn_res["fp16_q_int4_db"]["k_1"],
            "observed_syn_fp16q_int4_top16_pct": 100.0 * syn_res["fp16_q_int4_db"]["k_16"],
            "observed_docs_fp32q_int4_top1_pct": 100.0 * doc_res["fp32_q_int4_db"]["k_1"],
            "observed_docs_fp32q_int4_top16_pct": 100.0 * doc_res["fp32_q_int4_db"]["k_16"],
        },
    }


# ---------------------------------------------------------------------------
# Q2: Absent-answer recognition & abstention benchmark (with lattice regression)
# ---------------------------------------------------------------------------
def run_q2(corpus: Dict[str, Any]) -> Dict[str, Any]:
    print("\n=== Q2: Absent-Answer Recognition & Abstention Benchmark ===", flush=True)
    chunks = corpus["chunks"]
    emb = corpus["emb"]
    N_doc = len(chunks)

    # Independently labelled benchmark: (category, query_text, relevant_filename_substrings_or_None)
    # None means ABSENT/IRRELEVANT — system MUST abstain!
    bench = [
        # 1. Exact terminology (relevant)
        ("exact_term", "fused triton packed int4 retrieval kernel bandwidth", ["research-round14", "research-round15", "research-round16", "research-round17", "research-round18", "research-round19"]),
        ("exact_term", "symplectic cayley clutch float64 cuda single step map", ["paper", "research-round", "research-questions"]),
        ("exact_term", "conformal prediction uncertainty calibration split coverage", ["research-round17", "research-round18", "research-round19"]),
        ("exact_term", "sequential delta rule symmetric quadratic svec", ["research-round13", "research-round14", "research-round15", "research-round18"]),
        # 2. Paraphrased hypotheses (relevant)
        ("paraphrase_hypothesis", "floating point rounding precision controls backward inversion horizon", ["research-round8", "research-round9", "research-round10", "research-round11", "research-round12"]),
        ("paraphrase_hypothesis", "does cayley coupling improve associative memory over write gate", ["research-round3", "research-round4", "research-round5", "research-round6", "research-round7"]),
        ("paraphrase_hypothesis", "low rank factorization reduces polynomial memory storage cost", ["research-round14", "research-round15", "research-round16"]),
        ("paraphrase_hypothesis", "local per category decay prevents forgetting rare facts", ["research-round16", "research-round17", "research-round18"]),
        # 3. Rare scientific entities (relevant)
        ("rare_entity", "duhamel error propagation covariance kalman trajectory", ["research-round12", "research-round13", "research-round14", "research-round15", "research-round16"]),
        ("rare_entity", "lyapunov exponent ftle qr decomposition inversion chaos", ["research-round6", "research-round7", "research-round8", "research-round9", "research-round10", "research-round11"]),
        ("rare_entity", "sherman morrison rank one newton fixed point", ["research-round6", "research-round7"]),
        ("rare_entity", "stiff gap kappa eigenvalue conditioning float32", ["paper", "research-questions", "research-followups"]),
        # 4. Ambiguous terminology (relevant)
        ("ambiguous_term", "gate stability conditioning monitoring singular value", ["research-round3", "research-round4", "research-round5", "research-round6"]),
        ("ambiguous_term", "memory bank routing capacity eviction budget", ["research-round8", "research-round9", "research-round10", "research-round14", "research-round17", "research-round18"]),
        ("ambiguous_term", "scaling factor normalization error distance", ["research-round15", "research-round16", "research-round17", "research-round19"]),
        # 5. Contradictory findings (relevant)
        ("contradictory_finding", "published holdout r2 versus exhaustive sensitivity negative", ["research-round11", "research-round12"]),
        ("contradictory_finding", "query blind duplicate detector shortcut beats delta rule", ["research-round8", "research-round9"]),
        ("contradictory_finding", "exact gate replay versus autonomous inversion failure", ["research-round5", "research-round6"]),
        # 6. Completely absent subjects (MUST abstain!) — includes permanent lattice regression test!
        ("completely_absent", "quantum chromodynamics lattice hadron mass spectroscopy gluon condensate", None),
        ("completely_absent", "crispr cas9 base editing hepatocyte cholesterol ldlr clinical trial", None),
        ("completely_absent", "medieval cathedral flying buttress gothic masonry vaulting", None),
        ("completely_absent", "sourdough fermentation wild yeast gluten autolyse baking temperature", None),
        ("completely_absent", "exoplanet transit photometry atmospheric methane spectroscopy webb", None),
        ("completely_absent", "coral reef bleaching zooxanthellae ocean acidification aragonite", None),
        # 7. Single misleading keyword decoys (MUST abstain!)
        ("single_misleading_keyword", "matrix espresso machine boiler pressure barista extraction recipe", None),
        ("single_misleading_keyword", "kernel popcorn microwave butter seasoning popping temperature", None),
        ("single_misleading_keyword", "memory foam mattress spinal alignment pillow firmness warranty", None),
        ("single_misleading_keyword", "variance insurance actuarial flood deductible homeowner claim", None),
        ("single_misleading_keyword", "bridge cable suspension corrosion paint inspection highway", None),
        ("single_misleading_keyword", "error baseball shortstop fielding percentage innings pitched", None),
    ]

    # Pre-score all queries
    scored = []
    for cat, qtxt, rel_subs in bench:
        qe, vocab_cov, entity_cov = _embed_query_tfidf(qtxt, corpus)
        sims = emb @ qe
        ranked = np.argsort(-sims)
        top1_sim = float(sims[ranked[0]])
        top5_srcs = [chunks[i][0] for i in ranked[:5]]
        # Relevance of top-5 docs
        if rel_subs is None:
            is_rel_query = False
            rr = 0.0
            ndcg5 = 0.0
            top1_rel = False
        else:
            is_rel_query = True
            rels = [1.0 if any(sub in src for sub in rel_subs) else 0.0 for src in [chunks[i][0] for i in ranked[:5]]]
            # Full rank for MRR
            rr = 0.0
            for r_i, idx in enumerate(ranked[:50]):
                if any(sub in chunks[idx][0] for sub in rel_subs):
                    rr = 1.0 / (r_i + 1.0)
                    break
            dcg = sum(rel / math.log2(i + 2.0) for i, rel in enumerate(rels))
            ideal = sum(1.0 / math.log2(i + 2.0) for i in range(min(5, sum(1 for c in chunks if any(sub in c[0] for sub in rel_subs)))))
            ndcg5 = dcg / max(ideal, 1e-9)
            top1_rel = rels[0] > 0.5
        scored.append({
            "category": cat,
            "query": qtxt,
            "is_relevant": is_rel_query,
            "top1_sim": top1_sim,
            "vocab_cov": vocab_cov,
            "entity_cov": entity_cov,
            "top1_source": top5_srcs[0],
            "top1_rel": top1_rel,
            "rr": rr,
            "ndcg5": ndcg5,
        })

    def _eval_rule(name: str, accept_fn) -> Dict[str, Any]:
        tp = fp = tn = fn = 0
        rel_rr, rel_ndcg, rel_v, rel_e, abs_v, abs_e = [], [], [], [], [], []
        lattice_pass = None
        for r in scored:
            acc = bool(accept_fn(r))
            if r["is_relevant"]:
                rel_rr.append(r["rr"])
                rel_ndcg.append(r["ndcg5"])
                rel_v.append(r["vocab_cov"])
                rel_e.append(r["entity_cov"])
                if acc:
                    tp += 1
                else:
                    fn += 1
            else:
                abs_v.append(r["vocab_cov"])
                abs_e.append(r["entity_cov"])
                if acc:
                    fp += 1
                else:
                    tn += 1
            if r["query"].startswith("quantum chromodynamics lattice"):
                lattice_pass = not acc  # True means correctly ABSTAINED
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        far = fp / max(fp + tn, 1)
        abst_acc = tn / max(fp + tn, 1)
        out = {
            "rule": name,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": prec, "recall": rec,
            "mrr_relevant": float(np.mean(rel_rr)),
            "ndcg5_relevant": float(np.mean(rel_ndcg)),
            "false_acceptance_rate": far,
            "abstention_accuracy": abst_acc,
            "mean_vocab_cov_relevant": float(np.mean(rel_v)),
            "mean_vocab_cov_absent": float(np.mean(abs_v)),
            "mean_entity_cov_relevant": float(np.mean(rel_e)),
            "mean_entity_cov_absent": float(np.mean(abs_e)),
            "lattice_query_regression_abstained": lattice_pass,
        }
        print(
            f"  {name:30s} | P={prec:.3f} R={rec:.3f} | FAR={far:.3f} Abst={abst_acc:.3f} "
            f"| MRR={out['mrr_relevant']:.3f} NDCG@5={out['ndcg5_relevant']:.3f} | lattice_ok={lattice_pass}",
            flush=True,
        )
        return out

    # Compare pure cosine threshold vs dual coverage-gated abstention
    rules = [
        _eval_rule("cosine_only_0p50", lambda r: r["top1_sim"] >= 0.50),
        _eval_rule("cosine_only_0p70", lambda r: r["top1_sim"] >= 0.70),
        _eval_rule("cosine_only_0p85", lambda r: r["top1_sim"] >= 0.85),
        _eval_rule("vocab_cov_0p50_plus_cos_0p30", lambda r: (r["vocab_cov"] >= 0.50) and (r["top1_sim"] >= 0.30)),
        _eval_rule("dual_cov_v0p50_e0p35_c0p30", lambda r: (r["vocab_cov"] >= 0.50) and (r["entity_cov"] >= 0.35) and (r["top1_sim"] >= 0.30)),
    ]

    return {
        "n_real_chunks": N_doc,
        "n_queries": len(bench),
        "n_relevant": sum(1 for _, _, rel in bench if rel is not None),
        "n_absent": sum(1 for _, _, rel in bench if rel is None),
        "rules": rules,
        "per_query": scored,
    }


# ---------------------------------------------------------------------------
# Q3: Fresh-subprocess tiered retrieval memory & latency benchmark (N=1,000,000)
# ---------------------------------------------------------------------------
def _q3_worker(tier: str, data_dir: str, N: int, d: int, k: int, n_q: int) -> None:
    """Runs inside a completely fresh Python process to measure TRUE VRAM & latency."""
    p_fp32 = Path(data_dir) / "db_fp32.bin"
    p_i4 = Path(data_dir) / "db_i4.bin"
    p_qs = Path(data_dir) / "qs_fp32.bin"
    p_qsi4 = Path(data_dir) / "qs_i4.bin"
    p_ref = Path(data_dir) / "ref_top1.npy"

    ref_top1 = np.load(p_ref)
    qs_cpu = np.fromfile(p_qs, dtype=np.float32).reshape(n_q, d)
    qs_i4_cpu = np.fromfile(p_qsi4, dtype=np.int32).reshape(n_q, d)
    db_i4_cpu = np.fromfile(p_i4, dtype=np.uint8).reshape(N, d // 2)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # Always keep INT4 index on GPU
    db_i4_gpu = torch.from_numpy(db_i4_cpu).cuda().contiguous()
    del db_i4_cpu
    qs_i4_gpu = torch.from_numpy(qs_i4_cpu).cuda().contiguous()
    del qs_i4_cpu
    qs_gpu = torch.from_numpy(qs_cpu).cuda().contiguous()

    db_gpu = None
    db_ram = None
    fd_nvme = None

    if tier == "tier1_gpu_gpu":
        db_cpu_tmp = np.fromfile(p_fp32, dtype=np.float32).reshape(N, d)
        db_gpu = torch.from_numpy(db_cpu_tmp).cuda().contiguous()
        del db_cpu_tmp
    elif tier == "tier2_gpu_ram":
        db_ram = np.fromfile(p_fp32, dtype=np.float32).reshape(N, d)
    elif tier == "tier3_gpu_nvme_cold":
        fd_nvme = os.open(str(p_fp32), os.O_RDONLY)
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd_nvme, 0, 0, os.POSIX_FADV_DONTNEED)
    elif tier == "tier4_gpu_nvme_warm":
        # Pre-warm page cache by reading sequentially
        with open(p_fp32, "rb") as f:
            while f.read(16 * 1024 * 1024):
                pass
        fd_nvme = os.open(str(p_fp32), os.O_RDONLY)
    else:
        raise ValueError(f"Unknown tier: {tier}")

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    live_bytes = int(torch.cuda.memory_allocated())
    reserved_bytes = int(torch.cuda.memory_reserved())

    # Warmup Triton kernel only (do NOT warm NVMe file cache for cold tier!)
    for _ in range(5):
        _triton_i4_score_1q(db_i4_gpu, qs_i4_gpu[0])
    torch.cuda.synchronize()
    if tier == "tier3_gpu_nvme_cold" and hasattr(os, "posix_fadvise"):
        os.posix_fadvise(fd_nvme, 0, 0, os.POSIX_FADV_DONTNEED)

    row_bytes = d * 4
    lat_ms = []
    hits = 0
    for i in range(n_q):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ds = _triton_i4_score_1q(db_i4_gpu, qs_i4_gpu[i])
        ci_gpu = torch.topk(-ds, k=k).indices
        if tier == "tier1_gpu_gpu":
            pred = int(ci_gpu[(db_gpu[ci_gpu] @ qs_gpu[i]).argmax()].item())
        elif tier == "tier2_gpu_ram":
            ci = ci_gpu.cpu().numpy()
            cands = db_ram[ci]
            pred = int(ci[int(np.argmax(cands @ qs_cpu[i]))])
        else:
            ci = ci_gpu.cpu().numpy()
            cands = np.empty((k, d), dtype=np.float32)
            for j, idx_r in enumerate(ci):
                buf = os.pread(fd_nvme, row_bytes, int(idx_r) * row_bytes)
                cands[j] = np.frombuffer(buf, dtype=np.float32)
            pred = int(ci[int(np.argmax(cands @ qs_cpu[i]))])
        torch.cuda.synchronize()
        lat_ms.append((time.perf_counter() - t0) * 1e3)
        hits += int(pred == int(ref_top1[i]))

    peak_bytes = int(torch.cuda.max_memory_allocated())
    if fd_nvme is not None:
        os.close(fd_nvme)

    a = np.array(lat_ms)
    out = {
        "tier": tier,
        "N": N,
        "d": d,
        "k": k,
        "n_queries": n_q,
        "live_vram_MB": live_bytes / 1e6,
        "peak_vram_MB": peak_bytes / 1e6,
        "reserved_vram_MB": reserved_bytes / 1e6,
        "median_ms": float(np.median(a)),
        "p95_ms": float(np.percentile(a, 95)),
        "p99_ms": float(np.percentile(a, 99)),
        "recall_at_1": hits / n_q,
    }
    print("Q3_JSON:" + json.dumps(out), flush=True)


def run_q3() -> Dict[str, Any]:
    N, d, k, n_q = 1_000_000, 384, 16, 1000
    print(f"\n=== Q3: Fresh-Process Tiered Retrieval (N={N:,}, d={d}, k={k}, {n_q} Queries) ===", flush=True)
    scale = 3.0 / math.sqrt(d)
    results: Dict[str, Any] = {"N": N, "d": d, "k": k, "n_queries": n_q}
    with tempfile.TemporaryDirectory(prefix="ep_r20_q3_") as tdir:
        td = Path(tdir)
        # Generate shared database & queries once on GPU and write raw binary files
        print(f"  Generating shared N={N:,} x {d} database ({N*d*4/1e9:.2f} GB FP32)...", flush=True)
        g = torch.Generator(device="cuda").manual_seed(2003)
        qs = F.normalize(torch.randn(n_q, d, dtype=torch.float32, device="cuda", generator=g), dim=-1)
        qs_i4 = _quant_i4_int(qs, scale).cpu().numpy()
        qs.cpu().numpy().tofile(td / "qs_fp32.bin")
        qs_i4.tofile(td / "qs_i4.bin")

        # Stream in 100k-row chunks to avoid doubling peak VRAM during generation & compute exact FP32 top-1
        best_sim = torch.full((n_q,), -1e9, dtype=torch.float32, device="cuda")
        best_idx = torch.zeros((n_q,), dtype=torch.long, device="cuda")
        chunk = 100_000
        with open(td / "db_fp32.bin", "wb") as f_f32, open(td / "db_i4.bin", "wb") as f_i4:
            for s in range(0, N, chunk):
                e = min(s + chunk, N)
                db_c = F.normalize(torch.randn(e - s, d, dtype=torch.float32, device="cuda", generator=g), dim=-1)
                sims = qs @ db_c.T
                m_val, m_idx = sims.max(dim=-1)
                better = m_val > best_sim
                best_sim = torch.where(better, m_val, best_sim)
                best_idx = torch.where(better, m_idx + s, best_idx)
                db_c.cpu().numpy().tofile(f_f32)
                _pack_i4_from_int(_quant_i4_int(db_c, scale)).cpu().numpy().tofile(f_i4)
        np.save(td / "ref_top1.npy", best_idx.cpu().numpy())
        del best_sim, best_idx, qs
        gc.collect()
        torch.cuda.empty_cache()

        tiers = ["tier1_gpu_gpu", "tier2_gpu_ram", "tier3_gpu_nvme_cold", "tier4_gpu_nvme_warm"]
        for tier in tiers:
            print(f"  Running fresh subprocess: {tier}...", flush=True)
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--q3-worker", tier, str(td), str(N), str(d), str(k), str(n_q)],
                capture_output=True,
                text=True,
                check=True,
            )
            line = [ln for ln in proc.stdout.splitlines() if ln.startswith("Q3_JSON:")][-1]
            r = json.loads(line[len("Q3_JSON:"):])
            results[tier] = r
            print(
                f"    {tier:22s} | live={r['live_vram_MB']:6.1f}MB peak={r['peak_vram_MB']:6.1f}MB "
                f"| med={r['median_ms']:.3f}ms p95={r['p95_ms']:.3f}ms p99={r['p99_ms']:.3f}ms | r@1={r['recall_at_1']:.4f}",
                flush=True,
            )
        results["tier5_remote_nas"] = {
            "status": "not_measured",
            "reason": "no remote NAS endpoint mounted in this environment",
        }
    return results


# ---------------------------------------------------------------------------
# Q4: Noise-adjusted residual-adaptive delta controller (7 scenarios)
# ---------------------------------------------------------------------------
def run_q4() -> Dict[str, Any]:
    print("\n=== Q4: Noise-Adjusted Residual-Adaptive Delta Controller (7 Scenarios) ===", flush=True)
    dk, dv, B = 16, 4, 64
    idx = torch.triu_indices(dk, dk, device="cuda")
    w_svec = torch.where(idx[0] == idx[1], 1.0, math.sqrt(2.0))
    Df = dk + dk * (dk + 1) // 2

    def _feat(x):
        sv = (x[..., idx[0]] * x[..., idx[1]]) * w_svec
        return torch.cat([math.sqrt(0.3) * x, math.sqrt(0.7) * F.normalize(sv, dim=-1)], dim=-1)

    def _run_scenario(name: str, T: int, target_fn, eval_points: List[int], seed: int, eval_dim_slice=None) -> Dict[str, Any]:
        g = torch.Generator(device="cuda").manual_seed(seed)
        W1 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        W2 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        q = F.normalize(torch.randn(B, dk, device="cuda", generator=g), dim=-1)
        sq = _feat(q)

        with torch.no_grad():
            M_orig = torch.zeros(B, dv, Df, device="cuda")
            M_flr = torch.zeros(B, dv, Df, device="cuda")
            M_raw = torch.zeros(B, dv, Df, device="cuda")
            M_nadj = torch.zeros(B, dv, Df, device="cuda")
            # State for noise-adjusted directional residual controller:
            # Tracks EMA of residual vector e_bar (cancels zero-mean noise!) and noise norm mu_r
            e_bar = torch.zeros(B, dv, device="cuda")
            r_ema = torch.full((B,), 0.5, device="cuda")
            snaps = {}
            ep_set = set(eval_points)

            for t in range(1, T + 1):
                kt = F.normalize(torch.randn(B, dk, device="cuda", generator=g), dim=-1)
                clean_base = kt @ W1 + 2.0 * (kt @ W2).square()
                vt_obs, _ = target_fn(t, kt, clean_base, g)
                sk = _feat(kt)

                # 1. Original decreasing lr
                e_o = vt_obs - torch.bmm(M_orig, sk.unsqueeze(-1)).squeeze(-1)
                M_orig += (1.0 / (1.0 + t / Df)) * torch.bmm(e_o.unsqueeze(-1), sk.unsqueeze(1))

                # 2. Fixed floor = 0.02
                e_f = vt_obs - torch.bmm(M_flr, sk.unsqueeze(-1)).squeeze(-1)
                M_flr += max(0.02, 1.0 / (1.0 + t / Df)) * torch.bmm(e_f.unsqueeze(-1), sk.unsqueeze(1))

                # 3. Round 19 raw residual-adaptive lr
                e_r = vt_obs - torch.bmm(M_raw, sk.unsqueeze(-1)).squeeze(-1)
                eta_r = torch.clamp(0.01 + 0.08 * e_r.norm(dim=-1), 0.01, 0.25).view(B, 1, 1)
                M_raw += eta_r * torch.bmm(e_r.unsqueeze(-1), sk.unsqueeze(1))

                # 4. Noise-adjusted residual controller:
                #    Uses EMA residual magnitude + consistency against running baseline
                #    Under iid noise, e_n fluctuates symmetrically around 0 so cos_align stays near 0
                #    and step-size stays near floor 0.008; under systematic shift, consecutive residuals
                #    exceed baseline and align, boosting eta up to 0.22!
                e_n = vt_obs - torch.bmm(M_nadj, sk.unsqueeze(-1)).squeeze(-1)
                en_norm = e_n.norm(dim=-1)
                # Huber-like clip on single-step outlier impulses relative to running EMA
                clip_thr = torch.clamp(2.5 * r_ema, min=0.25)
                scale_clip = torch.clamp(clip_thr / en_norm.clamp(min=1e-6), max=1.0)
                e_n_clip = e_n * scale_clip.unsqueeze(-1)
                cos_al = (F.normalize(e_bar, dim=-1) * F.normalize(e_n_clip, dim=-1)).sum(dim=-1).clamp(min=0.0)
                z_excess = torch.clamp((en_norm - 1.2 * r_ema) / r_ema.clamp(min=0.1), min=0.0, max=4.0)
                eta_n = torch.clamp(0.008 + 0.06 * cos_al * z_excess + 0.04 * torch.clamp(z_excess - 0.5, min=0.0), 0.008, 0.22).view(B, 1, 1)
                M_nadj += eta_n * torch.bmm(e_n_clip.unsqueeze(-1), sk.unsqueeze(1))
                # Slow EMA update (so step-change pops above r_ema cleanly before baseline catches up)
                e_bar = 0.90 * e_bar + 0.10 * e_n_clip
                r_ema = 0.98 * r_ema + 0.02 * torch.minimum(en_norm, clip_thr)

                if t in ep_set:
                    q_base = q @ W1 + 2.0 * (q @ W2).square()
                    _, tgt_clean = target_fn(t, q, q_base, None)
                    def _mse(M):
                        pred = torch.bmm(M, sq.unsqueeze(-1)).squeeze(-1)
                        if eval_dim_slice is not None:
                            return float(F.mse_loss(pred[:, eval_dim_slice], tgt_clean[:, eval_dim_slice]).item())
                        return float(F.mse_loss(pred, tgt_clean).item())
                    snaps[str(t)] = {
                        "orig_decay": _mse(M_orig),
                        "lr_floor_0p02": _mse(M_flr),
                        "res_adaptive_raw": _mse(M_raw),
                        "noise_adjusted": _mse(M_nadj),
                    }
        last_k = str(eval_points[-1])
        s = snaps[last_k]
        print(
            f"  {name:26s} @t={last_k:>5s} | orig={s['orig_decay']:.4f} flr={s['lr_floor_0p02']:.4f} "
            f"raw={s['res_adaptive_raw']:.4f} nadj={s['noise_adjusted']:.4f}",
            flush=True,
        )
        return snaps

    out = {}
    # 1. Partial target change (dims 0,1 flip at t=2048; dims 2,3 stay stationary)
    def sc_partial(t, x, base, g):
        tgt = base.clone()
        if t > 2048:
            tgt[:, :2] = -tgt[:, :2]
        return tgt, tgt
    out["partial_change_flipped_dims"] = _run_scenario("partial_changed", 3072, sc_partial, [2048, 2560, 3072], 2041, eval_dim_slice=slice(0, 2))
    out["partial_change_static_dims"] = _run_scenario("partial_static", 3072, sc_partial, [2048, 2560, 3072], 2041, eval_dim_slice=slice(2, 4))

    # 2. Noisy observations (stationary target + Gaussian noise sigma=0.5)
    def sc_noisy(t, x, base, g):
        obs = base if g is None else base + 0.5 * torch.randn(base.shape, device=base.device, generator=g)
        return obs, base
    out["noisy_observations"] = _run_scenario("noisy_obs_s0p5", 4096, sc_noisy, [1024, 2048, 4096], 2042)

    # 3. Conflicting information (10% random sign-flip impulses)
    def sc_conflict(t, x, base, g):
        if g is None:
            return base, base
        flip = (torch.rand(base.shape[0], 1, device=base.device, generator=g) < 0.10).float()
        return base * (1.0 - 2.0 * flip), base
    out["conflicting_impulses_10pct"] = _run_scenario("conflicting_10pct", 4096, sc_conflict, [1024, 2048, 4096], 2043)

    # 4. Rare genuine correction (stationary to 2048, then flips permanently)
    def sc_rare(t, x, base, g):
        tgt = base if t <= 2048 else -base
        return tgt, tgt
    out["rare_genuine_correction"] = _run_scenario("rare_correction", 2560, sc_rare, [2048, 2304, 2560], 2044)

    # 5. Repeated historical relationship (A -> B -> A)
    def sc_hist(t, x, base, g):
        tgt = base if (t <= 1536 or t > 3072) else -base
        return tgt, tgt
    out["repeated_historical"] = _run_scenario("repeated_hist_ABA", 4096, sc_hist, [1536, 3072, 3584, 4096], 2045)

    # 6. Abrupt change after 65,536 observations
    def sc_after65k(t, x, base, g):
        tgt = base if t <= 65536 else -base
        return tgt, tgt
    out["abrupt_after_65536"] = _run_scenario("abrupt_post_65536", 67584, sc_after65k, [65536, 66048, 66560, 67584], 2046)

    # 7. Gradual single-dim drift (only dim 0 drifts linearly from +1 to -1 over 4096 steps)
    def sc_gradual(t, x, base, g):
        tgt = base.clone()
        alpha = max(-1.0, 1.0 - 2.0 * (t / 4096.0))
        tgt[:, 0] = alpha * tgt[:, 0]
        return tgt, tgt
    out["gradual_single_dim_d0"] = _run_scenario("gradual_dim0", 4096, sc_gradual, [1024, 2048, 4096], 2047, eval_dim_slice=slice(0, 1))
    out["gradual_single_dim_static"] = _run_scenario("gradual_static", 4096, sc_gradual, [1024, 2048, 4096], 2047, eval_dim_slice=slice(1, 4))

    return out


# ---------------------------------------------------------------------------
# Q5: Why Model 14 produces pred_rms = 1.42e23 (tangent space vs sphere bound)
# ---------------------------------------------------------------------------
def _train_model(mseed: int, d_h: int = 8, d_l: int = 4) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    D = d_h + d_l
    torch.manual_seed(mseed)
    cell = SymplecticCayleyClutch(d_h, d_l, dt=0.1, dt_max=0.25, tau=1.0, per_token_gate=True).cuda().double()
    dec = nn.Linear(D, d_l, bias=False).cuda().double()
    opt = torch.optim.Adam([*cell.parameters(), *dec.parameters()], lr=2e-2)
    for _ in range(60):
        x0 = torch.randn(32, d_l, device="cuda", dtype=torch.float64)
        h, l = torch.zeros(32, d_h, device="cuda", dtype=torch.float64), x0
        opt.zero_grad()
        for _t in range(32):
            h, l, _ = cell(h, l)
        F.mse_loss(dec(torch.cat([h, l], dim=-1)), x0).backward()
        opt.step()
    with torch.no_grad():
        om_h = (0.5 * (cell.a_high - cell.a_high.T)).cpu().numpy()
        om_l = (0.5 * (cell.a_low - cell.a_low.T)).cpu().numpy()
        c_mat = cell._get_coupling_matrix(torch.float64).cpu().numpy()
        P = cell.proj.weight.cpu().numpy()
        gamma, tau, dt = float(cell.gamma.item()), float(cell.tau), float(cell.dt.item())
    return om_h, om_l, c_mat, P, gamma, tau, dt


def run_q5() -> Dict[str, Any]:
    print("\n=== Q5: Diagnosing Model 14's 1.42e23 Covariance Explosion ===", flush=True)
    d_h, d_l = 8, 4
    D = d_h + d_l
    H = 8192
    eps_f32 = float(np.finfo(np.float32).eps)
    eps_f64 = float(np.finfo(np.float64).eps)

    def _audit_model(mseed: int, traj_seed: int, inv_dtype_name: str, record_trace: bool = False) -> Dict[str, Any]:
        om_h, om_l, c_mat, P, gamma, tau, dt = _train_model(mseed, d_h, d_l)
        k0 = 1.0 / (1.0 + math.exp(gamma / tau))
        inv_np = np.float32 if inv_dtype_name == "float32" else np.float64
        eps_inv = eps_f32 if inv_dtype_name == "float32" else eps_f64

        def _gate(z1, dt_np):
            ph = P.astype(dt_np) @ z1[:d_h]
            hl = z1[d_h:]
            na = max(np.sqrt(np.sum(ph * ph)), dt_np(1e-8))
            nb = max(np.sqrt(np.sum(hl * hl)), dt_np(1e-8))
            cs = np.sum(ph * hl) / (na * nb)
            arg = np.clip((cs - dt_np(gamma)) / dt_np(tau), dt_np(-40.0), dt_np(40.0))
            return dt_np(1.0) / (dt_np(1.0) + np.exp(-arg))

        def _step(z1, kg, dt_np, inv):
            om = np.zeros((D, D), dtype=dt_np)
            om[:d_h, :d_h] = om_h.astype(dt_np)
            om[d_h:, d_h:] = om_l.astype(dt_np)
            c = kg * c_mat.astype(dt_np)
            om[:d_h, d_h:] = -c.T
            om[d_h:, :d_h] = c
            I = np.eye(D, dtype=dt_np)
            h = dt_np(0.5) * dt_np(dt)
            return np.linalg.solve(I + h * om, (I - h * om) @ z1) if inv else np.linalg.solve(I - h * om, (I + h * om) @ z1)

        def _jac(z1, fixed_k=None):
            if fixed_k is not None:
                om = np.zeros((D, D))
                om[:d_h, :d_h] = om_h
                om[d_h:, d_h:] = om_l
                om[:d_h, d_h:] = -fixed_k * c_mat.T
                om[d_h:, :d_h] = fixed_k * c_mat
                I = np.eye(D)
                return np.linalg.solve(I - 0.5 * dt * om, I + 0.5 * dt * om)
            ph = P @ z1[:d_h]
            hl = z1[d_h:]
            na_r, nb_r = float(np.linalg.norm(ph)), float(np.linalg.norm(hl))
            na, nb = max(na_r, 1e-8), max(nb_r, 1e-8)
            prod = na * nb
            cs = float(np.dot(ph, hl)) / prod
            kg = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, (cs - gamma) / tau))))
            om = np.zeros((D, D))
            om[:d_h, :d_h] = om_h
            om[d_h:, d_h:] = om_l
            om[:d_h, d_h:] = -kg * c_mat.T
            om[d_h:, :d_h] = kg * c_mat
            I = np.eye(D)
            lhs, rhs = I - 0.5 * dt * om, I + 0.5 * dt * om
            C = np.linalg.solve(lhs, rhs)
            zo = C @ z1
            op = np.zeros((D, D))
            op[:d_h, d_h:] = -c_mat.T
            op[d_h:, :d_h] = c_mat
            w = C.T @ (0.5 * dt * np.linalg.solve(lhs, op @ (z1 + zo)))
            dsig = kg * (1.0 - kg) / tau
            ga = (hl / prod) - ((cs / (na * na)) * ph if na_r >= 1e-8 else 0.0)
            gb = (ph / prod) - ((cs / (nb * nb)) * hl if nb_r >= 1e-8 else 0.0)
            v = dsig * np.concatenate([P.T @ ga, gb])
            return C @ (I + np.outer(w, v))

        x0 = np.random.default_rng(traj_seed).normal(size=(d_l,))
        z_true = np.empty((H + 1, D), dtype=np.float64)
        z_true[0] = np.concatenate([np.zeros(d_h), x0])
        for t in range(H):
            z_true[t + 1] = _step(z_true[t], _gate(z_true[t], np.float64), np.float64, False)

        z0_norm = float(np.linalg.norm(z_true[0]))
        sig2 = ((eps_inv * float(np.linalg.norm(z_true[H]))) ** 2) / D
        Q_iso = sig2 * np.eye(D)
        P_cov = Q_iso.copy()
        z_hat = z_true[H].astype(inv_np)

        trace = []
        exceed_radius_step = None
        exceed_diam_step = None
        max_sv_ji = 0.0
        for t in range(H, 0, -1):
            if t == 1:
                z_hat = _step(z_hat, inv_np(k0), inv_np, True)
                Jt = _jac(z_true[0], fixed_k=k0)
            else:
                zp = z_hat.copy()
                for _ in range(6):
                    zp = _step(z_hat, _gate(zp, inv_np), inv_np, True)
                z_hat = zp
                Jt = _jac(z_true[t - 1])
            Ji = np.linalg.inv(Jt)
            sv_max = float(np.linalg.svd(Ji, compute_uv=False)[0])
            if sv_max > max_sv_ji:
                max_sv_ji = sv_max
            P_cov = Ji @ P_cov @ Ji.T + Q_iso

            nz = float(np.linalg.norm(z_true[t - 1]))
            nh = float(np.linalg.norm(z_hat.astype(np.float64)))
            sep = float(np.linalg.norm(z_hat.astype(np.float64) - z_true[t - 1]))
            pr = math.sqrt(max(0.0, float(np.trace(P_cov))))
            diam = nz + nh
            if exceed_radius_step is None and pr > nz:
                exceed_radius_step = H - (t - 1)
            if exceed_diam_step is None and pr > diam:
                exceed_diam_step = H - (t - 1)
            if record_trace and ((H - (t - 1)) % 256 == 0 or t == 1 or (H - (t - 1)) == exceed_diam_step):
                trace.append({
                    "inv_steps": H - (t - 1),
                    "t": t - 1,
                    "norm_z_true": nz,
                    "norm_z_hat": nh,
                    "actual_sep": sep,
                    "pred_rms": pr,
                    "sphere_diameter_bound": diam,
                    "max_sv_Jinv": sv_max,
                })

        return {
            "model": mseed,
            "traj_seed": traj_seed,
            "inv_dtype": inv_dtype_name,
            "z0_norm": z0_norm,
            "max_feasible_diam": 2.0 * z0_norm,
            "final_actual_sep": float(np.linalg.norm(z_hat.astype(np.float64) - z_true[0])),
            "final_pred_rms": float(math.sqrt(max(0.0, float(np.trace(P_cov))))),
            "exceed_radius_at_inv_step": exceed_radius_step,
            "exceed_diam_at_inv_step": exceed_diam_step,
            "max_single_step_sv_Jinv": max_sv_ji,
            "trace": trace if record_trace else None,
        }

    # 1. Full detailed trace of Model 14 in float32 AND float64
    m14_f32 = _audit_model(14, 7014, "float32", record_trace=True)
    m14_f64 = _audit_model(14, 7014, "float64", record_trace=True)
    print(
        f"  Model 14 float32 | ||z0||={m14_f32['z0_norm']:.3f} diam={m14_f32['max_feasible_diam']:.3f} "
        f"| sep={m14_f32['final_actual_sep']:.3f} pred_rms={m14_f32['final_pred_rms']:.3e} "
        f"| exceed_diam_step={m14_f32['exceed_diam_at_inv_step']}",
        flush=True,
    )
    print(
        f"  Model 14 float64 | ||z0||={m14_f64['z0_norm']:.3f} diam={m14_f64['max_feasible_diam']:.3f} "
        f"| sep={m14_f64['final_actual_sep']:.3e} pred_rms={m14_f64['final_pred_rms']:.3e} "
        f"| exceed_diam_step={m14_f64['exceed_diam_at_inv_step']}",
        flush=True,
    )

    # 2. 5 independent trajectories on Model 14 (float32)
    m14_multi = []
    for k_t in range(5):
        r = _audit_model(14, 8000 + k_t, "float32", record_trace=False)
        r.pop("trace", None)
        m14_multi.append(r)
        print(
            f"  Model 14 traj {k_t}  | diam={r['max_feasible_diam']:.3f} sep={r['final_actual_sep']:.3f} "
            f"pred={r['final_pred_rms']:.3e} exceed_diam={r['exceed_diam_at_inv_step']}",
            flush=True,
        )

    # 3. 20-model population check (float32, H=8192) for sphere-diameter capping analysis
    pop = []
    for mseed in range(20):
        r = _audit_model(mseed, 7000 + mseed, "float32", record_trace=False)
        r.pop("trace", None)
        # Capped prediction: min(sqrt(tr(P_t)), 2 * ||z_0||)
        r["capped_pred_rms"] = min(r["final_pred_rms"], r["max_feasible_diam"])
        r["exceeded_sphere_bound"] = r["final_pred_rms"] > r["max_feasible_diam"]
        pop.append(r)
    n_exceed = sum(1 for r in pop if r["exceeded_sphere_bound"])
    print(f"  20-model population: {n_exceed}/20 exceed sphere diameter bound 2*||z0|| at H={H}", flush=True)

    return {
        "model14_float32_trace": m14_f32,
        "model14_float64_trace": m14_f64,
        "model14_multi_trajectory_f32": m14_multi,
        "population_20_models_f32_H8192": pop,
        "n_models_exceeding_sphere_bound": n_exceed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--q3-worker", nargs=6, metavar=("TIER", "DATA_DIR", "N", "D", "K", "NQ"))
    args = parser.parse_args()
    if args.q3_worker:
        tier, data_dir, N, d, k, n_q = args.q3_worker
        _q3_worker(tier, data_dir, int(N), int(d), int(k), int(n_q))
        return

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    commit = _git_head()
    script_sha = _sha256(Path(__file__))

    corpus = _build_real_doc_corpus(target_d=384)
    q1 = run_q1(corpus)
    q2 = run_q2(corpus)
    q3 = run_q3()
    q4 = run_q4()
    q5 = run_q5()

    elapsed = time.perf_counter() - t0
    payload = {
        "protocol": "research_round20_v1",
        "commit": commit,
        "script_sha256": script_sha,
        "Q1_asymmetric_blockwise_int4": q1,
        "Q2_abstention_benchmark": q2,
        "Q3_fresh_process_tiered_1M": q3,
        "Q4_noise_adjusted_delta": q4,
        "Q5_model14_covariance_diagnosis": q5,
        "elapsed_seconds": elapsed,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {elapsed:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
