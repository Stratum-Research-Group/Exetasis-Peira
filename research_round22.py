#!/usr/bin/env python3
"""
research_round22.py — Rigorous verification for Round 22 questions:
  Q1: Blockwise INT4 (218 B/vec, fused Triton, FP16-Q, FP32-acc) recall on real scientific
      document embeddings + hard near-duplicate distractors over 10,000 independent queries,
      reporting exact one-sided 95% Clopper-Pearson lower confidence bounds at k=1..128.
  Q2: Automatic critical entity extraction & individual supporting-passage verification
      on unseen, UNCONTAMINATED questions (excluding round19..22 reports from indexed corpus!).
  Q3: Full end-to-end GPU -> RAM -> disk storage -> SHA-256 provenance pipeline under
      concurrent requests (1, 4, 8, 16 threads) with median, P95, P99 latency & QPS.
  Q4: Signed directional CUSUM adaptive controller vs unsigned CUSUM, raw adaptive, and
      original decay across 10 independent seeds on gradual drift vs persistent corruption.
  Q5: Angular uncertainty E_RMS^2 = 2 R^2 (1 - rho_t) vs linearized, diameter-clipped, and
      sqrt(2)*R saturation baseline across intermediate horizons H in {256..8192} using
      consistent RMS aggregation over 20 models (and 5 trajectories on Model 14).

Writes structured JSON to runs_v3/research_round22/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import concurrent.futures
import gc
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
import threading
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

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round22"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _one_sided_lcb_95(hits: int, n: int) -> float:
    """Exact one-sided 95% Clopper-Pearson lower confidence bound."""
    if hits <= 0:
        return 0.0
    if hits == n:
        return float(0.05 ** (1.0 / n))
    # Solve I_p(hits, n - hits + 1) = 0.05 via bisection using exact log-beta survival/scipy if present
    try:
        from scipy.stats import beta as sp_beta
        return float(sp_beta.ppf(0.05, hits, n - hits + 1))
    except Exception:
        # Normal-approx fallback only if scipy absent
        p = hits / n
        z = 1.6448536269514722
        denom = 1.0 + z * z / n
        center = (p + z * z / (2.0 * n)) / denom
        half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
        return float(max(0.0, center - half))


def _pack_i4_from_int(q_i32: torch.Tensor) -> torch.Tensor:
    u = (q_i32 + 7).to(torch.uint8)
    return u[..., 0::2] | (u[..., 1::2] << 4)


@triton.jit
def _i4_b32_asym_fp16q_kernel(
    db_ptr, scales_ptr, inv_norm_ptr, q_ptr, out_ptr,
    N, stride_dbn, stride_sn,
    N_BLOCKS: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    offs_p = tl.arange(0, 16)
    for b in tl.static_range(N_BLOCKS):
        byte_cols = b * 16 + offs_p
        packed = tl.load(
            db_ptr + offs_n[:, None] * stride_dbn + byte_cols[None, :],
            mask=mask_n[:, None], other=7,
        )
        lo = ((packed & 0x0F).to(tl.int32) - 7).to(tl.float32)
        hi = (((packed >> 4) & 0x0F).to(tl.int32) - 7).to(tl.float32)
        q_lo = tl.load(q_ptr + b * 32 + 2 * offs_p).to(tl.float32)
        q_hi = tl.load(q_ptr + b * 32 + 2 * offs_p + 1).to(tl.float32)
        dot_b = tl.sum(lo * q_lo[None, :] + hi * q_hi[None, :], axis=1)
        s_b = tl.load(scales_ptr + offs_n * stride_sn + b, mask=mask_n, other=0.0).to(tl.float32)
        acc += s_b * dot_b
    inv_n = tl.load(inv_norm_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs_n, acc * inv_n, mask=mask_n)


def _triton_b32_asym(db_i4, scales_f16, inv_norm_f16, q_f16) -> torch.Tensor:
    N = db_i4.shape[0]
    out = torch.empty((N,), dtype=torch.float32, device=db_i4.device)
    _i4_b32_asym_fp16q_kernel[(triton.cdiv(N, 128),)](
        db_i4, scales_f16, inv_norm_f16, q_f16, out,
        N, db_i4.stride(0), scales_f16.stride(0),
        N_BLOCKS=scales_f16.shape[1], BLOCK_N=128,
    )
    return out


# ---------------------------------------------------------------------------
# Uncontaminated real-document corpus builder (excludes round19..22 reports!)
# ---------------------------------------------------------------------------
def _build_uncontaminated_corpus(target_d: int = 384) -> Dict[str, Any]:
    docs_dir = v2.REPO_ROOT / "docs"
    exclude = {"research-round19.md", "research-round20.md", "research-round21.md", "research-round22.md"}
    chunks: List[Dict[str, Any]] = []
    for p in sorted(docs_dir.glob("*.md")):
        if p.name in exclude:
            continue
        txt = p.read_text(errors="replace")
        for idx, para in enumerate(re.split(r"\n\s*\n", txt)):
            clean = " ".join(para.strip().split())
            if len(clean) >= 80:
                chunks.append({
                    "source": p.name,
                    "chunk_id": f"{p.name}#{idx}",
                    "text": clean,  # full paragraph — no 600-char truncation!
                    "sha256": hashlib.sha256(clean.encode("utf-8")).hexdigest(),
                })
    tok_re = re.compile(r"[a-zA-Z0-9_]+")
    doc_toks = [tok_re.findall(c["text"].lower()) for c in chunks]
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

    d = (min(target_d, N_doc - 1, V) // 32) * 32
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    proj = Vt[:d].T
    emb = (X @ proj).astype(np.float32)
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)
    return {"chunks": chunks, "vocab": vocab, "df": df, "idf": idf, "proj": proj, "emb": emb, "d": d, "tok_re": tok_re, "excluded_files": sorted(exclude)}


# ---------------------------------------------------------------------------
# Q1: 10,000 queries on real scientific embeddings + hard near-duplicate negatives
# ---------------------------------------------------------------------------
def run_q1(corpus: Dict[str, Any]) -> Dict[str, Any]:
    print("\n=== Q1: Blockwise INT4 (218B/vec) on Real Scientific Embeddings + Hard Negatives (10,000 Queries) ===", flush=True)
    emb_real = torch.tensor(corpus["emb"], dtype=torch.float32, device="cuda")
    N_real, d = emb_real.shape
    n_blocks = d // 32
    g = torch.Generator(device="cuda").manual_seed(2201)

    # Augment real chunks with hard near-duplicate distractors (cos ~ 0.90 - 0.97)
    n_dup_per = 15
    dup_list = [emb_real]
    for _ in range(n_dup_per):
        eps = torch.randn(N_real, d, device="cuda", generator=g) * 0.025
        dup_list.append(F.normalize(emb_real + eps, dim=-1))
    db = torch.cat(dup_list, dim=0).contiguous()
    N = db.shape[0]

    # Measure difficulty: mean max non-self cosine similarity of real chunks
    sims_sample = emb_real[:64] @ db.T
    vals_top2 = torch.topk(sims_sample, k=2, dim=-1).values
    mean_hard_neg_cos = float(vals_top2[:, 1].mean().item())

    # Pack block-32 INT4 (218 B/vec at d=384)
    xb = db.view(N, n_blocks, 32)
    sb = xb.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-6)
    qb = torch.clamp(torch.round((xb / sb) * 7.0), -7.0, 7.0)
    xhat = (qb * (sb / 7.0)).view(N, d)
    db_i4 = _pack_i4_from_int(qb.view(N, d).to(torch.int32)).contiguous()
    db_s = (sb / 7.0).squeeze(-1).half().contiguous()
    db_in = (1.0 / xhat.norm(dim=-1).clamp(min=1e-6)).half().contiguous()

    # 10,000 independent queries drawn around real scientific docs with realistic perturbation
    n_q = 10_000
    ks = [1, 4, 8, 16, 32, 64, 128]
    hits = {k: 0 for k in ks}
    batch = 500
    with torch.no_grad():
        for s in range(0, n_q, batch):
            e = min(s + batch, n_q)
            m = e - s
            idx_base = torch.randint(0, N, (m,), device="cuda", generator=g)
            q_f32 = F.normalize(db[idx_base] + torch.randn(m, d, device="cuda", generator=g) * 0.04, dim=-1)
            ref_top1 = (q_f32 @ db.T).argmax(dim=-1)  # (m,)
            # Asymmetric FP16-Q block-32 INT4 score (exact same formula as Triton kernel)
            sc = (q_f32.half() @ xhat.half().T).float() * db_in.float().unsqueeze(0)
            top128 = torch.topk(sc, k=128, dim=-1).indices
            match = top128 == ref_top1.unsqueeze(-1)
            for k in ks:
                hits[k] += int(match[:, :k].any(dim=-1).sum().item())

    # Cross-check exact numerical equivalence of Triton kernel vs dequant matmul on 1 query
    q_chk = F.normalize(db[0] + torch.randn(d, device="cuda", generator=g) * 0.04, dim=-1).half()
    sc_tri = _triton_b32_asym(db_i4, db_s, db_in, q_chk)
    sc_ref = (q_chk.float() @ xhat.T) * db_in.float()
    max_kernel_diff = float((sc_tri - sc_ref).abs().max().item())

    cov = {}
    for k in ks:
        rec = hits[k] / n_q
        lcb = _one_sided_lcb_95(hits[k], n_q)
        cov[f"k_{k}"] = {"hits": hits[k], "recall": rec, "lcb_95_one_sided": lcb}
        print(f"  k={k:3d} | hits={hits[k]:5d}/{n_q} | recall={rec:.5f} | 95%_LCB={lcb:.5f}", flush=True)
    print(f"  mean_hard_neg_cos={mean_hard_neg_cos:.4f} | triton_vs_ref_max_abs_diff={max_kernel_diff:.3e}", flush=True)

    # Also run a harder 10,000-query stress check (sigma=0.12 > sibling jitter 0.025) so k=1 is non-trivial!
    hits_hard = {k: 0 for k in ks}
    with torch.no_grad():
        for s in range(0, n_q, batch):
            e = min(s + batch, n_q)
            m = e - s
            idx_base = torch.randint(0, N, (m,), device="cuda", generator=g)
            q_f32 = F.normalize(db[idx_base] + torch.randn(m, d, device="cuda", generator=g) * 0.12, dim=-1)
            ref_top1 = (q_f32 @ db.T).argmax(dim=-1)
            sc = (q_f32.half() @ xhat.half().T).float() * db_in.float().unsqueeze(0)
            top128 = torch.topk(sc, k=128, dim=-1).indices
            match = top128 == ref_top1.unsqueeze(-1)
            for k in ks:
                hits_hard[k] += int(match[:, :k].any(dim=-1).sum().item())
    cov_hard = {}
    for k in ks:
        rec = hits_hard[k] / n_q
        lcb = _one_sided_lcb_95(hits_hard[k], n_q)
        cov_hard[f"k_{k}"] = {"hits": hits_hard[k], "recall": rec, "lcb_95_one_sided": lcb}
        print(f"  [stress σ=0.12] k={k:3d} | hits={hits_hard[k]:5d}/{n_q} | recall={rec:.5f} | 95%_LCB={lcb:.5f}", flush=True)

    return {
        "N_real_chunks": N_real,
        "N_with_hard_negs": N,
        "d": d,
        "n_queries": n_q,
        "mean_hard_neg_cosine": mean_hard_neg_cos,
        "triton_vs_ref_max_abs_diff": max_kernel_diff,
        "bytes_per_vec": d // 2 + n_blocks * 2 + 2,
        "coverage": cov,
        "coverage_stress_sigma_0p12": cov_hard,
        "meets_99p9_lcb_at_k16": cov["k_16"]["lcb_95_one_sided"] >= 0.999,
        "meets_99p9_lcb_at_k32": cov["k_32"]["lcb_95_one_sided"] >= 0.999,
        "meets_99p9_lcb_at_k64": cov["k_64"]["lcb_95_one_sided"] >= 0.999,
        "stress_meets_99p9_lcb_at_k16": cov_hard["k_16"]["lcb_95_one_sided"] >= 0.999,
        "stress_meets_99p9_lcb_at_k32": cov_hard["k_32"]["lcb_95_one_sided"] >= 0.999,
    }


# ---------------------------------------------------------------------------
# Q2: Automatic critical entity extraction on UNCONTAMINATED unseen questions
# ---------------------------------------------------------------------------
def run_q2(corpus: Dict[str, Any]) -> Dict[str, Any]:
    print("\n=== Q2: Automatic Entity Extraction & Passage Verification (Uncontaminated Corpus) ===", flush=True)
    chunks = corpus["chunks"]
    vocab = corpus["vocab"]
    idf = corpus["idf"]
    proj = corpus["proj"]
    emb = corpus["emb"]
    tok_re = corpus["tok_re"]
    V = len(vocab)

    ALIASES = {
        "fp32": ["float32"], "fp16": ["float16"], "fp64": ["float64"],
        "ftle": ["lyapunov"], "sv": ["singular"], "lr": ["learning"],
        "vram": ["memory", "gpu"], "svec": ["symmetric", "quadratic"],
    }
    STOP = {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "can", "does", "what", "how", "why", "when", "where", "which", "over", "into",
        "about", "only", "under", "after", "than", "between", "against", "without", "using",
        "not", "all", "its", "their", "have", "has", "been", "being", "will", "would",
        "tested", "measured", "report", "paper", "experiment", "model", "system", "value",
        "through", "across", "during", "within", "versus", "before", "should", "could",
    }

    def _expand(t: str) -> List[str]:
        return [t] + ALIASES.get(t, [])

    def _auto_extract_entities(qtxt: str) -> List[str]:
        """Fully automatic, zero hand-labelled entity list."""
        toks = tok_re.findall(qtxt.lower())
        ents = []
        for t in toks:
            if t in STOP or len(t) < 2:
                continue
            # Technical / numeric / acronym / domain term heuristic
            has_num_or_us = any(c.isdigit() or c == "_" for c in t)
            if has_num_or_us or len(t) >= 6 or t in ALIASES:
                if t not in ents:
                    ents.append(t)
        return ents if ents else [t for t in toks if t not in STOP and len(t) >= 4]

    # Unseen, uncontaminated probes (corpus excludes round19..22!)
    probes = [
        ("relevant", "fused triton packed int4 retrieval kernel bandwidth", ["research-round"]),
        ("relevant", "symplectic cayley clutch float64 cuda single step map", ["paper", "research-round", "research-questions"]),
        ("relevant", "FP32 vs INT4 VRAM savings with FTLE stability", ["research-round"]),
        ("relevant", "duhamel error propagation covariance trajectory", ["research-round"]),
        ("relevant", "sherman morrison fixed point inversion residual", ["research-round"]),
        ("relevant", "published holdout sensitivity negative result", ["research-round11", "research-round12"]),
        ("relevant", "exact gate replay autonomous inversion failure", ["research-round5", "research-round6"]),
        ("relevant", "low rank polynomial factorization memory storage", ["research-round14", "research-round15", "research-round16"]),
        # Entity mismatches (MUST abstain!)
        ("mismatch", "fused triton int4 kernel on apple m3 metal neural engine", None),
        ("mismatch", "cayley symplectic integrator tested in drosophila melanogaster", None),
        ("mismatch", "lyapunov instability chaos measured in human hippocampus ca1", None),
        ("mismatch", "float64 conditioning sweep at cryogenic 4 kelvin superconducting", None),
        ("mismatch", "sherman morrison update in nature neuroscience 2024 clinical trial", None),
        # Unsupported probes (MUST abstain!) — corpus is completely uncontaminated!
        ("unsupported_lattice", "quantum chromodynamics lattice hadron mass spectroscopy gluon condensate", None),
        ("unsupported", "crispr cas9 base editing hepatocyte cholesterol ldlr clinical trial", None),
        ("unsupported", "medieval cathedral flying buttress gothic masonry vaulting", None),
        ("unsupported", "sourdough fermentation wild yeast gluten autolyse baking temperature", None),
        ("unsupported", "exoplanet transit photometry atmospheric methane spectroscopy webb", None),
        ("unsupported", "coral reef bleaching zooxanthellae ocean acidification aragonite", None),
        ("unsupported", "matrix espresso machine boiler pressure barista extraction recipe", None),
        ("unsupported", "kernel popcorn microwave butter seasoning popping temperature", None),
        ("unsupported", "memory foam mattress spinal alignment pillow firmness warranty", None),
    ]

    rows = []
    for cat, qtxt, rel_subs in probes:
        auto_ents = _auto_extract_entities(qtxt)
        raw_toks = [t for t in tok_re.findall(qtxt.lower()) if len(t) >= 2 and t not in STOP]
        qv = np.zeros((V,), dtype=np.float32)
        in_voc = 0
        for t in raw_toks:
            hit = False
            for alt in _expand(t):
                if alt in vocab:
                    qv[vocab[alt]] += 1.0
                    hit = True
            in_voc += int(hit)
        vocab_cov = in_voc / max(len(raw_toks), 1)
        if np.linalg.norm(qv) > 0:
            qv *= idf
            qv /= np.linalg.norm(qv)
        qe = (qv @ proj).astype(np.float32)
        if np.linalg.norm(qe) > 0:
            qe /= np.linalg.norm(qe)
        sims = emb @ qe
        ranked = np.argsort(-sims)
        top1_i = int(ranked[0])
        top1_sim = float(sims[top1_i])
        top1_txt = chunks[top1_i]["text"].lower()
        top1_src = chunks[top1_i]["source"]

        ent_corpus = sum(1 for e in auto_ents if any(alt in vocab for alt in _expand(e))) / max(len(auto_ents), 1)
        # Supporting passage check over top-5 individual passages (best passage match)
        best_pass_ent = 0.0
        for idx in ranked[:5]:
            ptxt = chunks[int(idx)]["text"].lower()
            sc_p = sum(1 for e in auto_ents if any(alt in ptxt for alt in _expand(e))) / max(len(auto_ents), 1)
            if sc_p > best_pass_ent:
                best_pass_ent = sc_p
        top1_pass_ent = sum(1 for e in auto_ents if any(alt in top1_txt for alt in _expand(e))) / max(len(auto_ents), 1)

        rows.append({
            "category": cat, "query": qtxt, "is_relevant": rel_subs is not None,
            "auto_entities": auto_ents, "vocab_cov": vocab_cov, "top1_sim": top1_sim,
            "ent_corpus": ent_corpus, "top1_pass_ent": top1_pass_ent, "best_top5_pass_ent": best_pass_ent,
            "top1_source": top1_src,
            "src_hit1": (rel_subs is not None and any(s in top1_src for s in rel_subs)),
        })

    def _eval(name: str, fn) -> Dict[str, Any]:
        tp = fp = tn = fn_c = 0
        lat_ok = None
        for r in rows:
            acc = bool(fn(r))
            if r["is_relevant"]:
                tp += int(acc); fn_c += int(not acc)
            else:
                fp += int(acc); tn += int(not acc)
            if r["category"] == "unsupported_lattice":
                lat_ok = not acc
        out = {
            "rule": name, "tp": tp, "fp": fp, "tn": tn, "fn": fn_c,
            "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn_c, 1),
            "far": fp / max(fp + tn, 1), "abstention_acc": tn / max(fp + tn, 1),
            "lattice_abstained": lat_ok,
        }
        print(f"  {name:34s} | P={out['precision']:.3f} R={out['recall']:.3f} | FAR={out['far']:.3f} Abst={out['abstention_acc']:.3f} | lattice_ok={lat_ok}", flush=True)
        return out

    return {
        "n_uncontaminated_chunks": len(chunks),
        "excluded_files": corpus["excluded_files"],
        "rules": [
            _eval("cosine_only_0p50", lambda r: r["top1_sim"] >= 0.50),
            _eval("vocab_cov_0p50_cos_0p30", lambda r: r["vocab_cov"] >= 0.50 and r["top1_sim"] >= 0.30),
            _eval("auto_ent_corpus_0p99_cos_0p30", lambda r: r["ent_corpus"] >= 0.99 and r["top1_sim"] >= 0.30),
            _eval("auto_ent_corp_1p0_top5pass_0p60", lambda r: r["ent_corpus"] >= 0.99 and r["best_top5_pass_ent"] >= 0.60 and r["top1_sim"] >= 0.30),
        ],
        "probes": rows,
    }


# ---------------------------------------------------------------------------
# Q3: Complete GPU -> RAM -> storage -> SHA-256 provenance under concurrency
# ---------------------------------------------------------------------------
def run_q3(corpus: Dict[str, Any]) -> Dict[str, Any]:
    print("\n=== Q3: Full Concurrent Pipeline (GPU -> RAM -> Storage -> SHA-256 Provenance) ===", flush=True)
    N, d, k, n_q = 262_144, 384, 16, 256
    n_blocks = d // 32
    g = torch.Generator(device="cuda").manual_seed(2203)
    db_gpu = F.normalize(torch.randn(N, d, dtype=torch.float32, device="cuda", generator=g), dim=-1)
    xb = db_gpu.view(N, n_blocks, 32)
    sb = xb.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-6)
    qb = torch.clamp(torch.round((xb / sb) * 7.0), -7.0, 7.0)
    db_i4 = _pack_i4_from_int(qb.view(N, d).to(torch.int32)).contiguous()
    db_s = (sb / 7.0).squeeze(-1).half().contiguous()
    db_in = (1.0 / (qb * (sb / 7.0)).view(N, d).norm(dim=-1).clamp(min=1e-6)).half().contiguous()
    db_ram = db_gpu.cpu().numpy().copy()
    del db_gpu, xb, sb, qb
    gc.collect()
    torch.cuda.empty_cache()

    qs_gpu = F.normalize(torch.randn(n_q, d, dtype=torch.float32, device="cuda", generator=g), dim=-1)
    qs_f16 = qs_gpu.half().contiguous()
    qs_cpu = qs_gpu.cpu().numpy()

    # Build a 262k-record disk-backed provenance JSON-line/fixed-record store mapped to real chunk texts
    chunks = corpus["chunks"]
    rec_bytes = 256
    hashes = [hashlib.sha256(c["text"].encode("utf-8")[:rec_bytes].ljust(rec_bytes, b" ")).hexdigest() for c in chunks]
    payloads = [c["text"].encode("utf-8")[:rec_bytes].ljust(rec_bytes, b" ") for c in chunks]
    n_src = len(chunks)

    with tempfile.NamedTemporaryFile(suffix=".store", delete=False) as tf:
        store_path = tf.name
    try:
        # Write repeating real chunk records to disk (262,144 * 256B = 67 MB)
        raw_block = b"".join(payloads)
        with open(store_path, "wb") as f:
            rem = N
            while rem > 0:
                take = min(rem, n_src)
                f.write(raw_block[: take * rec_bytes])
                rem -= take
        fd = os.open(store_path, os.O_RDONLY)
        gpu_lock = threading.Lock()
        for _ in range(5):
            _triton_b32_asym(db_i4, db_s, db_in, qs_f16[0])
        torch.cuda.synchronize()

        out = {}
        for n_thr in (1, 4, 8, 16):
            def _full_req(i: int) -> Tuple[float, bool]:
                t0 = time.perf_counter()
                # 1. GPU Stage-1 packed block-32 INT4 scan (serialized on default stream)
                with gpu_lock:
                    sc = _triton_b32_asym(db_i4, db_s, db_in, qs_f16[i])
                    ci = torch.topk(sc, k=k).indices.cpu().numpy()
                # 2. RAM Stage-2 exact FP32 rerank (fully parallel across threads!)
                best_id = int(ci[int(np.argmax(db_ram[ci] @ qs_cpu[i]))])
                # 3. Disk storage read via os.pread (fully parallel across threads!)
                src_i = best_id % n_src
                raw = os.pread(fd, rec_bytes, best_id * rec_bytes)
                # 4. SHA-256 provenance verification
                ok = hashlib.sha256(raw).hexdigest() == hashes[src_i]
                return (time.perf_counter() - t0) * 1e3, ok

            t_s = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_thr) as ex:
                res_list = list(ex.map(_full_req, range(n_q)))
            wall = time.perf_counter() - t_s
            lats = np.array([x[0] for x in res_list])
            sha_ok = float(np.mean([x[1] for x in res_list]))
            row = {
                "threads": n_thr,
                "median_ms": float(np.median(lats)),
                "p95_ms": float(np.percentile(lats, 95)),
                "p99_ms": float(np.percentile(lats, 99)),
                "qps": n_q / max(wall, 1e-9),
                "provenance_sha_verified": sha_ok,
            }
            out[f"threads_{n_thr}"] = row
            print(f"  full_pipeline t={n_thr:02d} | med={row['median_ms']:.3f}ms p95={row['p95_ms']:.3f}ms p99={row['p99_ms']:.3f}ms | QPS={row['qps']:6.0f} | sha_ok={sha_ok:.3f}", flush=True)
        os.close(fd)
    finally:
        if os.path.exists(store_path):
            os.unlink(store_path)

    del db_i4, db_s, db_in, db_ram
    gc.collect()
    torch.cuda.empty_cache()
    return {"N": N, "d": d, "k": k, "n_queries": n_q, "concurrent_full_pipeline": out}


# ---------------------------------------------------------------------------
# Q4: Signed directional CUSUM vs unsigned CUSUM across 10 independent seeds
# ---------------------------------------------------------------------------
def run_q4() -> Dict[str, Any]:
    print("\n=== Q4: Gradual Drift vs Persistent Corruption (10 Independent Seeds) ===", flush=True)
    dk, dv, B = 16, 4, 32
    idx = torch.triu_indices(dk, dk, device="cuda")
    w_svec = torch.where(idx[0] == idx[1], 1.0, math.sqrt(2.0))
    Df = dk + dk * (dk + 1) // 2
    Tw = 512
    seeds = list(range(2240, 2250))  # 10 independent seeds
    methods = ["orig_decay", "raw_adaptive", "persistent_unsigned", "dir_cusum_adaptive"]

    def _feat(x):
        sv = (x[..., idx[0]] * x[..., idx[1]]) * w_svec
        return torch.cat([math.sqrt(0.3) * x, math.sqrt(0.7) * F.normalize(sv, dim=-1)], dim=-1)

    def _eval(name: str, T: int, target_fn, dim_slice=None) -> Dict[str, Any]:
        acc = {m: [] for m in methods}
        for seed in seeds:
            g = torch.Generator(device="cuda").manual_seed(seed)
            W1 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
            W2 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
            q = F.normalize(torch.randn(B, dk, device="cuda", generator=g), dim=-1)
            sq = _feat(q)
            q_base = q @ W1 + 2.0 * (q @ W2).square()

            with torch.no_grad():
                Ms = {m: torch.zeros(B, dv, Df, device="cuda") for m in methods}
                # Unsigned CUSUM state
                r_u = torch.full((B, dv), 0.15, device="cuda")
                c_u = torch.zeros(B, dv, device="cuda")
                # Signed directional CUSUM state: e_bar_j tracks signed mean residual!
                # Under symmetric/random corruption, e_bar_j cancels to ~0.
                # Under genuine gradual drift, e_bar_j accumulates coherently!
                r_d = torch.full((B, dv), 0.15, device="cuda")
                e_bar_d = torch.zeros(B, dv, device="cuda")

                for t in range(1, T + 1):
                    kt = F.normalize(torch.randn(B, dk, device="cuda", generator=g), dim=-1)
                    base = kt @ W1 + 2.0 * (kt @ W2).square()
                    vt, _ = target_fn(t, base, g)
                    sk = _feat(kt)
                    eta_dec = Df / (Df + t)

                    # 1. orig_decay
                    e1 = vt - torch.bmm(Ms["orig_decay"], sk.unsqueeze(-1)).squeeze(-1)
                    Ms["orig_decay"] += eta_dec * torch.bmm(e1.unsqueeze(-1), sk.unsqueeze(1))

                    # 2. raw_adaptive
                    e2 = vt - torch.bmm(Ms["raw_adaptive"], sk.unsqueeze(-1)).squeeze(-1)
                    eta2 = torch.clamp(0.01 + 0.08 * e2.norm(dim=-1), 0.01, 0.25).view(B, 1, 1)
                    Ms["raw_adaptive"] += eta2 * torch.bmm(e2.unsqueeze(-1), sk.unsqueeze(1))

                    # 3. persistent_unsigned (R21)
                    e3 = vt - torch.bmm(Ms["persistent_unsigned"], sk.unsqueeze(-1)).squeeze(-1)
                    ae3 = e3.abs()
                    if t <= Tw:
                        Ms["persistent_unsigned"] += eta_dec * torch.bmm(e3.unsqueeze(-1), sk.unsqueeze(1))
                        r_u = 0.95 * r_u + 0.05 * ae3
                    else:
                        z3 = (ae3 - 1.4 * r_u) / r_u.clamp(min=0.05)
                        c_u = torch.clamp(0.92 * c_u + 0.20 * torch.clamp(z3, -1.0, 3.0), 0.0, 8.0)
                        pers = c_u > 1.2
                        clip3 = torch.where(pers, torch.full_like(ae3, 100.0), torch.clamp(2.2 * r_u, min=0.1))
                        e3e = torch.clamp(e3, -clip3, clip3)
                        eta3 = torch.where(pers, torch.clamp(0.08 + 0.03 * c_u, 0.08, 0.25), torch.full_like(ae3, max(0.006, eta_dec))).unsqueeze(-1)
                        Ms["persistent_unsigned"] += eta3 * torch.bmm(e3e.unsqueeze(-1), sk.unsqueeze(1))
                        r_u = 0.99 * r_u + 0.01 * torch.where(pers, r_u, torch.minimum(ae3, 2.5 * r_u))

                    # 4. dir_cusum_adaptive (signed directional coherence / noise floor)
                    e4 = vt - torch.bmm(Ms["dir_cusum_adaptive"], sk.unsqueeze(-1)).squeeze(-1)
                    ae4 = e4.abs()
                    if t <= Tw:
                        Ms["dir_cusum_adaptive"] += eta_dec * torch.bmm(e4.unsqueeze(-1), sk.unsqueeze(1))
                        r_d = 0.95 * r_d + 0.05 * ae4
                        e_bar_d = 0.90 * e_bar_d + 0.10 * e4
                    else:
                        # Clip extreme single-step spikes first so corruption can't hijack e_bar_d
                        c4 = torch.clamp(2.5 * r_d, min=0.15)
                        e4c = torch.clamp(e4, -c4, c4)
                        e_bar_d = 0.94 * e_bar_d + 0.06 * e4c
                        dir_snr = e_bar_d.abs() / r_d.clamp(min=0.05)  # ~0 for iid/corrupt, rises on gradual drift!
                        drift_on = dir_snr > 0.35
                        eta4 = torch.where(
                            drift_on,
                            torch.clamp(0.04 + 0.10 * (dir_snr - 0.35), 0.04, 0.25),
                            torch.full_like(ae4, max(0.006, eta_dec)),
                        ).unsqueeze(-1)
                        e4_eff = torch.where(drift_on, e4, e4c)
                        Ms["dir_cusum_adaptive"] += eta4 * torch.bmm(e4_eff.unsqueeze(-1), sk.unsqueeze(1))
                        r_d = 0.99 * r_d + 0.01 * torch.where(drift_on, r_d, torch.minimum(ae4, 2.5 * r_d))

                _, tgt_clean = target_fn(T, q_base, None)
                for m in methods:
                    pred = torch.bmm(Ms[m], sq.unsqueeze(-1)).squeeze(-1)
                    mse = F.mse_loss(pred[:, dim_slice], tgt_clean[:, dim_slice]).item() if dim_slice else F.mse_loss(pred, tgt_clean).item()
                    acc[m].append(float(mse))
        res = {m: {"mean": float(np.mean(acc[m])), "std": float(np.std(acc[m]))} for m in methods}
        print(
            f"  {name:24s} | orig={res['orig_decay']['mean']:.3f} raw={res['raw_adaptive']['mean']:.3f} "
            f"uns={res['persistent_unsigned']['mean']:.3f} dir={res['dir_cusum_adaptive']['mean']:.3f}",
            flush=True,
        )
        return res

    def sc_gradual(t, base, g):
        tgt = base.clone()
        tgt[:, 0] = max(-1.0, 1.0 - 2.0 * (t / 3072.0)) * tgt[:, 0]
        return tgt, tgt

    def sc_corrupt25(t, base, g):
        if g is None:
            return base, base
        flip = (torch.rand(base.shape[0], 1, device=base.device, generator=g) < 0.25).float()
        return base * (1.0 - 2.0 * flip), base

    def sc_partial(t, base, g):
        tgt = base.clone()
        if t > 1536:
            tgt[:, :2] = -tgt[:, :2]
        return tgt, tgt

    return {
        "n_seeds": len(seeds),
        "gradual_dim0": _eval("gradual_dim0", 3072, sc_gradual, slice(0, 1)),
        "gradual_static": _eval("gradual_static", 3072, sc_gradual, slice(1, 4)),
        "persistent_corrupt_25pct": _eval("persistent_corrupt_25%", 3072, sc_corrupt25),
        "abrupt_partial_changed": _eval("abrupt_partial_changed", 2560, sc_partial, slice(0, 2)),
        "abrupt_partial_static": _eval("abrupt_partial_static", 2560, sc_partial, slice(2, 4)),
    }


# ---------------------------------------------------------------------------
# Q5: Angular error model vs sqrt(2)*R across intermediate horizons (consistent RMS)
# ---------------------------------------------------------------------------
def run_q5() -> Dict[str, Any]:
    print("\n=== Q5: Angular Model vs sqrt(2)*R Across Intermediate Horizons (Consistent RMS) ===", flush=True)
    d_h, d_l = 8, 4
    D = d_h + d_l
    horizons = [256, 512, 1024, 1536, 2048, 3072, 4096, 6144, 8192]
    h_set = set(horizons)
    eps_f32 = float(np.finfo(np.float32).eps)

    # Collect per-model metrics at every horizon in ONE backward pass per model (much faster!)
    by_h: Dict[int, List[Dict[str, float]]] = {H: [] for H in horizons}
    for mseed in range(20):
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
        k0 = 1.0 / (1.0 + math.exp(gamma / tau))

        def _gate(z1, dt_np):
            ph = P.astype(dt_np) @ z1[:d_h]; hl = z1[d_h:]
            na = max(np.sqrt(np.sum(ph * ph)), dt_np(1e-8)); nb = max(np.sqrt(np.sum(hl * hl)), dt_np(1e-8))
            cs = np.sum(ph * hl) / (na * nb)
            arg = np.clip((cs - dt_np(gamma)) / dt_np(tau), dt_np(-40.0), dt_np(40.0))
            return dt_np(1.0) / (dt_np(1.0) + np.exp(-arg))

        def _step(z1, kg, dt_np, inv):
            om = np.zeros((D, D), dtype=dt_np)
            om[:d_h, :d_h] = om_h.astype(dt_np); om[d_h:, d_h:] = om_l.astype(dt_np)
            c = kg * c_mat.astype(dt_np); om[:d_h, d_h:] = -c.T; om[d_h:, :d_h] = c
            I = np.eye(D, dtype=dt_np); h = dt_np(0.5) * dt_np(dt)
            return np.linalg.solve(I + h * om, (I - h * om) @ z1) if inv else np.linalg.solve(I - h * om, (I + h * om) @ z1)

        def _jac(z1, fixed_k=None):
            if fixed_k is not None:
                om = np.zeros((D, D)); om[:d_h, :d_h] = om_h; om[d_h:, d_h:] = om_l; om[:d_h, d_h:] = -fixed_k * c_mat.T; om[d_h:, :d_h] = fixed_k * c_mat
                return np.linalg.solve(np.eye(D) - 0.5 * dt * om, np.eye(D) + 0.5 * dt * om)
            ph = P @ z1[:d_h]; hl = z1[d_h:]
            na_r, nb_r = float(np.linalg.norm(ph)), float(np.linalg.norm(hl))
            na, nb = max(na_r, 1e-8), max(nb_r, 1e-8)
            prod = na * nb; cs = float(np.dot(ph, hl)) / prod
            kg = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, (cs - gamma) / tau))))
            om = np.zeros((D, D)); om[:d_h, :d_h] = om_h; om[d_h:, d_h:] = om_l; om[:d_h, d_h:] = -kg * c_mat.T; om[d_h:, :d_h] = kg * c_mat
            I = np.eye(D); lhs, rhs = I - 0.5 * dt * om, I + 0.5 * dt * om
            C = np.linalg.solve(lhs, rhs); zo = C @ z1
            op = np.zeros((D, D)); op[:d_h, d_h:] = -c_mat.T; op[d_h:, :d_h] = c_mat
            w = C.T @ (0.5 * dt * np.linalg.solve(lhs, op @ (z1 + zo)))
            dsig = kg * (1.0 - kg) / tau
            ga = (hl / prod) - ((cs / (na * na)) * ph if na_r >= 1e-8 else 0.0)
            gb = (ph / prod) - ((cs / (nb * nb)) * hl if nb_r >= 1e-8 else 0.0)
            v = dsig * np.concatenate([P.T @ ga, gb])
            return C @ (I + np.outer(w, v))

        x0 = np.random.default_rng(7000 + mseed).normal(size=(d_l,))
        H_max = max(horizons)
        z_true = np.empty((H_max + 1, D), dtype=np.float64)
        z_true[0] = np.concatenate([np.zeros(d_h), x0])
        for t in range(H_max):
            z_true[t + 1] = _step(z_true[t], _gate(z_true[t], np.float64), np.float64, False)
        R = float(np.linalg.norm(z_true[0]))
        sig2 = ((eps_f32 * float(np.linalg.norm(z_true[H_max]))) ** 2) / D
        Q_iso = sig2 * np.eye(D)
        P_cov = Q_iso.copy()
        z_hat = z_true[H_max].astype(np.float32)

        for t in range(H_max, 0, -1):
            if t == 1:
                z_hat = _step(z_hat, np.float32(k0), np.float32, True)
                Jt = _jac(z_true[0], fixed_k=k0)
            else:
                zp = z_hat.copy()
                for _ in range(6):
                    zp = _step(z_hat, _gate(zp, np.float32), np.float32, True)
                z_hat = zp
                Jt = _jac(z_true[t - 1])
            Ji = np.linalg.inv(Jt)
            P_cov = Ji @ P_cov @ Ji.T + Q_iso
            s = H_max - (t - 1)  # elapsed inversion steps
            if s in h_set:
                act = float(np.linalg.norm(z_hat.astype(np.float64) - z_true[t - 1]))
                tr_p = max(0.0, float(np.trace(P_cov)))
                u = tr_p / max(2.0 * R * R, 1e-30)
                ang2 = 2.0 * R * R * (-math.expm1(-min(u, 700.0)))
                clip2 = min(tr_p, 4.0 * R * R)
                by_h[s].append({"act2": act * act, "lin2": tr_p, "clip2": clip2, "ang2": ang2, "unif2": 2.0 * R * R})

    table = {}
    ang_beats_unif = 0
    for H in horizons:
        rs = by_h[H]
        emp = math.sqrt(np.mean([r["act2"] for r in rs]))
        lin = math.sqrt(np.mean([r["lin2"] for r in rs]))
        clip = math.sqrt(np.mean([r["clip2"] for r in rs]))
        ang = math.sqrt(np.mean([r["ang2"] for r in rs]))
        unif = math.sqrt(np.mean([r["unif2"] for r in rs]))
        el = abs(math.log10(max(lin, 1e-30) / max(emp, 1e-30)))
        ec = abs(math.log10(max(clip, 1e-30) / max(emp, 1e-30)))
        ea = abs(math.log10(max(ang, 1e-30) / max(emp, 1e-30)))
        eu = abs(math.log10(max(unif, 1e-30) / max(emp, 1e-30)))
        if ea < eu:
            ang_beats_unif += 1
        table[str(H)] = {
            "emp_rms": emp, "lin_rms": lin, "clip_rms": clip, "ang_rms": ang, "unif_rms": unif,
            "abs_log10_err_lin": el, "abs_log10_err_clip": ec, "abs_log10_err_ang": ea, "abs_log10_err_unif": eu,
        }
        print(
            f"  H={H:4d} | emp={emp:9.3e} | ang={ang:9.3e} (logerr={ea:.3f}) | unif={unif:.3f} (logerr={eu:.3f}) | lin={lin:9.3e} (logerr={el:.3f})",
            flush=True,
        )
    return {"horizons": horizons, "ang_beats_unif_count": ang_beats_unif, "total_horizons": len(horizons), "table": table}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    commit = _git_head()
    script_sha = _sha256(Path(__file__))

    corpus = _build_uncontaminated_corpus(target_d=384)
    q1 = run_q1(corpus)
    q2 = run_q2(corpus)
    q3 = run_q3(corpus)
    q4 = run_q4()
    q5 = run_q5()

    elapsed = time.perf_counter() - t0
    payload = {
        "protocol": "research_round22_v1",
        "commit": commit,
        "script_sha256": script_sha,
        "Q1_b32_int4_10000q_real_hardneg": q1,
        "Q2_auto_entity_uncontaminated": q2,
        "Q3_concurrent_full_pipeline": q3,
        "Q4_dir_cusum_10seeds": q4,
        "Q5_angular_intermediate_rms": q5,
        "elapsed_seconds": elapsed,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {elapsed:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
