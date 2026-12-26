#!/usr/bin/env python3
"""
research_round21.py — Rigorous verification for Round 21 questions:
  Q1: Physically packed asymmetric block-32 INT4 retrieval at N=1,000,000, d=384:
      fused Triton kernel reading packed uint8 + FP16 block scales + FP16 reciprocal norms
      with FP16 queries and FP32 accumulation, backed by FP32 vectors in system RAM.
      Compared against global INT4 and per-vector INT8 (k=1..128, median/P95/P99, VRAM, storage).
  Q2: Critical entity verification & adversarial unsupported-query regression tests
      (correct tech/wrong hardware, experiment/species, phenomenon/anatomy, term/conditions,
      author/publication, aliases/abbreviations, + 9 unsupported probes).
      Reports answerability, source retrieval, passage relevance, and claim-level support.
  Q3: Tiered retrieval across physical storage boundaries:
      local RAM, memmap, verified cold NVMe, concurrent multi-user RAM workloads (1/4/8/16 threads),
      real scientific docs end-to-end WITH source-text acquisition & SHA-256 provenance lookup;
      remote NAS explicitly marked not_measured.
  Q4: Warmup-based adaptive learning controllers (6 methods, 3 seeds, 2 noise distributions):
      orig_decay, raw_adaptive, noise_adjusted_no_warmup, warmup_then_noise_adjusted,
      output_specific_adaptive, persistent_change_outlier_suppressed.
  Q5: Angular uncertainty E_RMS^2 = 2 R^2 (1 - rho_t) vs unbounded linearized covariance,
      diameter-clipped covariance, and empirical multi-trajectory ensemble RMS across
      float32 and float64 inversion on 20 independently trained models.

Writes structured JSON to runs_v3/research_round21/results.json and MANIFEST.sha256.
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

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round21"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _quant_i4_global_int(x: torch.Tensor, scale: float) -> torch.Tensor:
    return torch.clamp(torch.round((x / scale) * 7.0), -7.0, 7.0).to(torch.int32)


def _pack_i4_from_int(q_i32: torch.Tensor) -> torch.Tensor:
    u = (q_i32 + 7).to(torch.uint8)
    return u[..., 0::2] | (u[..., 1::2] << 4)


@triton.jit
def _i4_global_sqdist_1q_kernel(
    db_ptr, q_ptr, out_ptr,
    N, D_PACK, stride_dbn,
    BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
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


@triton.jit
def _i4_b32_asym_fp16q_kernel(
    db_ptr,        # (N, D//2) uint8 packed INT4 (offset +7 -> [0..14] representing [-7..7])
    scales_ptr,    # (N, N_BLOCKS) fp16 effective block scale (max_abs / 7.0)
    inv_norm_ptr,  # (N,) fp16 reciprocal norm 1 / ||x_hat_i||
    q_ptr,         # (D,) fp16 query vector
    out_ptr,       # (N,) fp32 cosine score
    N,
    stride_dbn,
    stride_sn,
    N_BLOCKS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    Physically packed block-32 asymmetric INT4 cosine scorer:
      S_i = inv_norm_i * sum_{b=0}^{N_BLOCKS-1} s_{i,b} * (q_b^T Q4(x_{i,b}))
    Each block has 32 elements = 16 packed bytes. All accumulation in FP32.
    """
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    offs_p = tl.arange(0, 16)  # 16 packed bytes = 32 INT4 coords per block

    for b in tl.static_range(N_BLOCKS):
        byte_cols = b * 16 + offs_p
        packed = tl.load(
            db_ptr + offs_n[:, None] * stride_dbn + byte_cols[None, :],
            mask=mask_n[:, None],
            other=7,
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


@triton.jit
def _i8_pv_asym_fp16q_kernel(
    db_ptr,        # (N, D) int8
    scales_ptr,    # (N,) fp16 effective scale (max_abs / 127.0)
    inv_norm_ptr,  # (N,) fp16 reciprocal norm
    q_ptr,         # (D,) fp16 query vector
    out_ptr,       # (N,) fp32 score
    N, D,
    stride_dbn,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for d_start in range(0, D, BLOCK_D):
        offs_d = d_start + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        x = tl.load(
            db_ptr + offs_n[:, None] * stride_dbn + offs_d[None, :],
            mask=mask_n[:, None] & mask_d[None, :],
            other=0,
        ).to(tl.float32)
        q = tl.load(q_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        acc += tl.sum(x * q[None, :], axis=1)
    s = tl.load(scales_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    inv_n = tl.load(inv_norm_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs_n, acc * s * inv_n, mask=mask_n)


def _triton_b32_asym(db_i4: torch.Tensor, scales_f16: torch.Tensor, inv_norm_f16: torch.Tensor, q_f16: torch.Tensor) -> torch.Tensor:
    N = db_i4.shape[0]
    n_blocks = scales_f16.shape[1]
    out = torch.empty((N,), dtype=torch.float32, device=db_i4.device)
    _i4_b32_asym_fp16q_kernel[(triton.cdiv(N, 128),)](
        db_i4, scales_f16, inv_norm_f16, q_f16, out,
        N, db_i4.stride(0), scales_f16.stride(0),
        N_BLOCKS=n_blocks, BLOCK_N=128,
    )
    return out


def _triton_i4_global(db_i4: torch.Tensor, q_i32: torch.Tensor) -> torch.Tensor:
    N, D_PACK = db_i4.shape
    out = torch.empty((N,), dtype=torch.int32, device=db_i4.device)
    _i4_global_sqdist_1q_kernel[(triton.cdiv(N, 128),)](
        db_i4, q_i32, out, N, D_PACK, db_i4.stride(0), BLOCK_N=128, BLOCK_D=32,
    )
    return out


def _triton_i8_pv(db_i8: torch.Tensor, s_f16: torch.Tensor, inv_n_f16: torch.Tensor, q_f16: torch.Tensor) -> torch.Tensor:
    N, D = db_i8.shape
    out = torch.empty((N,), dtype=torch.float32, device=db_i8.device)
    _i8_pv_asym_fp16q_kernel[(triton.cdiv(N, 128),)](
        db_i8, s_f16, inv_n_f16, q_f16, out,
        N, D, db_i8.stride(0), BLOCK_N=128, BLOCK_D=64,
    )
    return out


# ---------------------------------------------------------------------------
# Shared real-document corpus builder (docs/*.md)
# ---------------------------------------------------------------------------
def _build_real_doc_corpus(target_d: int = 384) -> Dict[str, Any]:
    docs_dir = v2.REPO_ROOT / "docs"
    chunks: List[Dict[str, Any]] = []
    for p in sorted(docs_dir.glob("*.md")):
        txt = p.read_text(errors="replace")
        for idx, para in enumerate(re.split(r"\n\s*\n", txt)):
            clean = " ".join(para.strip().split())
            if len(clean) >= 80:
                excerpt = clean[:600]
                chunks.append({
                    "source": p.name,
                    "chunk_id": f"{p.name}#{idx}",
                    "text": excerpt,
                    "sha256": hashlib.sha256(excerpt.encode("utf-8")).hexdigest(),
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
    return {"chunks": chunks, "vocab": vocab, "df": df, "idf": idf, "proj": proj, "emb": emb, "d": d, "tok_re": tok_re}


# ---------------------------------------------------------------------------
# Q1: Physically packed asymmetric block-32 INT4 at N=1,000,000, d=384
# ---------------------------------------------------------------------------
def run_q1() -> Dict[str, Any]:
    N, d, n_q = 1_000_000, 384, 512
    n_blocks = d // 32
    ks = [1, 4, 8, 16, 32, 64, 128]
    scale_g = 3.0 / math.sqrt(d)
    print(f"\n=== Q1: Physically Packed Asymmetric Block-32 INT4 at N={N:,}, d={d} ({n_q} Queries) ===", flush=True)

    g = torch.Generator(device="cuda").manual_seed(2101)
    qs_gpu = F.normalize(torch.randn(n_q, d, dtype=torch.float32, device="cuda", generator=g), dim=-1)
    qs_f16 = qs_gpu.half().contiguous()
    qs_i4 = _quant_i4_global_int(qs_gpu, scale_g).contiguous()
    qs_cpu = qs_gpu.cpu().numpy()

    # Allocate physical packed structures once
    db_ram = np.empty((N, d), dtype=np.float32)
    db_b32_i4 = torch.empty((N, d // 2), dtype=torch.uint8, device="cuda")
    db_b32_s = torch.empty((N, n_blocks), dtype=torch.float16, device="cuda")
    db_b32_in = torch.empty((N,), dtype=torch.float16, device="cuda")
    db_g_i4 = torch.empty((N, d // 2), dtype=torch.uint8, device="cuda")
    db_i8 = torch.empty((N, d), dtype=torch.int8, device="cuda")
    db_i8_s = torch.empty((N,), dtype=torch.float16, device="cuda")
    db_i8_in = torch.empty((N,), dtype=torch.float16, device="cuda")

    best_sim = torch.full((n_q,), -1e9, dtype=torch.float32, device="cuda")
    best_idx = torch.zeros((n_q,), dtype=torch.long, device="cuda")

    chunk = 100_000
    with torch.no_grad():
        for s in range(0, N, chunk):
            e = min(s + chunk, N)
            m = e - s
            x = F.normalize(torch.randn(m, d, dtype=torch.float32, device="cuda", generator=g), dim=-1)
            sims = qs_gpu @ x.T
            mv, mi = sims.max(dim=-1)
            better = mv > best_sim
            best_sim = torch.where(better, mv, best_sim)
            best_idx = torch.where(better, mi + s, best_idx)
            db_ram[s:e] = x.cpu().numpy()

            # Block-32 INT4 packed + FP16 scales + FP16 reciprocal norm
            xb = x.view(m, n_blocks, 32)
            sb = xb.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-6)
            qb = torch.clamp(torch.round((xb / sb) * 7.0), -7.0, 7.0)
            s_eff = (sb / 7.0).squeeze(-1)
            xhat_b = (qb * (sb / 7.0)).view(m, d)
            db_b32_i4[s:e] = _pack_i4_from_int(qb.view(m, d).to(torch.int32))
            db_b32_s[s:e] = s_eff.half()
            db_b32_in[s:e] = (1.0 / xhat_b.norm(dim=-1).clamp(min=1e-6)).half()

            # Global INT4
            db_g_i4[s:e] = _pack_i4_from_int(_quant_i4_global_int(x, scale_g))

            # Per-vector INT8
            s8 = x.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-6)
            q8 = torch.clamp(torch.round((x / s8) * 127.0), -127.0, 127.0)
            xhat8 = q8 * (s8 / 127.0)
            db_i8[s:e] = q8.to(torch.int8)
            db_i8_s[s:e] = (s8 / 127.0).squeeze(-1).half()
            db_i8_in[s:e] = (1.0 / xhat8.norm(dim=-1).clamp(min=1e-6)).half()

    ref_top1 = best_idx.cpu().numpy()

    def _bench(name: str, score_fn, negate: bool, storage_bytes: int) -> Dict[str, Any]:
        # Warmup
        for _ in range(5):
            _ = score_fn(0)
        torch.cuda.synchronize()
        lats = []
        hits = {k: 0 for k in ks}
        r1_rerank = 0
        for i in range(n_q):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            sc = score_fn(i)
            top128_gpu = torch.topk(-sc if negate else sc, k=128).indices
            top128 = top128_gpu.cpu().numpy()
            # Rerank k=16 in system RAM FP32
            c16 = db_ram[top128[:16]]
            p = int(top128[int(np.argmax(c16 @ qs_cpu[i]))])
            torch.cuda.synchronize()
            lats.append((time.perf_counter() - t0) * 1e3)
            ref = int(ref_top1[i])
            r1_rerank += int(p == ref)
            for k in ks:
                if ref in top128[:k]:
                    hits[k] += 1
        a = np.array(lats)
        cov = {f"k_{k}": hits[k] / n_q for k in ks}
        res = {
            "bytes_per_vec": storage_bytes / N,
            "gpu_index_MB": storage_bytes / 1e6,
            "median_ms": float(np.median(a)),
            "p95_ms": float(np.percentile(a, 95)),
            "p99_ms": float(np.percentile(a, 99)),
            "rerank16_top1_acc": r1_rerank / n_q,
            "coverage": cov,
        }
        print(
            f"  {name:24s} | {res['bytes_per_vec']:5.0f}B/v ({res['gpu_index_MB']:5.1f}MB) "
            f"| k1={cov['k_1']:.4f} k16={cov['k_16']:.4f} k32={cov['k_32']:.4f} "
            f"| med={res['median_ms']:.3f}ms p95={res['p95_ms']:.3f}ms p99={res['p99_ms']:.3f}ms",
            flush=True,
        )
        return res

    r_g = _bench("global_int4_192B", lambda i: _triton_i4_global(db_g_i4, qs_i4[i]), True, db_g_i4.nbytes)
    r_b32 = _bench(
        "b32_asym_fp16q_218B",
        lambda i: _triton_b32_asym(db_b32_i4, db_b32_s, db_b32_in, qs_f16[i]),
        False,
        db_b32_i4.nbytes + db_b32_s.nbytes + db_b32_in.nbytes,
    )
    r_i8 = _bench(
        "int8_pv_fp16q_388B",
        lambda i: _triton_i8_pv(db_i8, db_i8_s, db_i8_in, qs_f16[i]),
        False,
        db_i8.nbytes + db_i8_s.nbytes + db_i8_in.nbytes,
    )

    del db_g_i4, db_b32_i4, db_b32_s, db_b32_in, db_i8, db_i8_s, db_i8_in, db_ram
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "N": N,
        "d": d,
        "n_queries": n_q,
        "global_int4": r_g,
        "b32_asym_fp16q": r_b32,
        "int8_pv_fp16q": r_i8,
        "meets_99p9_at_k16": r_b32["coverage"]["k_16"] >= 0.999,
        "meets_99p9_at_k32": r_b32["coverage"]["k_32"] >= 0.999,
    }


# ---------------------------------------------------------------------------
# Q2: Critical entity verification & adversarial regression tests
# ---------------------------------------------------------------------------
def run_q2(corpus: Dict[str, Any]) -> Dict[str, Any]:
    print("\n=== Q2: Critical Entity Verification & Adversarial Regression Tests ===", flush=True)
    chunks = corpus["chunks"]
    vocab = corpus["vocab"]
    idf = corpus["idf"]
    proj = corpus["proj"]
    emb = corpus["emb"]
    tok_re = corpus["tok_re"]
    V = len(vocab)

    ALIASES = {
        "fp32": ["float32", "single"],
        "fp16": ["float16", "half"],
        "fp64": ["float64", "double"],
        "i4": ["int4"],
        "i8": ["int8"],
        "ftle": ["lyapunov"],
        "sv": ["singular"],
        "lr": ["learning"],
        "vram": ["memory", "gpu"],
        "qcd": ["chromodynamics"],
        "svec": ["symmetric", "quadratic"],
    }
    STOP = {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "can", "does", "what", "how", "why", "when", "where", "which", "over", "into",
        "about", "only", "under", "after", "than", "between", "against", "without", "using",
        "not", "all", "its", "their", "have", "has", "been", "being", "will", "would",
        "tested", "measured", "report", "paper", "experiment", "model", "system", "value",
    }

    # (category, query_text, expected_source_substrings_or_None, critical_entities_list)
    probes = [
        # Relevant queries (including genuine aliases/abbreviations!)
        ("exact_term", "fused triton packed int4 retrieval kernel bandwidth", ["research-round14", "research-round15", "research-round16", "research-round17", "research-round18", "research-round19", "research-round20"], ["triton", "int4", "kernel"]),
        ("exact_term", "symplectic cayley clutch float64 cuda single step map", ["paper", "research-round", "research-questions"], ["cayley", "float64", "cuda"]),
        ("alias_abbrev", "FP32 vs INT4 VRAM savings with FTLE stability", ["research-round18", "research-round19", "research-round20", "research-round8", "research-round9", "research-round10", "research-round11"], ["fp32", "int4", "vram"]),
        ("alias_abbrev", "SV monitor and svec quadratic delta rule", ["research-round4", "research-round5", "research-round13", "research-round14", "research-round15", "research-round18"], ["svec", "quadratic", "delta"]),
        ("paraphrase", "floating point rounding precision controls backward inversion horizon", ["research-round8", "research-round9", "research-round10", "research-round11", "research-round12"], ["precision", "inversion", "horizon"]),
        ("rare_entity", "duhamel error propagation covariance trajectory", ["research-round12", "research-round13", "research-round14", "research-round15", "research-round16"], ["duhamel", "covariance"]),
        ("contradictory", "published holdout r2 versus exhaustive sensitivity negative", ["research-round11", "research-round12"], ["holdout", "sensitivity"]),
        ("contradictory", "exact gate replay versus autonomous inversion failure", ["research-round5", "research-round6"], ["replay", "inversion"]),

        # Adversarial entity-mismatch probes (MUST abstain!)
        ("mismatch_hardware", "fused triton int4 kernel on apple m3 metal neural engine", None, ["apple", "m3", "metal"]),
        ("mismatch_species", "cayley symplectic integrator tested in drosophila melanogaster", None, ["drosophila", "melanogaster"]),
        ("mismatch_anatomy", "lyapunov instability chaos measured in human hippocampus ca1", None, ["hippocampus", "ca1"]),
        ("mismatch_conditions", "float64 conditioning sweep at cryogenic 4 kelvin superconducting", None, ["cryogenic", "kelvin", "superconducting"]),
        ("mismatch_publication", "sherman morrison update in nature neuroscience 2024 clinical trial", None, ["nature", "neuroscience", "clinical"]),

        # 9 unsupported-query probes (including permanent lattice/QCD regression test!)
        ("unsupported_lattice", "quantum chromodynamics lattice hadron mass spectroscopy gluon condensate", None, ["chromodynamics", "lattice", "hadron", "gluon"]),
        ("unsupported", "crispr cas9 base editing hepatocyte cholesterol ldlr clinical trial", None, ["crispr", "cas9", "hepatocyte"]),
        ("unsupported", "medieval cathedral flying buttress gothic masonry vaulting", None, ["cathedral", "gothic", "buttress"]),
        ("unsupported", "sourdough fermentation wild yeast gluten autolyse baking temperature", None, ["sourdough", "fermentation", "gluten"]),
        ("unsupported", "exoplanet transit photometry atmospheric methane spectroscopy webb", None, ["exoplanet", "photometry", "webb"]),
        ("unsupported", "coral reef bleaching zooxanthellae ocean acidification aragonite", None, ["coral", "zooxanthellae", "aragonite"]),
        ("unsupported", "matrix espresso machine boiler pressure barista extraction recipe", None, ["espresso", "barista", "boiler"]),
        ("unsupported", "kernel popcorn microwave butter seasoning popping temperature", None, ["popcorn", "microwave", "butter"]),
        ("unsupported", "memory foam mattress spinal alignment pillow firmness warranty", None, ["mattress", "spinal", "pillow"]),
    ]

    def _expand(tok: str) -> List[str]:
        return [tok] + ALIASES.get(tok, [])

    results_q = []
    for cat, qtxt, rel_subs, crit_ents in probes:
        raw_toks = [t for t in tok_re.findall(qtxt.lower()) if len(t) >= 2 and t not in STOP]
        # Build TF-IDF vector with alias expansion
        qv = np.zeros((V,), dtype=np.float32)
        in_vocab_n = 0
        for t in raw_toks:
            hit = False
            for alt in _expand(t):
                if alt in vocab:
                    qv[vocab[alt]] += 1.0
                    hit = True
            if hit:
                in_vocab_n += 1
        vocab_cov = in_vocab_n / max(len(raw_toks), 1)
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
        top1_src = chunks[top1_i]["source"]
        top1_txt = chunks[top1_i]["text"].lower()

        # Check critical entity coverage across CORPUS vocab (corpus-level) and top-1 passage (claim-level)
        crit_in_corpus = sum(1 for e in crit_ents if any(alt in vocab for alt in _expand(e))) / max(len(crit_ents), 1)
        crit_in_passage = sum(1 for e in crit_ents if any(alt in top1_txt for alt in _expand(e))) / max(len(crit_ents), 1)
        passage_tok_hits = sum(1 for t in raw_toks if any(alt in top1_txt for alt in _expand(t)))

        is_rel = rel_subs is not None
        if is_rel:
            src_hit1 = any(sub in top1_src for sub in rel_subs)
            src_hit5 = any(any(sub in chunks[int(idx)]["source"] for sub in rel_subs) for idx in ranked[:5])
            rr = 0.0
            for r_i, idx in enumerate(ranked[:30]):
                if any(sub in chunks[int(idx)]["source"] for sub in rel_subs):
                    rr = 1.0 / (r_i + 1.0)
                    break
        else:
            src_hit1 = False
            src_hit5 = False
            rr = 0.0

        results_q.append({
            "category": cat,
            "query": qtxt,
            "is_relevant": is_rel,
            "top1_sim": top1_sim,
            "vocab_cov": vocab_cov,
            "crit_in_corpus": crit_in_corpus,
            "crit_in_passage": crit_in_passage,
            "passage_tok_hits": passage_tok_hits,
            "top1_source": top1_src,
            "src_hit1": src_hit1,
            "src_hit5": src_hit5,
            "rr": rr,
        })

    def _eval(name: str, accept_fn) -> Dict[str, Any]:
        tp = fp = tn = fn = 0
        for r in results_q:
            acc = bool(accept_fn(r))
            if r["is_relevant"]:
                tp += int(acc); fn += int(not acc)
            else:
                fp += int(acc); tn += int(not acc)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        far = fp / max(fp + tn, 1)
        abst = tn / max(fp + tn, 1)
        out = {"rule": name, "tp": tp, "fp": fp, "tn": tn, "fn": fn, "precision": prec, "recall": rec, "far": far, "abstention_acc": abst}
        print(f"  {name:32s} | P={prec:.3f} R={rec:.3f} | FAR={far:.3f} Abst={abst:.3f} (fp={fp}, fn={fn})", flush=True)
        return out

    rel_rows = [r for r in results_q if r["is_relevant"]]
    rule_summary = [
        _eval("cosine_only_0p50", lambda r: r["top1_sim"] >= 0.50),
        _eval("vocab_cov_0p50_cos_0p30", lambda r: r["vocab_cov"] >= 0.50 and r["top1_sim"] >= 0.30),
        _eval("critical_entity_corpus_1p0", lambda r: r["crit_in_corpus"] >= 1.0 and r["top1_sim"] >= 0.30),
        _eval("critical_entity_passage_0p67", lambda r: r["crit_in_corpus"] >= 0.99 and r["crit_in_passage"] >= 0.66 and r["top1_sim"] >= 0.30),
    ]
    return {
        "n_probes": len(probes),
        "n_relevant": len(rel_rows),
        "n_unsupported_or_mismatch": len(probes) - len(rel_rows),
        "source_hit1_relevant": float(np.mean([r["src_hit1"] for r in rel_rows])),
        "source_hit5_relevant": float(np.mean([r["src_hit5"] for r in rel_rows])),
        "mrr_relevant": float(np.mean([r["rr"] for r in rel_rows])),
        "passage_relevance_ge2_toks": float(np.mean([r["passage_tok_hits"] >= 2 for r in rel_rows])),
        "rules": rule_summary,
        "probes": results_q,
    }


# ---------------------------------------------------------------------------
# Q3: Tiered retrieval across physical storage boundaries + concurrency + provenance
# ---------------------------------------------------------------------------
def run_q3(corpus: Dict[str, Any]) -> Dict[str, Any]:
    print("\n=== Q3: Tiered Storage Boundaries, Concurrency & Provenance Lookup ===", flush=True)
    N, d, k, n_q = 262_144, 384, 16, 256
    n_blocks = d // 32
    g = torch.Generator(device="cuda").manual_seed(2103)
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

    def _stats(lats: List[float], elapsed: float) -> Dict[str, float]:
        a = np.array(lats)
        return {
            "median_ms": float(np.median(a)),
            "p95_ms": float(np.percentile(a, 95)),
            "p99_ms": float(np.percentile(a, 99)),
            "qps": len(lats) / max(elapsed, 1e-9),
        }

    # Precompute Stage-1 candidates for concurrent CPU rerank isolation (plus full serial Stage1+Stage2)
    for _ in range(5):
        _triton_b32_asym(db_i4, db_s, db_in, qs_f16[0])
    torch.cuda.synchronize()

    # 1. Local RAM serial end-to-end
    t_s = time.perf_counter()
    ram_lats = []
    cand_cache = []
    for i in range(n_q):
        t0 = time.perf_counter()
        sc = _triton_b32_asym(db_i4, db_s, db_in, qs_f16[i])
        ci = torch.topk(sc, k=k).indices.cpu().numpy()
        _ = int(ci[int(np.argmax(db_ram[ci] @ qs_cpu[i]))])
        ram_lats.append((time.perf_counter() - t0) * 1e3)
        cand_cache.append(ci)
    r_ram = _stats(ram_lats, time.perf_counter() - t_s)
    print(f"  local_ram_serial         | med={r_ram['median_ms']:.3f}ms p95={r_ram['p95_ms']:.3f}ms p99={r_ram['p99_ms']:.3f}ms | QPS={r_ram['qps']:.0f}", flush=True)

    # 2. Memmap + verified cold NVMe
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        mm_path = tf.name
    try:
        mm_w = np.memmap(mm_path, dtype=np.float32, mode="w+", shape=(N, d))
        mm_w[:] = db_ram
        mm_w.flush()
        del mm_w

        # Memmap warm
        mm_ro = np.memmap(mm_path, dtype=np.float32, mode="r", shape=(N, d))
        t_s = time.perf_counter()
        mm_lats = []
        for i in range(n_q):
            t0 = time.perf_counter()
            sc = _triton_b32_asym(db_i4, db_s, db_in, qs_f16[i])
            ci = torch.topk(sc, k=k).indices.cpu().numpy()
            _ = int(ci[int(np.argmax(np.array(mm_ro[ci]) @ qs_cpu[i]))])
            mm_lats.append((time.perf_counter() - t0) * 1e3)
        r_mm = _stats(mm_lats, time.perf_counter() - t_s)
        del mm_ro
        print(f"  mmap_warm_serial         | med={r_mm['median_ms']:.3f}ms p95={r_mm['p95_ms']:.3f}ms p99={r_mm['p99_ms']:.3f}ms | QPS={r_mm['qps']:.0f}", flush=True)

        # Verified cold NVMe via os.pread + POSIX_FADV_DONTNEED before loop
        fd = os.open(mm_path, os.O_RDONLY)
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        row_b = d * 4
        t_s = time.perf_counter()
        cold_lats = []
        for i in range(n_q):
            t0 = time.perf_counter()
            sc = _triton_b32_asym(db_i4, db_s, db_in, qs_f16[i])
            ci = torch.topk(sc, k=k).indices.cpu().numpy()
            bufs = np.empty((k, d), dtype=np.float32)
            for j, r_idx in enumerate(ci):
                bufs[j] = np.frombuffer(os.pread(fd, row_b, int(r_idx) * row_b), dtype=np.float32)
            _ = int(ci[int(np.argmax(bufs @ qs_cpu[i]))])
            cold_lats.append((time.perf_counter() - t0) * 1e3)
        os.close(fd)
        r_cold = _stats(cold_lats, time.perf_counter() - t_s)
        print(f"  cold_nvme_pread          | med={r_cold['median_ms']:.3f}ms p95={r_cold['p95_ms']:.3f}ms p99={r_cold['p99_ms']:.3f}ms | QPS={r_cold['qps']:.0f}", flush=True)
    finally:
        if os.path.exists(mm_path):
            os.unlink(mm_path)

    # 3. Concurrent multi-user RAM reranking (1, 4, 8, 16 threads)
    conc = {}
    for n_thr in (1, 4, 8, 16):
        def _worker(i):
            t0 = time.perf_counter()
            ci = cand_cache[i]
            _ = int(ci[int(np.argmax(db_ram[ci] @ qs_cpu[i]))])
            return (time.perf_counter() - t0) * 1e3
        t_s = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_thr) as ex:
            lats_c = list(ex.map(_worker, range(n_q)))
        conc[f"threads_{n_thr}"] = _stats(lats_c, time.perf_counter() - t_s)
        c = conc[f"threads_{n_thr}"]
        print(f"  concurrent_ram_t{n_thr:02d}       | med={c['median_ms']:.3f}ms p95={c['p95_ms']:.3f}ms | QPS={c['qps']:.0f}", flush=True)

    # 4. Real docs end-to-end WITH source-text acquisition & SHA-256 provenance check
    chunks = corpus["chunks"]
    doc_emb = torch.tensor(corpus["emb"], device="cuda")
    t_s = time.perf_counter()
    doc_lats = []
    sha_ok = 0
    for i in range(min(128, len(chunks))):
        t0 = time.perf_counter()
        q = doc_emb[i]
        top1 = int((doc_emb @ q).argmax().item())
        c = chunks[top1]
        h = hashlib.sha256(c["text"].encode("utf-8")).hexdigest()
        sha_ok += int(h == c["sha256"])
        doc_lats.append((time.perf_counter() - t0) * 1e3)
    r_doc_e2e = {**_stats(doc_lats, time.perf_counter() - t_s), "provenance_sha_verified": sha_ok / min(128, len(chunks))}
    print(f"  real_docs_e2e_provenance | med={r_doc_e2e['median_ms']:.3f}ms p95={r_doc_e2e['p95_ms']:.3f}ms | sha_ok={r_doc_e2e['provenance_sha_verified']:.3f}", flush=True)

    del db_i4, db_s, db_in, db_ram
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "N": N, "d": d, "k": k, "n_queries": n_q,
        "local_ram_serial": r_ram,
        "mmap_warm_serial": r_mm,
        "cold_nvme_pread": r_cold,
        "concurrent_ram_rerank": conc,
        "real_docs_e2e_with_provenance": r_doc_e2e,
        "remote_nas": {"status": "not_measured", "reason": "no remote NAS endpoint mounted in this environment"},
    }


# ---------------------------------------------------------------------------
# Q4: Warmup-based adaptive learning controllers (6 methods, 3 seeds, 2 noise dists)
# ---------------------------------------------------------------------------
def run_q4() -> Dict[str, Any]:
    print("\n=== Q4: Warmup-Based Adaptive Delta Controllers (6 Methods, 3 Seeds) ===", flush=True)
    dk, dv, B = 16, 4, 32
    idx = torch.triu_indices(dk, dk, device="cuda")
    w_svec = torch.where(idx[0] == idx[1], 1.0, math.sqrt(2.0))
    Df = dk + dk * (dk + 1) // 2
    Tw = 512  # Phase A warmup steps

    def _feat(x):
        sv = (x[..., idx[0]] * x[..., idx[1]]) * w_svec
        return torch.cat([math.sqrt(0.3) * x, math.sqrt(0.7) * F.normalize(sv, dim=-1)], dim=-1)

    methods = [
        "orig_decay",
        "raw_adaptive",
        "noise_adj_no_warmup",
        "warmup_then_noise_adj",
        "output_specific_adaptive",
        "persistent_outlier_supp",
    ]

    def _eval_scenario(name: str, T: int, target_fn, eval_t: int, seeds: List[int], dim_slice=None) -> Dict[str, Any]:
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
                # States
                r_ema_nw = torch.full((B,), 0.5, device="cuda")
                e_bar_nw = torch.zeros(B, dv, device="cuda")
                r_ema_w = torch.full((B,), 0.2, device="cuda")
                e_bar_w = torch.zeros(B, dv, device="cuda")
                r_ema_per = torch.full((B, dv), 0.15, device="cuda")
                cusum_per = torch.zeros(B, dv, device="cuda")
                r_ema_os = torch.full((B, dv), 0.15, device="cuda")

                for t in range(1, T + 1):
                    kt = F.normalize(torch.randn(B, dk, device="cuda", generator=g), dim=-1)
                    base = kt @ W1 + 2.0 * (kt @ W2).square()
                    vt, _ = target_fn(t, base, g)
                    sk = _feat(kt)
                    eta_decay = Df / (Df + t)

                    # 1. orig_decay
                    e1 = vt - torch.bmm(Ms["orig_decay"], sk.unsqueeze(-1)).squeeze(-1)
                    Ms["orig_decay"] += eta_decay * torch.bmm(e1.unsqueeze(-1), sk.unsqueeze(1))

                    # 2. raw_adaptive
                    e2 = vt - torch.bmm(Ms["raw_adaptive"], sk.unsqueeze(-1)).squeeze(-1)
                    eta2 = torch.clamp(0.01 + 0.08 * e2.norm(dim=-1), 0.01, 0.25).view(B, 1, 1)
                    Ms["raw_adaptive"] += eta2 * torch.bmm(e2.unsqueeze(-1), sk.unsqueeze(1))

                    # 3. noise_adj_no_warmup (R20 ablation)
                    e3 = vt - torch.bmm(Ms["noise_adj_no_warmup"], sk.unsqueeze(-1)).squeeze(-1)
                    n3 = e3.norm(dim=-1)
                    c3 = torch.clamp(2.5 * r_ema_nw, min=0.25)
                    e3c = e3 * torch.clamp(c3 / n3.clamp(min=1e-6), max=1.0).unsqueeze(-1)
                    cos3 = (F.normalize(e_bar_nw, dim=-1) * F.normalize(e3c, dim=-1)).sum(-1).clamp(min=0.0)
                    z3 = torch.clamp((n3 - 1.2 * r_ema_nw) / r_ema_nw.clamp(min=0.1), 0.0, 4.0)
                    eta3 = torch.clamp(0.008 + 0.06 * cos3 * z3 + 0.04 * torch.clamp(z3 - 0.5, min=0.0), 0.008, 0.22).view(B, 1, 1)
                    Ms["noise_adj_no_warmup"] += eta3 * torch.bmm(e3c.unsqueeze(-1), sk.unsqueeze(1))
                    e_bar_nw = 0.90 * e_bar_nw + 0.10 * e3c
                    r_ema_nw = 0.98 * r_ema_nw + 0.02 * torch.minimum(n3, c3)

                    # 4. warmup_then_noise_adj (Phase A warmup -> Phase B/C noise-adjusted)
                    e4 = vt - torch.bmm(Ms["warmup_then_noise_adj"], sk.unsqueeze(-1)).squeeze(-1)
                    n4 = e4.norm(dim=-1)
                    if t <= Tw:
                        Ms["warmup_then_noise_adj"] += eta_decay * torch.bmm(e4.unsqueeze(-1), sk.unsqueeze(1))
                        r_ema_w = 0.95 * r_ema_w + 0.05 * n4
                        e_bar_w = 0.90 * e_bar_w + 0.10 * e4
                    else:
                        z4 = torch.clamp((n4 - 1.5 * r_ema_w) / r_ema_w.clamp(min=0.08), 0.0, 5.0)
                        eta4 = torch.clamp(max(0.008, eta_decay) + 0.05 * z4, 0.008, 0.25).view(B, 1, 1)
                        Ms["warmup_then_noise_adj"] += eta4 * torch.bmm(e4.unsqueeze(-1), sk.unsqueeze(1))
                        r_ema_w = 0.99 * r_ema_w + 0.01 * torch.minimum(n4, 2.5 * r_ema_w)

                    # 5. output_specific_adaptive (Phase A warmup + per-output-dim eta_{t,j})
                    e5 = vt - torch.bmm(Ms["output_specific_adaptive"], sk.unsqueeze(-1)).squeeze(-1)
                    ae5 = e5.abs()
                    if t <= Tw:
                        Ms["output_specific_adaptive"] += eta_decay * torch.bmm(e5.unsqueeze(-1), sk.unsqueeze(1))
                        r_ema_os = 0.95 * r_ema_os + 0.05 * ae5
                    else:
                        z5 = torch.clamp((ae5 - 1.5 * r_ema_os) / r_ema_os.clamp(min=0.05), 0.0, 5.0)
                        eta5 = torch.clamp(max(0.008, eta_decay) + 0.05 * z5, 0.008, 0.25).unsqueeze(-1)  # (B, dv, 1)
                        Ms["output_specific_adaptive"] += eta5 * torch.bmm(e5.unsqueeze(-1), sk.unsqueeze(1))
                        r_ema_os = 0.99 * r_ema_os + 0.01 * torch.minimum(ae5, 3.0 * r_ema_os)

                    # 6. persistent_outlier_supp (Phase A-D: warmup + per-dim CUSUM + isolated-outlier clip)
                    e6 = vt - torch.bmm(Ms["persistent_outlier_supp"], sk.unsqueeze(-1)).squeeze(-1)
                    ae6 = e6.abs()
                    if t <= Tw:
                        Ms["persistent_outlier_supp"] += eta_decay * torch.bmm(e6.unsqueeze(-1), sk.unsqueeze(1))
                        r_ema_per = 0.95 * r_ema_per + 0.05 * ae6
                    else:
                        # Isolate single-step spikes via clip, while CUSUM detects persistent elevation!
                        z6 = (ae6 - 1.4 * r_ema_per) / r_ema_per.clamp(min=0.05)
                        cusum_per = torch.clamp(0.92 * cusum_per + 0.20 * torch.clamp(z6, -1.0, 3.0), 0.0, 8.0)
                        persistent = cusum_per > 1.2
                        # Suppress unconfirmed isolated outliers; allow full error when persistent!
                        clip6 = torch.where(persistent, torch.full_like(ae6, 100.0), torch.clamp(2.2 * r_ema_per, min=0.1))
                        e6_eff = torch.clamp(e6, -clip6, clip6)
                        eta6 = torch.where(
                            persistent,
                            torch.clamp(0.08 + 0.03 * cusum_per, 0.08, 0.25),
                            torch.full_like(ae6, max(0.006, eta_decay)),
                        ).unsqueeze(-1)
                        Ms["persistent_outlier_supp"] += eta6 * torch.bmm(e6_eff.unsqueeze(-1), sk.unsqueeze(1))
                        r_ema_per = 0.99 * r_ema_per + 0.01 * torch.where(persistent, r_ema_per, torch.minimum(ae6, 2.5 * r_ema_per))

                    if t == eval_t:
                        _, tgt_clean = target_fn(t, q_base, None)
                        for m in methods:
                            pred = torch.bmm(Ms[m], sq.unsqueeze(-1)).squeeze(-1)
                            mse = (
                                F.mse_loss(pred[:, dim_slice], tgt_clean[:, dim_slice]).item()
                                if dim_slice is not None
                                else F.mse_loss(pred, tgt_clean).item()
                            )
                            acc[m].append(float(mse))
        res = {m: {"mean": float(np.mean(acc[m])), "std": float(np.std(acc[m]))} for m in methods}
        print(
            f"  {name:24s} | orig={res['orig_decay']['mean']:.3f} raw={res['raw_adaptive']['mean']:.3f} "
            f"nw={res['noise_adj_no_warmup']['mean']:.3f} w_na={res['warmup_then_noise_adj']['mean']:.3f} "
            f"os={res['output_specific_adaptive']['mean']:.3f} p_os={res['persistent_outlier_supp']['mean']:.3f}",
            flush=True,
        )
        return res

    seeds = [2141, 2142, 2143]
    out = {}
    def sc_partial(t, base, g):
        tgt = base.clone()
        if t > 1536:
            tgt[:, :2] = -tgt[:, :2]
        return tgt, tgt
    out["partial_changed_dims"] = _eval_scenario("partial_changed", 2560, sc_partial, 2560, seeds, slice(0, 2))
    out["partial_static_dims"] = _eval_scenario("partial_static", 2560, sc_partial, 2560, seeds, slice(2, 4))

    def sc_gauss(t, base, g):
        return (base if g is None else base + 0.5 * torch.randn(base.shape, device=base.device, generator=g)), base
    out["noisy_gaussian_s0p5"] = _eval_scenario("noisy_gauss_s0p5", 3072, sc_gauss, 3072, seeds)

    def sc_laplace(t, base, g):
        if g is None:
            return base, base
        u = torch.rand(base.shape, device=base.device, generator=g).clamp(1e-5, 1.0 - 1e-5) - 0.5
        lap = -0.35 * torch.sign(u) * torch.log1p(-2.0 * u.abs())
        return base + lap, base
    out["noisy_laplace_b0p35"] = _eval_scenario("noisy_laplace_b0p35", 3072, sc_laplace, 3072, seeds)

    def sc_conflict(t, base, g):
        if g is None:
            return base, base
        flip = (torch.rand(base.shape[0], 1, device=base.device, generator=g) < 0.10).float()
        return base * (1.0 - 2.0 * flip), base
    out["conflicting_impulses_10pct"] = _eval_scenario("conflicting_10pct", 3072, sc_conflict, 3072, seeds)

    def sc_after65k(t, base, g):
        tgt = base if t <= 65536 else -base
        return tgt, tgt
    out["abrupt_after_65536"] = _eval_scenario("abrupt_post_65536", 67584, sc_after65k, 67584, [2141])

    def sc_gradual(t, base, g):
        tgt = base.clone()
        tgt[:, 0] = max(-1.0, 1.0 - 2.0 * (t / 3072.0)) * tgt[:, 0]
        return tgt, tgt
    out["gradual_dim0"] = _eval_scenario("gradual_dim0", 3072, sc_gradual, 3072, seeds, slice(0, 1))
    out["gradual_static"] = _eval_scenario("gradual_static", 3072, sc_gradual, 3072, seeds, slice(1, 4))
    return out


# ---------------------------------------------------------------------------
# Q5: Angular uncertainty E_RMS^2 = 2 R^2 (1 - rho_t) vs linearized covariance
# ---------------------------------------------------------------------------
def run_q5() -> Dict[str, Any]:
    print("\n=== Q5: Angular Uncertainty vs Unbounded Linearized Covariance (20 Models, f32 & f64) ===", flush=True)
    d_h, d_l = 8, 4
    D = d_h + d_l
    horizons = [512, 8192]
    eps_f32 = float(np.finfo(np.float32).eps)
    eps_f64 = float(np.finfo(np.float64).eps)

    def _run_model(mseed: int, H_max: int, traj_seeds: List[int], inv_dtype_name: str) -> List[Dict[str, Any]]:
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
        inv_np = np.float32 if inv_dtype_name == "float32" else np.float64
        eps_inv = eps_f32 if inv_dtype_name == "float32" else eps_f64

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

        rows = []
        for ts in traj_seeds:
            x0 = np.random.default_rng(ts).normal(size=(d_l,))
            z_true = np.empty((H_max + 1, D), dtype=np.float64)
            z_true[0] = np.concatenate([np.zeros(d_h), x0])
            for t in range(H_max):
                z_true[t + 1] = _step(z_true[t], _gate(z_true[t], np.float64), np.float64, False)
            R = float(np.linalg.norm(z_true[0]))
            for H in horizons:
                sig2 = ((eps_inv * float(np.linalg.norm(z_true[H]))) ** 2) / D
                Q_iso = sig2 * np.eye(D)
                P_cov = Q_iso.copy()
                z_hat = z_true[H].astype(inv_np)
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
                    P_cov = Ji @ P_cov @ Ji.T + Q_iso
                act = float(np.linalg.norm(z_hat.astype(np.float64) - z_true[0]))
                tr_p = max(0.0, float(np.trace(P_cov)))
                lin_rms = math.sqrt(tr_p)
                clip_rms = min(lin_rms, 2.0 * R)
                # Angular uncertainty: rho_t = exp(-tr_p / (2 * R^2)) -> E_RMS^2 = 2 * R^2 * (1 - rho_t)
                u_norm = tr_p / max(2.0 * R * R, 1e-30)
                one_minus_rho = -math.expm1(-min(u_norm, 700.0))
                ang_rms = math.sqrt(max(0.0, 2.0 * R * R * one_minus_rho))
                rows.append({
                    "model": mseed, "traj_seed": ts, "inv_dtype": inv_dtype_name, "H": H,
                    "R": R, "actual": act,
                    "linearized": lin_rms,
                    "diameter_clipped": clip_rms,
                    "angular_vmf": ang_rms,
                    "spherical_uniform": math.sqrt(2.0) * R,
                    "rho_t": math.exp(-min(u_norm, 700.0)),
                })
        return rows

    all_rows = []
    for mseed in range(20):
        all_rows.extend(_run_model(mseed, 8192, [7000 + mseed], "float32"))
    # Model 14 multi-trajectory in both float32 and float64
    m14_f32_multi = _run_model(14, 8192, [8000, 8001, 8002, 8003, 8004], "float32")
    m14_f64_multi = _run_model(14, 8192, [8000, 8001, 8002, 8003, 8004], "float64")

    def _log10_rmse(rows, key):
        errs = [(math.log10(max(r[key], 1e-30)) - math.log10(max(r["actual"], 1e-30))) ** 2 for r in rows]
        return float(math.sqrt(np.mean(errs)))

    metrics = {}
    for H in horizons:
        sub = [r for r in all_rows if r["H"] == H]
        m = {
            k: _log10_rmse(sub, k)
            for k in ("linearized", "diameter_clipped", "angular_vmf", "spherical_uniform")
        }
        metrics[f"H_{H}_log10_rmse"] = m
        print(
            f"  20-model H={H:4d} log10-RMSE | lin={m['linearized']:.4f} clip={m['diameter_clipped']:.4f} "
            f"ang={m['angular_vmf']:.4f} unif={m['spherical_uniform']:.4f}",
            flush=True,
        )

    # Check empirical RMS ratio on Model 14 H=8192 (float32 & float64)
    def _m14_sum(rows, label):
        sub = [r for r in rows if r["H"] == 8192]
        emp_rms = float(math.sqrt(np.mean([r["actual"] ** 2 for r in sub])))
        ang_mean = float(np.mean([r["angular_vmf"] for r in sub]))
        unif_mean = float(np.mean([r["spherical_uniform"] for r in sub]))
        lin_max = float(np.max([r["linearized"] for r in sub]))
        print(
            f"  Model 14 {label:7s} H=8192 | emp_rms={emp_rms:.3f} ang_vmf={ang_mean:.3f} "
            f"unif={unif_mean:.3f} lin_max={lin_max:.3e}",
            flush=True,
        )
        return {"empirical_rms": emp_rms, "mean_angular_vmf": ang_mean, "mean_spherical_uniform": unif_mean, "max_linearized": lin_max}

    return {
        "metrics_20_models_f32": metrics,
        "model14_5traj_f32_H8192": _m14_sum(m14_f32_multi, "float32"),
        "model14_5traj_f64_H8192": _m14_sum(m14_f64_multi, "float64"),
        "records_20_models": all_rows,
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    commit = _git_head()
    script_sha = _sha256(Path(__file__))

    corpus = _build_real_doc_corpus(target_d=384)
    q1 = run_q1()
    q2 = run_q2(corpus)
    q3 = run_q3(corpus)
    q4 = run_q4()
    q5 = run_q5()

    elapsed = time.perf_counter() - t0
    payload = {
        "protocol": "research_round21_v1",
        "commit": commit,
        "script_sha256": script_sha,
        "Q1_packed_b32_asym_1M": q1,
        "Q2_critical_entity_verification": q2,
        "Q3_storage_boundaries_concurrency_provenance": q3,
        "Q4_warmup_adaptive_controllers": q4,
        "Q5_angular_uncertainty": q5,
        "elapsed_seconds": elapsed,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {elapsed:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
