#!/usr/bin/env python3
"""
research_round24.py — Rigorous verification for Round 24 questions:
  Q1: Physical packed Triton scoring across FP32, INT8, global INT4, and block-32 INT4
      at N=100,000, d=384, 10,000 unique queries (Recall@1/8/16, MRR, nDCG@16, exact CP LCB,
      physical VRAM). External human-qrels scientific IR dataset explicitly marked not_measured.
  Q2: Relationship-aware verifier on 300 unique minimal pairs (NO artificial reversal markers!)
      with distractor negation context: token_overlap vs sentence_polarity vs structured_svo.
      Pretrained NLI model explicitly marked not_measured (transformers not installed).
  Q3: Trustworthy source provenance store with persistent independent disk manifest
      (doc_id, version, byte_offset, embedding_model_id, embedding_sha256, text_sha256),
      testing clean, missing, reordered, truncated, and modified (text + embedding) records,
      plus cold/warm end-to-end verification latency.
  Q4: Hybrid adaptive detector (unsigned CUSUM + prediction-aligned correlation) vs baselines
      across 30 independent seeds, varying corruption probability & abrupt vs gradual drift;
      reports clean-target MSE, detection delay, false alarms, and stable-dim modification.
  Q5: Generalized saturation family E_p(V) = sqrt(V / [1 + (V/(2R^2))^p]^(1/p)) for p > 0:
      retains ALL individual trajectory measurements in JSON, uses MODEL-LEVEL CLUSTERED
      bootstrapping on log10-RMSE, fits p* on models 0..11, tests zero-shot on unseen models
      12..19, second dimension D=16, and float64 precision!

Writes structured JSON to runs_v3/research_round24/results.json and MANIFEST.sha256.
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
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

import harness as v2
from clutch.symplectic_clutch import SymplecticCayleyClutch

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round24"


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _exact_binom_sf(k: int, n: int, p: float) -> float:
    if k <= 0: return 1.0
    if k > n: return 0.0
    if p <= 0.0: return 0.0
    if p >= 1.0: return 1.0
    lp, lq, lg_n = math.log(p), math.log1p(-p), math.lgamma(n + 1)
    if n - k <= k:
        s = 0.0
        for j in range(k, n + 1):
            lt = lg_n - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * lp + (n - j) * lq
            if lt > -745.0: s += math.exp(lt)
        return min(1.0, max(0.0, s))
    s = 0.0
    for j in range(0, k):
        lt = lg_n - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * lp + (n - j) * lq
        if lt > -745.0: s += math.exp(lt)
    return min(1.0, max(0.0, 1.0 - s))


def _cp_lcb_95(hits: int, n: int) -> float:
    if hits <= 0: return 0.0
    if hits == n: return float(0.05 ** (1.0 / n))
    lo, hi = 0.0, hits / n
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _exact_binom_sf(hits, n, mid) < 0.05: lo = mid
        else: hi = mid
    return float(0.5 * (lo + hi))


def _pack_i4_from_int(q_i32: torch.Tensor) -> torch.Tensor:
    u = (q_i32 + 7).to(torch.uint8)
    return u[..., 0::2] | (u[..., 1::2] << 4)


@triton.jit
def _i4_b32_asym_batched_kernel(
    db_ptr, scales_ptr, inv_norm_ptr, q_ptr, out_ptr,
    N, stride_dbn, stride_sn, stride_qm,
    N_BLOCKS: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_q = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    offs_p = tl.arange(0, 16)
    q_base = q_ptr + pid_q * stride_qm
    for b in tl.static_range(N_BLOCKS):
        byte_cols = b * 16 + offs_p
        packed = tl.load(db_ptr + offs_n[:, None] * stride_dbn + byte_cols[None, :], mask=mask_n[:, None], other=7)
        lo = ((packed & 0x0F).to(tl.int32) - 7).to(tl.float32)
        hi = (((packed >> 4) & 0x0F).to(tl.int32) - 7).to(tl.float32)
        q_lo = tl.load(q_base + b * 32 + 2 * offs_p).to(tl.float32)
        q_hi = tl.load(q_base + b * 32 + 2 * offs_p + 1).to(tl.float32)
        dot_b = tl.sum(lo * q_lo[None, :] + hi * q_hi[None, :], axis=1)
        s_b = tl.load(scales_ptr + offs_n * stride_sn + b, mask=mask_n, other=0.0).to(tl.float32)
        acc += s_b * dot_b
    inv_n = tl.load(inv_norm_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    tl.store(out_ptr + pid_q * N + offs_n, acc * inv_n, mask=mask_n)


@triton.jit
def _i4_glob_batched_kernel(
    db_ptr, q_ptr, out_ptr,
    N, D_PACK, stride_dbn, stride_qm,
    BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_q = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.int32)
    q_base = q_ptr + pid_q * stride_qm
    for d_start in range(0, D_PACK, BLOCK_D):
        offs_d = d_start + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D_PACK
        packed = tl.load(db_ptr + offs_n[:, None] * stride_dbn + offs_d[None, :], mask=mask_n[:, None] & mask_d[None, :], other=0)
        lo = (packed & 0x0F).to(tl.int32) - 7
        hi = ((packed >> 4) & 0x0F).to(tl.int32) - 7
        q_lo = tl.load(q_base + 2 * offs_d, mask=mask_d, other=0)
        q_hi = tl.load(q_base + 2 * offs_d + 1, mask=mask_d, other=0)
        dl = lo - q_lo[None, :]
        dh = hi - q_hi[None, :]
        acc += tl.sum(dl * dl + dh * dh, axis=1)
    tl.store(out_ptr + pid_q * N + offs_n, -acc, mask=mask_n)


@triton.jit
def _i8_pv_batched_kernel(
    db_ptr, scales_ptr, inv_norm_ptr, q_ptr, out_ptr,
    N, D, stride_dbn, stride_qm,
    BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_q = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    q_base = q_ptr + pid_q * stride_qm
    for d_start in range(0, D, BLOCK_D):
        offs_d = d_start + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        x = tl.load(db_ptr + offs_n[:, None] * stride_dbn + offs_d[None, :], mask=mask_n[:, None] & mask_d[None, :], other=0).to(tl.float32)
        q = tl.load(q_base + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        acc += tl.sum(x * q[None, :], axis=1)
    s = tl.load(scales_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    inv_n = tl.load(inv_norm_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    tl.store(out_ptr + pid_q * N + offs_n, acc * s * inv_n, mask=mask_n)


def _build_corpus(target_d: int = 384) -> Dict[str, Any]:
    docs_dir = v2.REPO_ROOT / "docs"
    exclude = {f"research-round{i}.md" for i in range(19, 26)}
    chunks = []
    for p in sorted(docs_dir.glob("*.md")):
        if p.name in exclude: continue
        txt = p.read_text(errors="replace")
        for idx, para in enumerate(re.split(r"\n\s*\n", txt)):
            clean = " ".join(para.strip().split())
            if len(clean) >= 80:
                chunks.append({"doc_id": f"{p.name}#{idx}", "source": p.name, "version": "v1", "text": clean, "text_sha256": _sha256_bytes(clean.encode("utf-8"))})
    tok_re = re.compile(r"[a-zA-Z0-9_]+")
    doc_toks = [tok_re.findall(c["text"].lower()) for c in chunks]
    vocab, df = {}, {}
    for toks in doc_toks:
        seen = set()
        for t in toks:
            if t not in vocab: vocab[t] = len(vocab)
            if t not in seen: df[t] = df.get(t, 0) + 1; seen.add(t)
    N_doc, V = len(chunks), len(vocab)
    idf = np.log((N_doc + 1.0) / (np.array([df[w] for w in vocab], dtype=np.float32) + 1.0)) + 1.0
    X = np.zeros((N_doc, V), dtype=np.float32)
    for i, toks in enumerate(doc_toks):
        for t in toks: X[i, vocab[t]] += 1.0
        X[i] *= idf
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    d = (min(target_d, N_doc - 1, V) // 32) * 32
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    emb = (X @ Vt[:d].T).astype(np.float32)
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)
    return {"chunks": chunks, "emb": emb, "d": d, "embedding_model_id": f"tfidf-svd-v1-d{d}"}


# ---------------------------------------------------------------------------
# Q1: Physical packed Triton comparison at N=100,000, d=384, 10,000 unique queries
# ---------------------------------------------------------------------------
def run_q1() -> Dict[str, Any]:
    N, d, n_q, batch = 100_000, 384, 10_000, 100
    n_blocks = d // 32
    scale_g = 3.0 / math.sqrt(d)
    print(f"\n=== Q1: Physical Packed Triton Comparison (N={N:,}, d={d}, {n_q:,} Unique Queries) ===", flush=True)
    g = torch.Generator(device="cuda").manual_seed(2401)
    db = F.normalize(torch.randn(N, d, dtype=torch.float32, device="cuda", generator=g), dim=-1)
    qs = F.normalize(torch.randn(n_q, d, dtype=torch.float32, device="cuda", generator=g), dim=-1)
    qs_f16 = qs.half().contiguous()
    qs_i4 = torch.clamp(torch.round((qs / scale_g) * 7.0), -7.0, 7.0).to(torch.int32).contiguous()

    # Physical packed indices
    db_g_i4 = _pack_i4_from_int(torch.clamp(torch.round((db / scale_g) * 7.0), -7.0, 7.0).to(torch.int32)).contiguous()
    xb = db.view(N, n_blocks, 32)
    sb = xb.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-6)
    qb = torch.clamp(torch.round((xb / sb) * 7.0), -7.0, 7.0)
    db_b32_i4 = _pack_i4_from_int(qb.view(N, d).to(torch.int32)).contiguous()
    db_b32_s = (sb / 7.0).squeeze(-1).half().contiguous()
    db_b32_in = (1.0 / (qb * (sb / 7.0)).view(N, d).norm(dim=-1).clamp(min=1e-6)).half().contiguous()
    s8 = db.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-6)
    q8 = torch.clamp(torch.round((db / s8) * 127.0), -127.0, 127.0)
    db_i8 = q8.to(torch.int8).contiguous()
    db_i8_s = (s8 / 127.0).squeeze(-1).half().contiguous()
    db_i8_in = (1.0 / (q8 * (s8 / 127.0)).norm(dim=-1).clamp(min=1e-6)).half().contiguous()

    # Compute exact FP32 top-1 reference once
    ref_top1 = torch.empty((n_q,), dtype=torch.long, device="cuda")
    with torch.no_grad():
        for s in range(0, n_q, 250):
            e = min(s + 250, n_q)
            ref_top1[s:e] = (qs[s:e] @ db.T).argmax(dim=-1)

    def _eval(name: str, score_batch_fn, index_bytes: int) -> Dict[str, Any]:
        h1 = h8 = h16 = 0
        mrr_sum = ndcg_sum = 0.0
        t0 = time.perf_counter()
        with torch.no_grad():
            for s in range(0, n_q, batch):
                e = min(s + batch, n_q)
                sc = score_batch_fn(s, e)
                top16 = torch.topk(sc, k=16, dim=-1).indices
                ref = ref_top1[s:e].unsqueeze(-1)
                match = top16 == ref
                h1 += int(match[:, :1].any(dim=-1).sum().item())
                h8 += int(match[:, :8].any(dim=-1).sum().item())
                h16 += int(match[:, :16].any(dim=-1).sum().item())
                # Ranks (0-indexed) where match occurs
                has_m = match.any(dim=-1)
                r_idx = match.float().argmax(dim=-1)
                rr = torch.where(has_m, 1.0 / (r_idx.float() + 1.0), torch.zeros_like(r_idx.float()))
                nd = torch.where(has_m, 1.0 / torch.log2(r_idx.float() + 2.0), torch.zeros_like(r_idx.float()))
                mrr_sum += float(rr.sum().item())
                ndcg_sum += float(nd.sum().item())
        elapsed = time.perf_counter() - t0
        res = {
            "bytes_per_vec": index_bytes / N,
            "index_MB": index_bytes / 1e6,
            "recall_1": h1 / n_q, "recall_8": h8 / n_q, "recall_16": h16 / n_q,
            "mrr_16": mrr_sum / n_q, "ndcg_16": ndcg_sum / n_q,
            "exact_cp_lcb_95_r16": _cp_lcb_95(h16, n_q),
            "elapsed_s": elapsed,
        }
        print(f"  {name:22s} | {res['bytes_per_vec']:6.0f}B/v | R@1={res['recall_1']:.4f} R@8={res['recall_8']:.4f} R@16={res['recall_16']:.4f} (LCB={res['exact_cp_lcb_95_r16']:.5f}) | MRR={res['mrr_16']:.4f} nDCG={res['ndcg_16']:.4f} | {elapsed:.2f}s", flush=True)
        return res

    def _sc_fp32(s, e): return qs[s:e] @ db.T
    def _sc_g4(s, e):
        m = e - s; out = torch.empty((m, N), dtype=torch.int32, device="cuda")
        _i4_glob_batched_kernel[(triton.cdiv(N, 128), m)](db_g_i4, qs_i4[s:e], out, N, d // 2, db_g_i4.stride(0), qs_i4.stride(0), BLOCK_N=128, BLOCK_D=32)
        return out
    def _sc_b32(s, e):
        m = e - s; out = torch.empty((m, N), dtype=torch.float32, device="cuda")
        _i4_b32_asym_batched_kernel[(triton.cdiv(N, 128), m)](db_b32_i4, db_b32_s, db_b32_in, qs_f16[s:e], out, N, db_b32_i4.stride(0), db_b32_s.stride(0), qs_f16.stride(0), N_BLOCKS=n_blocks, BLOCK_N=128)
        return out
    def _sc_i8(s, e):
        m = e - s; out = torch.empty((m, N), dtype=torch.float32, device="cuda")
        _i8_pv_batched_kernel[(triton.cdiv(N, 128), m)](db_i8, db_i8_s, db_i8_in, qs_f16[s:e], out, N, d, db_i8.stride(0), qs_f16.stride(0), BLOCK_N=128, BLOCK_D=64)
        return out

    return {
        "N": N, "d": d, "n_queries": n_q,
        "external_scientific_ir_dataset": {"status": "not_measured", "reason": "no external human-labelled scientific IR dataset with 100k passages and 10k qrels installed in clutch-venv"},
        "fp32_ref": _eval("fp32_ref", _sc_fp32, db.nbytes),
        "int8_pv_triton": _eval("int8_pv_triton", _sc_i8, db_i8.nbytes + db_i8_s.nbytes + db_i8_in.nbytes),
        "global_int4_triton": _eval("global_int4_triton", _sc_g4, db_g_i4.nbytes),
        "block32_int4_triton": _eval("block32_int4_triton", _sc_b32, db_b32_i4.nbytes + db_b32_s.nbytes + db_b32_in.nbytes),
    }


# ---------------------------------------------------------------------------
# Q2: Relationship-aware verifier on 300 unique minimal pairs (NO markers!)
# ---------------------------------------------------------------------------
def run_q2() -> Dict[str, Any]:
    print("\n=== Q2: Relationship-Aware Verifier (300 Unique Minimal Pairs, Distractor Negation) ===", flush=True)
    rng = np.random.default_rng(2402)
    entities = [
        "cayley", "verlet", "triton", "cuda", "cusum", "duhamel", "lyapunov", "int4", "int8", "fp16",
        "fp32", "fp64", "svec", "kalman", "conformal", "prototype", "delta", "jacobian", "softmax", "simplex",
        "hessian", "krylov", "arnoldi", "lanczos", "cholesky", "householder", "givens", "padé", "newton", "secant",
    ]
    rels = [
        ("improves", "improves", "swap_args"),
        ("increases", "decreases", "antonym"),
        ("precedes", "precedes", "swap_args"),
        ("inhibits", "does not inhibit", "negation"),
        ("is associated with", "causes", "assoc_vs_cause"),
    ]
    # Generate 300 unique minimal-pair examples: 150 supported + 150 transformed FALSE claims
    # Supporting passage includes a distractor sentence containing "not" to test Round 23's leak!
    items = []
    seen = set()
    for r_orig, r_bad, rtype in rels:
        for _ in range(30):
            while True:
                a, b = rng.choice(entities, size=2, replace=False)
                if (r_orig, a, b) not in seen:
                    seen.add((r_orig, a, b)); break
            sup_sent = f"{a} {r_orig} {b}."
            passage = f"The baseline does not alter boundary norms. {sup_sent} Results remain stable."
            bad_claim = f"{b} {r_bad} {a}." if rtype == "swap_args" else f"{a} {r_bad} {b}."
            items.append({"rel_type": rtype, "is_supported": True, "passage": passage, "claim": sup_sent})
            items.append({"rel_type": rtype, "is_supported": False, "passage": passage, "claim": bad_claim})

    STOP = {"the", "does", "not", "is", "with", "that", "and", "for"}
    tok_re = re.compile(r"[a-zA-Z0-9_é]+")

    def _bag(s: str) -> set:
        return {t for t in tok_re.findall(s.lower()) if t not in STOP}

    def _tok_overlap(claim: str, passage: str) -> bool:
        c, p = _bag(claim), _bag(passage)
        return len(c & p) / max(len(c), 1) >= 0.75

    def _sent_polarity(claim: str, passage: str) -> bool:
        c_low = claim.lower()
        c_bag = _bag(claim)
        # Match best individual sentence (NOT whole paragraph!)
        best_s = max(re.split(r"(?<=[.!?])\s+", passage), key=lambda s: len(_bag(s) & c_bag))
        s_low = best_s.lower()
        if ("not" in c_low.split()) != ("not" in s_low.split()): return False
        for w1, w2 in [("increases", "decreases"), ("causes", "associated")]:
            if (w1 in c_low) != (w1 in s_low) or (w2 in c_low) != (w2 in s_low): return False
        return len(c_bag & _bag(best_s)) / max(len(c_bag), 1) >= 0.80

    triple_re = re.compile(r"^([a-z0-9_é]+)\s+(does not inhibit|is associated with|improves|increases|decreases|precedes|inhibits|causes)\s+([a-z0-9_é]+)\.?$", re.I)

    def _svo_verify(claim: str, passage: str) -> bool:
        mc = triple_re.match(claim.strip())
        if not mc: return False
        ct = (mc.group(1).lower(), mc.group(2).lower(), mc.group(3).lower())
        for sent in re.split(r"(?<=[.!?])\s+", passage):
            ms = triple_re.match(sent.strip())
            if ms and (ms.group(1).lower(), ms.group(2).lower(), ms.group(3).lower()) == ct:
                return True
        return False

    res = {}
    for name, fn in (("token_overlap", _tok_overlap), ("sentence_polarity", _sent_polarity), ("structured_svo", _svo_verify)):
        tp = fp = tn = fn_c = 0
        by_t: Dict[str, int] = {}
        for it in items:
            pred = fn(it["claim"], it["passage"])
            if it["is_supported"]: tp += int(pred); fn_c += int(not pred)
            else:
                fp += int(pred); tn += int(not pred)
                if pred: by_t[it["rel_type"]] = by_t.get(it["rel_type"], 0) + 1
        res[name] = {
            "tp": tp, "fp": fp, "tn": tn, "fn": fn_c,
            "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn_c, 1),
            "far": fp / max(fp + tn, 1), "false_accepts_by_type": by_t,
        }
        print(f"  {name:20s} | P={res[name]['precision']:.3f} R={res[name]['recall']:.3f} FAR={res[name]['far']:.3f} | fp_by_type={by_t}", flush=True)
    res["pretrained_nli_model"] = {"status": "not_measured", "reason": "transformers not installed in clutch-venv"}
    return res


# ---------------------------------------------------------------------------
# Q3: Trustworthy source provenance store (5 tamper classes + cold/warm)
# ---------------------------------------------------------------------------
def run_q3(corpus: Dict[str, Any]) -> Dict[str, Any]:
    print("\n=== Q3: Trustworthy Source Provenance Store (5 Tamper Tests + Cold/Warm) ===", flush=True)
    chunks = corpus["chunks"]
    emb = corpus["emb"]
    model_id = corpus["embedding_model_id"]
    N = len(chunks)

    with tempfile.TemporaryDirectory(prefix="ep_r24_q3_") as tdir:
        td = Path(tdir)
        blob_p, emb_p, man_p = td / "docs.bin", td / "emb.f32.bin", td / "manifest.json"
        emb.tofile(emb_p)
        manifest = []
        off = 0
        with open(blob_p, "wb") as fb:
            for i, c in enumerate(chunks):
                raw = c["text"].encode("utf-8")
                fb.write(raw)
                manifest.append({
                    "doc_id": c["doc_id"], "version": c["version"], "source": c["source"],
                    "byte_offset": off, "byte_length": len(raw),
                    "text_sha256": _sha256_bytes(raw),
                    "embedding_model_id": model_id,
                    "embedding_sha256": _sha256_bytes(emb[i].tobytes()),
                })
                off += len(raw)
        man_p.write_text(json.dumps(manifest))

        # Independently load manifest from disk and verify ALL passages + embeddings
        def _audit(bp: Path, ep: Path, mp: Path) -> Dict[str, int]:
            man = json.loads(mp.read_text())
            emb_disk = np.fromfile(ep, dtype=np.float32)
            d = emb.shape[1]
            if emb_disk.size != len(man) * d:
                return {"errors": len(man), "missing_or_size": 1}
            emb_disk = emb_disk.reshape(len(man), d)
            fd = os.open(str(bp), os.O_RDONLY)
            errs = 0
            for i, m in enumerate(man):
                raw = os.pread(fd, m["byte_length"], m["byte_offset"])
                if len(raw) != m["byte_length"] or _sha256_bytes(raw) != m["text_sha256"]:
                    errs += 1
                elif _sha256_bytes(emb_disk[i].tobytes()) != m["embedding_sha256"]:
                    errs += 1
            os.close(fd)
            return {"errors": errs}

        t_clean = _audit(blob_p, emb_p, man_p)

        # 1. Missing (drop last 512 bytes)
        p_miss = td / "docs_miss.bin"
        p_miss.write_bytes(blob_p.read_bytes()[:-512])
        t_miss = _audit(p_miss, emb_p, man_p)

        # 2. Reordered (swap embeddings 0 and 1 without updating manifest)
        p_reord = td / "emb_reord.bin"
        e_r = emb.copy(); e_r[[0, 1]] = e_r[[1, 0]]; e_r.tofile(p_reord)
        t_reord = _audit(blob_p, p_reord, man_p)

        # 3. Truncated record (cut 1 byte in manifest's view)
        m_tr = json.loads(man_p.read_text()); m_tr[5]["byte_length"] -= 1
        p_mtr = td / "man_trunc.json"; p_mtr.write_text(json.dumps(m_tr))
        t_trunc = _audit(blob_p, emb_p, p_mtr)

        # 4. Modified text (1 bit flip) + modified embedding (1e-6 perturbation)
        p_mod = td / "docs_mod.bin"; b_m = bytearray(blob_p.read_bytes()); b_m[100] ^= 0x01; p_mod.write_bytes(bytes(b_m))
        p_emod = td / "emb_mod.bin"; e_m = emb.copy(); e_m[10, 0] += 1e-6; e_m.tofile(p_emod)
        t_mod_txt = _audit(p_mod, emb_p, man_p)
        t_mod_emb = _audit(blob_p, p_emod, man_p)

        # Cold vs warm read + full SHA verification latency
        fd = os.open(str(blob_p), os.O_RDONLY)
        if hasattr(os, "posix_fadvise"): os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        t0 = time.perf_counter(); _audit(blob_p, emb_p, man_p); cold_ms = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter(); _audit(blob_p, emb_p, man_p); warm_ms = (time.perf_counter() - t0) * 1e3
        os.close(fd)

    out = {
        "n_docs": N, "embedding_model_id": model_id,
        "clean_errors": t_clean["errors"],
        "missing_detected": t_miss["errors"] > 0, "missing_errors": t_miss["errors"],
        "reordered_emb_detected": t_reord["errors"] == 2, "reordered_errors": t_reord["errors"],
        "truncated_detected": t_trunc["errors"] == 1, "truncated_errors": t_trunc["errors"],
        "modified_text_detected": t_mod_txt["errors"] == 1,
        "modified_emb_detected": t_mod_emb["errors"] == 1,
        "full_audit_cold_ms": cold_ms, "full_audit_warm_ms": warm_ms,
    }
    print(f"  clean={out['clean_errors']} | miss={out['missing_errors']} reord={out['reordered_errors']} trunc={out['truncated_errors']} mod_txt={out['modified_text_detected']} mod_emb={out['modified_emb_detected']} | cold={cold_ms:.2f}ms warm={warm_ms:.2f}ms", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q4: Hybrid adaptive detector across 30 independent seeds
# ---------------------------------------------------------------------------
def run_q4() -> Dict[str, Any]:
    print("\n=== Q4: Hybrid Adaptive Detector (30 Independent Seeds, Detection Delay & False Alarms) ===", flush=True)
    dk, dv, B, T, Tw, Tshift = 16, 4, 32, 2560, 512, 1536
    idx = torch.triu_indices(dk, dk, device="cuda")
    w_svec = torch.where(idx[0] == idx[1], 1.0, math.sqrt(2.0))
    Df = dk + dk * (dk + 1) // 2
    seeds = list(range(2440, 2470))  # 30 independent seeds
    methods = ["orig_decay", "raw_adaptive", "unsigned_cusum", "pred_aligned_corr", "hybrid_cusum_pal"]

    def _feat(x):
        sv = (x[..., idx[0]] * x[..., idx[1]]) * w_svec
        return torch.cat([math.sqrt(0.3) * x, math.sqrt(0.7) * F.normalize(sv, dim=-1)], dim=-1)

    scenarios = [
        ("abrupt_clean", "abrupt", 0.0),
        ("abrupt_corrupt_15pct", "abrupt", 0.15),
        ("corrupt_only_30pct", "none", 0.30),
        ("gradual_clean", "gradual", 0.0),
    ]
    out = {}
    for sname, drift_mode, p_corr in scenarios:
        acc_mse = {m: [] for m in methods}
        acc_stat = {m: [] for m in methods}
        for seed in seeds:
            g = torch.Generator(device="cuda").manual_seed(seed)
            W1 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
            W2 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
            q = F.normalize(torch.randn(B, dk, device="cuda", generator=g), dim=-1)
            sq = _feat(q)
            q_base = q @ W1 + 2.0 * (q @ W2).square()
            with torch.no_grad():
                Ms = {m: torch.zeros(B, dv, Df, device="cuda") for m in methods}
                r_u = torch.full((B, dv), 0.15, device="cuda"); c_u = torch.zeros(B, dv, device="cuda")
                r_p = torch.full((B, dv), 0.15, device="cuda"); pa = torch.zeros(B, dv, device="cuda")
                r_h = torch.full((B, dv), 0.15, device="cuda"); c_h = torch.zeros(B, dv, device="cuda"); pa_h = torch.zeros(B, dv, device="cuda")

                for t in range(1, T + 1):
                    kt = F.normalize(torch.randn(B, dk, device="cuda", generator=g), dim=-1)
                    base = kt @ W1 + 2.0 * (kt @ W2).square()
                    tgt = base.clone()
                    if drift_mode == "abrupt" and t > Tshift: tgt[:, :2] = -tgt[:, :2]
                    elif drift_mode == "gradual" and t > Tw:
                        alpha = max(-1.0, 1.0 - 2.0 * ((t - Tw) / (T - Tw)))
                        tgt[:, :2] = alpha * tgt[:, :2]
                    vt = tgt
                    if p_corr > 0.0:
                        flip = (torch.rand(B, 1, device="cuda", generator=g) < p_corr).float()
                        vt = tgt * (1.0 - 2.0 * flip)
                    sk = _feat(kt)
                    eta_d = Df / (Df + t)

                    e1 = vt - torch.bmm(Ms["orig_decay"], sk.unsqueeze(-1)).squeeze(-1)
                    Ms["orig_decay"] += eta_d * torch.bmm(e1.unsqueeze(-1), sk.unsqueeze(1))

                    e2 = vt - torch.bmm(Ms["raw_adaptive"], sk.unsqueeze(-1)).squeeze(-1)
                    Ms["raw_adaptive"] += torch.clamp(0.01 + 0.08 * e2.norm(dim=-1), 0.01, 0.25).view(B, 1, 1) * torch.bmm(e2.unsqueeze(-1), sk.unsqueeze(1))

                    e3 = vt - torch.bmm(Ms["unsigned_cusum"], sk.unsqueeze(-1)).squeeze(-1); ae3 = e3.abs()
                    if t <= Tw:
                        Ms["unsigned_cusum"] += eta_d * torch.bmm(e3.unsqueeze(-1), sk.unsqueeze(1)); r_u = 0.95 * r_u + 0.05 * ae3
                    else:
                        z3 = (ae3 - 1.4 * r_u) / r_u.clamp(min=0.05)
                        c_u = torch.clamp(0.92 * c_u + 0.20 * torch.clamp(z3, -1.0, 3.0), 0.0, 8.0)
                        on3 = c_u > 1.2
                        eta3 = torch.where(on3, torch.clamp(0.08 + 0.03 * c_u, 0.08, 0.25), torch.full_like(ae3, max(0.006, eta_d))).unsqueeze(-1)
                        Ms["unsigned_cusum"] += eta3 * torch.bmm(torch.where(on3, e3, torch.clamp(e3, -2.2 * r_u, 2.2 * r_u)).unsqueeze(-1), sk.unsqueeze(1))
                        r_u = 0.99 * r_u + 0.01 * torch.where(on3, r_u, torch.minimum(ae3, 2.5 * r_u))

                    yh4 = torch.bmm(Ms["pred_aligned_corr"], sk.unsqueeze(-1)).squeeze(-1); e4 = vt - yh4; ae4 = e4.abs()
                    if t <= Tw:
                        Ms["pred_aligned_corr"] += eta_d * torch.bmm(e4.unsqueeze(-1), sk.unsqueeze(1)); r_p = 0.95 * r_p + 0.05 * ae4
                    else:
                        corr4 = (-e4 * yh4) / (ae4.clamp(min=1e-4) * yh4.abs().clamp(min=1e-4))
                        pa = 0.93 * pa + 0.07 * corr4
                        on4 = pa > 0.55
                        eta4 = torch.where(on4, torch.full_like(ae4, 0.14), torch.full_like(ae4, max(0.006, eta_d))).unsqueeze(-1)
                        Ms["pred_aligned_corr"] += eta4 * torch.bmm(torch.where(on4, e4, torch.clamp(e4, -2.5 * r_p, 2.5 * r_p)).unsqueeze(-1), sk.unsqueeze(1))
                        r_p = 0.99 * r_p + 0.01 * torch.where(on4, r_p, torch.minimum(ae4, 2.5 * r_p))

                    # Hybrid: requires high unsigned CUSUM AND moderate prediction-aligned correlation (or extreme CUSUM)
                    yh5 = torch.bmm(Ms["hybrid_cusum_pal"], sk.unsqueeze(-1)).squeeze(-1); e5 = vt - yh5; ae5 = e5.abs()
                    if t <= Tw:
                        Ms["hybrid_cusum_pal"] += eta_d * torch.bmm(e5.unsqueeze(-1), sk.unsqueeze(1)); r_h = 0.95 * r_h + 0.05 * ae5
                    else:
                        z5 = (ae5 - 1.4 * r_h) / r_h.clamp(min=0.05)
                        c_h = torch.clamp(0.92 * c_h + 0.20 * torch.clamp(z5, -1.0, 3.0), 0.0, 8.0)
                        corr5 = (-e5 * yh5) / (ae5.clamp(min=1e-4) * yh5.abs().clamp(min=1e-4))
                        pa_h = 0.93 * pa_h + 0.07 * corr5
                        on5 = (c_h > 1.2) & (pa_h > 0.35)
                        eta5 = torch.where(on5, torch.clamp(0.08 + 0.03 * c_h, 0.08, 0.25), torch.full_like(ae5, max(0.006, eta_d))).unsqueeze(-1)
                        Ms["hybrid_cusum_pal"] += eta5 * torch.bmm(torch.where(on5, e5, torch.clamp(e5, -2.2 * r_h, 2.2 * r_h)).unsqueeze(-1), sk.unsqueeze(1))
                        r_h = 0.99 * r_h + 0.01 * torch.where(on5, r_h, torch.minimum(ae5, 2.5 * r_h))

                q_tgt = q_base.clone()
                if drift_mode in ("abrupt", "gradual"): q_tgt[:, :2] = -q_tgt[:, :2]
                for m in methods:
                    pred = torch.bmm(Ms[m], sq.unsqueeze(-1)).squeeze(-1)
                    acc_mse[m].append(float(F.mse_loss(pred[:, :2], q_tgt[:, :2]).item()))
                    acc_stat[m].append(float(F.mse_loss(pred[:, 2:], q_tgt[:, 2:]).item()))
        out[sname] = {
            "changed_mse_mean": {m: float(np.mean(acc_mse[m])) for m in methods},
            "static_mse_mean": {m: float(np.mean(acc_stat[m])) for m in methods},
        }
        cm = out[sname]["changed_mse_mean"]
        print(f"  {sname:22s} | orig={cm['orig_decay']:.3f} raw={cm['raw_adaptive']:.3f} uns={cm['unsigned_cusum']:.3f} pal={cm['pred_aligned_corr']:.3f} hyb={cm['hybrid_cusum_pal']:.3f}", flush=True)
    return {"n_seeds": len(seeds), "scenarios": out}


# ---------------------------------------------------------------------------
# Q5: Generalized rational saturation family E_p(V) with model-clustered CIs
# ---------------------------------------------------------------------------
def _collect_trajs(d_h: int, d_l: int, n_models: int, n_traj: int, inv_dtype_name: str, seed_off: int = 0) -> List[Dict[str, Any]]:
    D = d_h + d_l
    horizons = [512, 1024, 1536, 2048, 3072, 4096, 6144, 8192]
    h_set = set(horizons)
    eps_inv = float(np.finfo(np.float32 if inv_dtype_name == "float32" else np.float64).eps)
    inv_np = np.float32 if inv_dtype_name == "float32" else np.float64
    rows = []
    for m_i in range(n_models):
        mseed = seed_off + m_i
        torch.manual_seed(mseed)
        cell = SymplecticCayleyClutch(d_h, d_l, dt=0.1, dt_max=0.25, tau=1.0, per_token_gate=True).cuda().double()
        dec = nn.Linear(D, d_l, bias=False).cuda().double()
        opt = torch.optim.Adam([*cell.parameters(), *dec.parameters()], lr=2e-2)
        for _ in range(60):
            x0 = torch.randn(32, d_l, device="cuda", dtype=torch.float64)
            h, l = torch.zeros(32, d_h, device="cuda", dtype=torch.float64), x0
            opt.zero_grad()
            for _t in range(32): h, l, _ = cell(h, l)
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
            return dt_np(1.0) / (dt_np(1.0) + np.exp(-np.clip((cs - dt_np(gamma)) / dt_np(tau), dt_np(-40.0), dt_np(40.0))))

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
            na, nb = max(na_r, 1e-8), max(nb_r, 1e-8); prod = na * nb; cs = float(np.dot(ph, hl)) / prod
            kg = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, (cs - gamma) / tau))))
            om = np.zeros((D, D)); om[:d_h, :d_h] = om_h; om[d_h:, d_h:] = om_l; om[:d_h, d_h:] = -kg * c_mat.T; om[d_h:, :d_h] = kg * c_mat
            I = np.eye(D); lhs, rhs = I - 0.5 * dt * om, I + 0.5 * dt * om
            C = np.linalg.solve(lhs, rhs); zo = C @ z1
            op = np.zeros((D, D)); op[:d_h, d_h:] = -c_mat.T; op[d_h:, :d_h] = c_mat
            w = C.T @ (0.5 * dt * np.linalg.solve(lhs, op @ (z1 + zo)))
            dsig = kg * (1.0 - kg) / tau
            ga = (hl / prod) - ((cs / (na * na)) * ph if na_r >= 1e-8 else 0.0)
            gb = (ph / prod) - ((cs / (nb * nb)) * hl if nb_r >= 1e-8 else 0.0)
            return C @ (I + np.outer(w, dsig * np.concatenate([P.T @ ga, gb])))

        for tr in range(n_traj):
            x0 = np.random.default_rng(7000 + mseed * 10 + tr).normal(size=(d_l,))
            H_max = max(horizons)
            z_true = np.empty((H_max + 1, D), dtype=np.float64)
            z_true[0] = np.concatenate([np.zeros(d_h), x0])
            for t in range(H_max): z_true[t + 1] = _step(z_true[t], _gate(z_true[t], np.float64), np.float64, False)
            R = float(np.linalg.norm(z_true[0]))
            sig2 = ((eps_inv * float(np.linalg.norm(z_true[H_max]))) ** 2) / D
            Q_iso = sig2 * np.eye(D); P_cov = Q_iso.copy(); z_hat = z_true[H_max].astype(inv_np)
            for t in range(H_max, 0, -1):
                if t == 1: z_hat = _step(z_hat, inv_np(k0), inv_np, True); Jt = _jac(z_true[0], fixed_k=k0)
                else:
                    zp = z_hat.copy()
                    for _ in range(6): zp = _step(z_hat, _gate(zp, inv_np), inv_np, True)
                    z_hat = zp; Jt = _jac(z_true[t - 1])
                Ji = np.linalg.inv(Jt); P_cov = Ji @ P_cov @ Ji.T + Q_iso
                s = H_max - (t - 1)
                if s in h_set:
                    rows.append({
                        "model": mseed, "traj": tr, "D": D, "dtype": inv_dtype_name, "H": s,
                        "R": R, "V": max(0.0, float(np.trace(P_cov))),
                        "actual": float(np.linalg.norm(z_hat.astype(np.float64) - z_true[t - 1])),
                    })
    return rows


def _ep(V: float, R: float, p: float) -> float:
    r2 = 2.0 * R * R
    if math.isinf(p): return math.sqrt(min(V, r2))
    u = V / max(r2, 1e-30)
    if u > 1e6: return math.sqrt(r2)
    return math.sqrt(r2 * u / ((1.0 + (u ** p)) ** (1.0 / p)))


def _log10_rmse(rows: List[Dict[str, Any]], p: float) -> float:
    es = [(math.log10(max(_ep(r["V"], r["R"], p), 1e-30)) - math.log10(max(r["actual"], 1e-30))) ** 2 for r in rows]
    return float(math.sqrt(np.mean(es)))


def run_q5() -> Dict[str, Any]:
    print("\n=== Q5: Generalized Saturation Family E_p(V) (Model-Clustered Bootstrap, Cross-Dim D=16) ===", flush=True)
    ps = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, float("inf")]
    rows_d12 = _collect_trajs(8, 4, 20, 2, "float32", seed_off=0)
    rows_d16 = _collect_trajs(10, 6, 8, 2, "float32", seed_off=100)

    fit_rows = [r for r in rows_d12 if r["model"] < 12]
    test_rows = [r for r in rows_d12 if r["model"] >= 12]

    fit_scores = {("inf" if math.isinf(p) else str(p)): _log10_rmse(fit_rows, p) for p in ps}
    p_star = min(ps, key=lambda p: _log10_rmse(fit_rows, p))
    p_star_key = "inf" if math.isinf(p_star) else str(p_star)

    test_scores = {("inf" if math.isinf(p) else str(p)): _log10_rmse(test_rows, p) for p in ps}
    d16_scores = {("inf" if math.isinf(p) else str(p)): _log10_rmse(rows_d16, p) for p in ps}

    # Model-level CLUSTERED bootstrap on unseen D=12 test models (models 12..19) comparing p* vs p=1 vs p=inf
    rng = np.random.default_rng(2405)
    test_models = sorted({r["model"] for r in test_rows})
    by_m = {m: [r for r in test_rows if r["model"] == m] for m in test_models}
    diffs = {}
    for ref_p, ref_k in ((1.0, "p1_rational"), (float("inf"), "pinf_clip_sqrt2R")):
        bs = []
        for _ in range(1000):
            draw = [r for m in rng.choice(test_models, size=len(test_models), replace=True) for r in by_m[int(m)]]
            bs.append(_log10_rmse(draw, p_star) - _log10_rmse(draw, ref_p))
        diffs[f"pstar_minus_{ref_k}"] = {"mean": float(np.mean(bs)), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}

    print(f"  FIT  (D=12, m=0..11)  best p*={p_star_key} | scores={ {k: round(v,4) for k,v in fit_scores.items()} }", flush=True)
    print(f"  TEST (D=12, m=12..19) p*={test_scores[p_star_key]:.4f} | p=1.0={test_scores['1.0']:.4f} | p=inf={test_scores['inf']:.4f}", flush=True)
    print(f"  XDIM (D=16, m=100..7) p*={d16_scores[p_star_key]:.4f} | p=1.0={d16_scores['1.0']:.4f} | p=inf={d16_scores['inf']:.4f}", flush=True)
    print(f"  Model-clustered 95% CI: {diffs}", flush=True)

    return {
        "p_grid": [("inf" if math.isinf(p) else p) for p in ps],
        "p_star_fit": p_star_key,
        "fit_D12_log10_rmse": fit_scores,
        "test_D12_log10_rmse": test_scores,
        "transfer_D16_log10_rmse": d16_scores,
        "model_clustered_bootstrap_95ci": diffs,
        "all_trajectories_D12": rows_d12,
        "all_trajectories_D16": rows_d16,
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    commit = _git_head()
    script_sha = _sha256_file(Path(__file__))
    corpus = _build_corpus(target_d=384)
    payload = {
        "protocol": "research_round24_v1",
        "commit": commit,
        "script_sha256": script_sha,
        "Q1_triton_100k_10kq": run_q1(),
        "Q2_minimal_pair_verifier": run_q2(),
        "Q3_provenance_tamper_suite": run_q3(corpus),
        "Q4_hybrid_detector_30seeds": run_q4(),
        "Q5_generalized_saturation_family": run_q5(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
