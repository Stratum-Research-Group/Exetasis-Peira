#!/usr/bin/env python3
"""
research_round36.py — REAL external human-labelled BEIR SciFact validation +
pretrained NLI transformer comparison + real embedding stream geometric memory!
  - Q1 (CRITICAL GATE): Real BEIR SciFact (5,183 scientific abstracts, 300 human-labelled
    test queries) encoded with sentence-transformers/all-MiniLM-L6-v2 (d=384):
    compares FP32 exact, INT8 per-vec Triton, global INT4 Triton, block-32 INT4 (218 B/v)
    Triton Stage-1, and 2-stage block-32 INT4 -> FP32 rerank (k=32, k=100) on official
    Recall@10, Recall@100, nDCG@10, MRR@10, plus exact FP32 ranking fidelity!
  - Q2: Geometric adaptive memory (auto_geo_int vs hedge_per_out vs raw_adaptive) on a
    REAL SciFact MiniLM embedding stream (projected to dk=16) with repeated shifts & 15%
    corruption (20 seeds, all per-seed arrays retained).
  - Q3: scientific_verifier.py vs pretrained Cross-Encoder NLI transformer
    (cross-encoder/nli-deberta-v3-small) on minimal pairs, passive voice, unit
    conversion, disjoint contexts, and causal-jump abstention.

Writes structured JSON to runs_v3/research_round36/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from sentence_transformers import CrossEncoder, SentenceTransformer

import harness as v2
import scientific_verifier as sv

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round36"
DATA_DIR = Path.home() / ".cache" / "exetasis_beir" / "scifact"
SCIFACT_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _ensure_scifact() -> Path:
    if (DATA_DIR / "corpus.jsonl").is_file() and (DATA_DIR / "qrels" / "test.tsv").is_file():
        return DATA_DIR
    DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading BEIR SciFact from {SCIFACT_URL}...", flush=True)
    zip_bytes = urllib.request.urlopen(SCIFACT_URL, timeout=120).read()
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        zf.extractall(DATA_DIR.parent)
    return DATA_DIR


def _load_scifact(sdir: Path):
    doc_ids, doc_texts = [], []
    with open(sdir / "corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            doc_texts.append((row.get("title", "") + " " + row.get("text", "")).strip())
    id_to_idx = {d: i for i, d in enumerate(doc_ids)}

    q_raw = {}
    with open(sdir / "queries.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_raw[str(row["_id"])] = row["text"].strip()

    qrels: Dict[str, Dict[int, int]] = {}
    with open(sdir / "qrels" / "test.tsv", "r", encoding="utf-8") as f:
        rd = csv.reader(f, delimiter="\t")
        next(rd, None)
        for qid, did, rel in rd:
            if qid in q_raw and did in id_to_idx and int(rel) > 0:
                qrels.setdefault(qid, {})[id_to_idx[did]] = int(rel)

    test_qids = sorted(qrels.keys())
    test_qtexts = [q_raw[q] for q in test_qids]
    return doc_ids, doc_texts, test_qids, test_qtexts, qrels


@triton.jit
def _i4_b32_asym_batch_kernel(
    db_ptr, scales_ptr, inv_norm_ptr, q_ptr, out_ptr,
    N, stride_dbn, stride_sn, stride_qm, N_BLOCKS: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0); pid_q = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N); mask_n = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32); offs_p = tl.arange(0, 16)
    qb = q_ptr + pid_q * stride_qm
    for b in tl.static_range(N_BLOCKS):
        bc = b * 16 + offs_p
        pk = tl.load(db_ptr + offs_n[:, None] * stride_dbn + bc[None, :], mask=mask_n[:, None], other=7)
        lo = ((pk & 0x0F).to(tl.int32) - 7).to(tl.float32); hi = (((pk >> 4) & 0x0F).to(tl.int32) - 7).to(tl.float32)
        ql = tl.load(qb + b * 32 + 2 * offs_p).to(tl.float32); qh = tl.load(qb + b * 32 + 2 * offs_p + 1).to(tl.float32)
        acc += tl.load(scales_ptr + offs_n * stride_sn + b, mask=mask_n, other=0.0).to(tl.float32) * tl.sum(lo * ql[None, :] + hi * qh[None, :], axis=1)
    tl.store(out_ptr + pid_q * N + offs_n, acc * tl.load(inv_norm_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32), mask=mask_n)


@triton.jit
def _i4_glob_batch_kernel(
    db_ptr, q_ptr, out_ptr, N, D_PACK, stride_dbn, stride_qm,
    BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid_n = tl.program_id(0); pid_q = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N); mask_n = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.int32); qb = q_ptr + pid_q * stride_qm
    for ds in range(0, D_PACK, BLOCK_D):
        od = ds + tl.arange(0, BLOCK_D); md = od < D_PACK
        pk = tl.load(db_ptr + offs_n[:, None] * stride_dbn + od[None, :], mask=mask_n[:, None] & md[None, :], other=0)
        lo = (pk & 0x0F).to(tl.int32) - 7; hi = ((pk >> 4) & 0x0F).to(tl.int32) - 7
        ql = tl.load(qb + 2 * od, mask=md, other=0); qh = tl.load(qb + 2 * od + 1, mask=md, other=0)
        acc += tl.sum((lo - ql[None, :]) * (lo - ql[None, :]) + (hi - qh[None, :]) * (hi - qh[None, :]), axis=1)
    tl.store(out_ptr + pid_q * N + offs_n, -acc, mask=mask_n)


@triton.jit
def _i8_pv_batch_kernel(
    db_ptr, scales_ptr, inv_norm_ptr, q_ptr, out_ptr, N, D, stride_dbn, stride_qm,
    BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid_n = tl.program_id(0); pid_q = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N); mask_n = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32); qb = q_ptr + pid_q * stride_qm
    for ds in range(0, D, BLOCK_D):
        od = ds + tl.arange(0, BLOCK_D); md = od < D
        x = tl.load(db_ptr + offs_n[:, None] * stride_dbn + od[None, :], mask=mask_n[:, None] & md[None, :], other=0).to(tl.float32)
        q = tl.load(qb + od, mask=md, other=0.0).to(tl.float32)
        acc += tl.sum(x * q[None, :], axis=1)
    tl.store(out_ptr + pid_q * N + offs_n, acc * tl.load(scales_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32) * tl.load(inv_norm_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32), mask=mask_n)


def _eval_beir(ranked: np.ndarray, ref_ranked: np.ndarray, qids: List[str], qrels: Dict[str, Dict[int, int]]) -> Dict[str, float]:
    r10, r100, ndcg10, mrr10 = [], [], [], []
    t1_ag, t10_ov = [], []
    for i, qid in enumerate(qids):
        rel = qrels[qid]
        n_rel = len(rel)
        top100 = ranked[i, :100].tolist()
        top10 = top100[:10]
        r10.append(sum(1 for d in top10 if d in rel) / n_rel)
        r100.append(sum(1 for d in top100 if d in rel) / n_rel)
        # nDCG@10
        dcg = sum((2 ** rel[d] - 1) / math.log2(rank + 2.0) for rank, d in enumerate(top10) if d in rel)
        idcg = sum((2 ** g - 1) / math.log2(rank + 2.0) for rank, g in enumerate(sorted(rel.values(), reverse=True)[:10]))
        ndcg10.append(dcg / max(idcg, 1e-12))
        # MRR@10
        rr = 0.0
        for rank, d in enumerate(top10):
            if d in rel:
                rr = 1.0 / (rank + 1.0)
                break
        mrr10.append(rr)
        # Ranking fidelity vs exact FP32
        t1_ag.append(1.0 if ranked[i, 0] == ref_ranked[i, 0] else 0.0)
        t10_ov.append(len(set(top10) & set(ref_ranked[i, :10].tolist())) / 10.0)
    return {
        "nDCG@10": float(np.mean(ndcg10)),
        "MRR@10": float(np.mean(mrr10)),
        "Recall@10": float(np.mean(r10)),
        "Recall@100": float(np.mean(r100)),
        "fp32_top1_agree": float(np.mean(t1_ag)),
        "fp32_top10_overlap": float(np.mean(t10_ov)),
    }


def run_q1_scifact() -> Tuple[Dict[str, Any], np.ndarray]:
    print("\n=== Q1: REAL Human-Labelled BEIR SciFact (all-MiniLM-L6-v2, d=384) ===", flush=True)
    sdir = _ensure_scifact()
    doc_ids, doc_texts, qids, qtexts, qrels = _load_scifact(sdir)
    print(f"  Loaded SciFact: {len(doc_texts)} abstracts, {len(qids)} human-labelled test queries", flush=True)

    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    enc = SentenceTransformer(model_name, device="cuda")
    db_np = enc.encode(doc_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    qs_np = enc.encode(qtexts, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    del enc; torch.cuda.empty_cache()

    db = torch.tensor(db_np, device="cuda")
    qs = torch.tensor(qs_np, device="cuda")
    N, d = db.shape; M = qs.shape[0]; n_blocks = d // 32

    # Pack all quantized indices physically
    scale_g = 3.0 / math.sqrt(d)
    ug = (torch.clamp(torch.round((db / scale_g) * 7.0), -7.0, 7.0).to(torch.int32) + 7).to(torch.uint8)
    db_g4 = (ug[:, 0::2] | (ug[:, 1::2] << 4)).contiguous()
    q_g4 = torch.clamp(torch.round((qs / scale_g) * 7.0), -7.0, 7.0).to(torch.int32).contiguous()

    xb = db.view(N, n_blocks, 32)
    sb = xb.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-6)
    qb = torch.clamp(torch.round((xb / sb) * 7.0), -7.0, 7.0)
    ub = (qb.view(N, d).to(torch.int32) + 7).to(torch.uint8)
    db_b32 = (ub[:, 0::2] | (ub[:, 1::2] << 4)).contiguous()
    db_b32_s = (sb / 7.0).squeeze(-1).half().contiguous()
    db_b32_in = (1.0 / (qb * (sb / 7.0)).view(N, d).norm(dim=-1).clamp(min=1e-6)).half().contiguous()
    qs_f16 = qs.half().contiguous()

    s8 = db.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-6)
    q8 = torch.clamp(torch.round((db / s8) * 127.0), -127.0, 127.0)
    db_i8 = q8.to(torch.int8).contiguous()
    db_i8_s = (s8 / 127.0).squeeze(-1).half().contiguous()
    db_i8_in = (1.0 / (q8 * (s8 / 127.0)).norm(dim=-1).clamp(min=1e-6)).half().contiguous()

    # Score all 4 methods directly through physical Triton kernels (+ exact FP32)
    sc_fp32 = qs @ db.T
    ref_top100 = torch.topk(sc_fp32, k=100, dim=-1).indices.cpu().numpy()

    sc_g4 = torch.empty((M, N), dtype=torch.int32, device="cuda")
    _i4_glob_batch_kernel[(triton.cdiv(N, 128), M)](db_g4, q_g4, sc_g4, N, d // 2, db_g4.stride(0), q_g4.stride(0), BLOCK_N=128, BLOCK_D=32)

    sc_b32 = torch.empty((M, N), dtype=torch.float32, device="cuda")
    _i4_b32_asym_batch_kernel[(triton.cdiv(N, 128), M)](db_b32, db_b32_s, db_b32_in, qs_f16, sc_b32, N, db_b32.stride(0), db_b32_s.stride(0), qs_f16.stride(0), N_BLOCKS=n_blocks, BLOCK_N=128)

    sc_i8 = torch.empty((M, N), dtype=torch.float32, device="cuda")
    _i8_pv_batch_kernel[(triton.cdiv(N, 128), M)](db_i8, db_i8_s, db_i8_in, qs_f16, sc_i8, N, d, db_i8.stride(0), qs_f16.stride(0), BLOCK_N=128, BLOCK_D=64)

    g4_top100 = torch.topk(sc_g4, k=100, dim=-1).indices.cpu().numpy()
    b32_top100 = torch.topk(sc_b32, k=100, dim=-1).indices.cpu().numpy()
    i8_top100 = torch.topk(sc_i8, k=100, dim=-1).indices.cpu().numpy()

    # 2-stage: b32 shortlist (k=32 and k=100) -> exact FP32 rerank
    def _rerank(cands_np: np.ndarray, k_in: int) -> np.ndarray:
        out = np.empty((M, 100), dtype=np.int64)
        for i in range(M):
            ci = cands_np[i, :k_in]
            sims = db_np[ci] @ qs_np[i]
            order = np.argsort(-sims)
            rr = ci[order]
            if len(rr) < 100:
                rest = [d_ for d_ in cands_np[i] if d_ not in set(rr.tolist())]
                out[i] = np.array(rr.tolist() + rest[:100 - len(rr)])
            else:
                out[i] = rr[:100]
        return out

    b32_rr32 = _rerank(b32_top100, 32)
    b32_rr100 = _rerank(b32_top100, 100)

    results = {}
    for name, rk, bpv in (
        ("fp32_exact", ref_top100, 1536),
        ("int8_pv_triton", i8_top100, 388),
        ("global_int4_triton", g4_top100, 192),
        ("b32_int4_stage1", b32_top100, 218),
        ("b32_int4_rr32_fp32", b32_rr32, 218),
        ("b32_int4_rr100_fp32", b32_rr100, 218),
    ):
        ev = _eval_beir(rk, ref_top100, qids, qrels)
        ev["bytes_per_vec"] = bpv
        results[name] = ev
        print(f"  {name:20s} ({bpv:4d}B/v) | nDCG@10={ev['nDCG@10']:.4f} MRR@10={ev['MRR@10']:.4f} R@10={ev['Recall@10']:.4f} R@100={ev['Recall@100']:.4f} | t1={ev['fp32_top1_agree']:.4f} t10={ev['fp32_top10_overlap']:.4f}", flush=True)

    return {
        "dataset": "BEIR/SciFact",
        "embedding_model": model_name,
        "corpus_sha256": _sha256_file(sdir / "corpus.jsonl"),
        "n_docs": N, "n_test_queries": M, "d": d,
        "metrics": results,
    }, db_np


def run_q2_real_stream(db_np: np.ndarray) -> Dict[str, Any]:
    print("\n=== Q2: Geometric Memory on REAL SciFact Embedding Stream (20 Seeds, Repeated Shifts) ===", flush=True)
    # SVD-project real MiniLM abstract embeddings to dk=16
    _, _, Vt = np.linalg.svd(db_np, full_matrices=False)
    K_real = torch.tensor((db_np @ Vt[:16].T).astype(np.float32), device="cuda")
    K_real = F.normalize(K_real, dim=-1)
    N_k = K_real.shape[0]
    dk, dv, B, T, Tw, T1 = 16, 8, 32, 1600, 400, 960
    idx = torch.triu_indices(dk, dk, device="cuda")
    w_svec = torch.where(idx[0] == idx[1], 1.0, math.sqrt(2.0))
    Df = dk + dk * (dk + 1) // 2
    experts = ["orig_decay", "raw_adaptive", "unsigned_cusum", "hybrid_cusum_pal"]
    def _feat(x):
        sv_ = (x[..., idx[0]] * x[..., idx[1]]) * w_svec
        return torch.cat([math.sqrt(0.3) * x, math.sqrt(0.7) * F.normalize(sv_, dim=-1)], dim=-1)
    def _huber(x, d=0.5):
        ax = x.abs(); return torch.where(ax <= d, 0.5 * x * x, d * (ax - 0.5 * d))

    out = {k: {"chg": [], "sta": [], "overall": []} for k in ("raw_adaptive", "hedge_per_out", "auto_geo_int")}
    for seed in range(36200, 36220):
        g = torch.Generator(device="cuda").manual_seed(seed)
        Q_mat, _ = torch.linalg.qr(torch.randn(dv, dv, device="cuda", generator=g))
        Q0 = Q_mat[:, :4]; Q1 = Q_mat[:, 4:]; P0 = Q0 @ Q0.T
        W1 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        W2 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        q_idx = torch.randint(0, N_k, (B,), device="cuda", generator=g)
        q = K_real[q_idx]; sq = _feat(q)
        q_base = q @ W1 + 2.0 * (q @ W2).square(); q_tgt = q_base - 2.0 * (q_base @ P0)
        with torch.no_grad():
            Ms = {m: torch.zeros(B, dv, Df, device="cuda") for m in experts}
            r_u = torch.full((B, dv), 0.15, device="cuda"); c_u = torch.zeros(B, dv, device="cuda")
            r_h = torch.full((B, dv), 0.15, device="cuda"); c_h = torch.zeros(B, dv, device="cuda"); pa_h = torch.zeros(B, dv, device="cuda")
            lw_po = torch.zeros(B, dv, 4, device="cuda"); lw_ag = torch.zeros(B, 2, 4, device="cuda")
            C_s = torch.zeros(dv, dv, device="cuda"); Qa0 = torch.eye(dv, device="cuda")[:, :4]; Qa1 = torch.eye(dv, device="cuda")[:, 4:]
            Pa0 = Qa0 @ Qa0.T; Pa1 = Qa1 @ Qa1.T
            for t in range(1, T + 1):
                kt = K_real[torch.randint(0, N_k, (B,), device="cuda", generator=g)]
                base = kt @ W1 + 2.0 * (kt @ W2).square()
                tgt = base if t <= T1 else (base - 2.0 * (base @ P0))
                vt = tgt * (1.0 - 2.0 * (torch.rand(B, 1, device="cuda", generator=g) < 0.15).float())
                sk = _feat(kt); eta_d = Df / (Df + t)
                preds = [torch.bmm(Ms[m], sk.unsqueeze(-1)).squeeze(-1) for m in experts]
                qp = torch.stack(preds, dim=2); ds = qp - vt.unsqueeze(-1)
                lw_po = 0.96 * lw_po - 3.0 * _huber(ds, 0.5); lw_po -= lw_po.max(-1, keepdim=True).values
                if t > Tw:
                    er = ds[:, :, 1]; eh = er * torch.clamp(1.5 / er.norm(dim=-1, keepdim=True).clamp(min=1e-6), max=1.0)
                    C_s = 0.88 * C_s + 0.12 * ((eh.T @ eh) / B)
                    if t % 16 == 0:
                        _, ev = torch.linalg.eigh(C_s); Qa0 = ev[:, -4:]; Qa1 = ev[:, :4]; Pa0 = Qa0 @ Qa0.T; Pa1 = Qa1 @ Qa1.T
                for si, Qs in ((0, Qa0), (1, Qa1)):
                    lw_ag[:, si] = 0.96 * lw_ag[:, si] - 3.0 * _huber(torch.einsum("bde,df->bfe", ds, Qs).norm(dim=1) / 2.0, 1.0)
                lw_ag -= lw_ag.max(-1, keepdim=True).values
                e0 = vt - preds[0]; Ms["orig_decay"] += eta_d * torch.bmm(e0.unsqueeze(-1), sk.unsqueeze(1))
                e1 = vt - preds[1]; Ms["raw_adaptive"] += torch.clamp(0.01 + 0.08 * e1.norm(dim=-1), 0.01, 0.25).view(B, 1, 1) * torch.bmm(e1.unsqueeze(-1), sk.unsqueeze(1))
                e2 = vt - preds[2]; ae2 = e2.abs()
                if t <= Tw: Ms["unsigned_cusum"] += eta_d * torch.bmm(e2.unsqueeze(-1), sk.unsqueeze(1)); r_u = 0.95 * r_u + 0.05 * ae2
                else:
                    z2 = (ae2 - 1.4 * r_u) / r_u.clamp(min=0.05); c_u = torch.clamp(0.92 * c_u + 0.20 * torch.clamp(z2, -1.0, 3.0), 0.0, 8.0); on2 = c_u > 1.2
                    Ms["unsigned_cusum"] += torch.where(on2, torch.clamp(0.08 + 0.03 * c_u, 0.08, 0.25), torch.full_like(ae2, max(0.006, eta_d))).unsqueeze(-1) * torch.bmm(torch.where(on2, e2, torch.clamp(e2, -2.2 * r_u, 2.2 * r_u)).unsqueeze(-1), sk.unsqueeze(1))
                    r_u = 0.99 * r_u + 0.01 * torch.where(on2, r_u, torch.minimum(ae2, 2.5 * r_u))
                yh3 = preds[3]; e3 = vt - yh3; ae3 = e3.abs()
                if t <= Tw: Ms["hybrid_cusum_pal"] += eta_d * torch.bmm(e3.unsqueeze(-1), sk.unsqueeze(1)); r_h = 0.95 * r_h + 0.05 * ae3
                else:
                    z3 = (ae3 - 1.4 * r_h) / r_h.clamp(min=0.05); c_h = torch.clamp(0.92 * c_h + 0.20 * torch.clamp(z3, -1.0, 3.0), 0.0, 8.0)
                    pa_h = 0.93 * pa_h + 0.07 * ((-e3 * yh3) / (ae3.clamp(min=1e-4) * yh3.abs().clamp(min=1e-4)))
                    on3 = (c_h > 1.2) & (pa_h > 0.35)
                    Ms["hybrid_cusum_pal"] += torch.where(on3, torch.clamp(0.08 + 0.03 * c_h, 0.08, 0.25), torch.full_like(ae3, max(0.006, eta_d))).unsqueeze(-1) * torch.bmm(torch.where(on3, e3, torch.clamp(e3, -2.2 * r_h, 2.2 * r_h)).unsqueeze(-1), sk.unsqueeze(1))
                    r_h = 0.99 * r_h + 0.01 * torch.where(on3, r_h, torch.minimum(ae3, 2.5 * r_h))
            qp = torch.stack([torch.bmm(Ms[m], sq.unsqueeze(-1)).squeeze(-1) for m in experts], dim=2)
            p_po = (torch.softmax(lw_po, -1) * qp).sum(-1)
            p_ag = (torch.softmax(lw_ag[:, 0], -1).unsqueeze(1) * (qp.transpose(1, 2) @ Pa0).transpose(1, 2) + torch.softmax(lw_ag[:, 1], -1).unsqueeze(1) * (qp.transpose(1, 2) @ Pa1).transpose(1, 2)).sum(-1)
            for k, p in (("raw_adaptive", qp[:, :, 1]), ("hedge_per_out", p_po), ("auto_geo_int", p_ag)):
                c = float(((p - q_tgt) @ Q0).square().mean().item())
                s = float(((p - q_tgt) @ Q1).square().mean().item())
                out[k]["chg"].append(c); out[k]["sta"].append(s); out[k]["overall"].append(0.5 * (c + s))
    summary = {k: {"chg": float(np.mean(v["chg"])), "sta": float(np.mean(v["sta"])), "overall": float(np.mean(v["overall"]))} for k, v in out.items()}
    for k, s in summary.items():
        print(f"  {k:16s} | chg={s['chg']:.4f} sta={s['sta']:.4f} overall={s['overall']:.4f}", flush=True)
    return {"summary": summary, "per_seed": out}


def run_q3_nli() -> Dict[str, Any]:
    print("\n=== Q3: scientific_verifier.py vs Pretrained Cross-Encoder NLI ===", flush=True)
    nli_name = "cross-encoder/nli-MiniLM2-L6-H768"
    nli = CrossEncoder(nli_name, device="cuda")
    # Label mapping for nli-MiniLM2-L6-H768: 0=contradiction, 1=entailment, 2=neutral
    id2lab = {0: "contradicted", 1: "supported", 2: "neutral"}
    cases = [
        ("cayley clutch improves verlet solver.", "verlet solver is improved by cayley clutch.", "supported"),
        ("cayley clutch improves verlet solver.", "cayley clutch is improved by verlet solver.", "not_supported"),
        ("triton kernel increases throughput at 300 K.", "triton kernel increases throughput at 26.85 °C.", "supported"),
        ("triton kernel increases throughput at 300 K.", "triton kernel decreases throughput at 26.85 °C.", "contradicted"),
        ("int4 index increases speed in float32.", "int4 index decreases speed in float64.", "not_contradicted"),
        ("duhamel bound correlates with error in float64.", "duhamel bound causes error in float64.", "not_supported"),
        ("cusum filter inhibits drift within 1000 ms.", "cusum filter inhibits drift within 1 s.", "supported"),
        ("cusum filter inhibits drift within 1000 ms.", "cusum filter does not inhibit drift within 1 s.", "contradicted"),
    ]
    rows = []; sv_ok = 0; nli_ok = 0
    logits = nli.predict([(ev, cl) for ev, cl, _ in cases])
    for (ev, cl, gold), lg in zip(cases, logits):
        p_sv, expl = sv.verify(ev, cl)
        p_nli = id2lab[int(np.argmax(lg))]
        def _match(pred, g):
            if g == "not_supported": return pred != "supported"
            if g == "not_contradicted": return pred != "contradicted"
            return pred == g
        m_sv, m_nli = _match(p_sv, gold), _match(p_nli, gold)
        sv_ok += int(m_sv); nli_ok += int(m_nli)
        rows.append({"ev": ev, "cl": cl, "gold": gold, "sv": p_sv, "nli": p_nli, "sv_ok": m_sv, "nli_ok": m_nli})
        print(f"  gold={gold:16s} | SV={p_sv:17s} ({'OK' if m_sv else 'XX'}) | NLI={p_nli:12s} ({'OK' if m_nli else 'XX'}) | {cl}", flush=True)
    print(f"  TOTAL: SV={sv_ok}/{len(cases)} | NLI={nli_ok}/{len(cases)}", flush=True)
    return {"nli_model": nli_name, "sv_correct": sv_ok, "nli_correct": nli_ok, "total": len(cases), "cases": rows}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    q1, db_np = run_q1_scifact()
    q2 = run_q2_real_stream(db_np)
    q3 = run_q3_nli()
    payload = {
        "protocol": "research_round36_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_BEIR_SciFact": q1,
        "Q2_real_embedding_stream_geo": q2,
        "Q3_verifier_vs_pretrained_NLI": q3,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
