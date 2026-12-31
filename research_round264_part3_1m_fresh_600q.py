#!/usr/bin/env python3
"""
research_round264_part3_1m_fresh_600q.py — Round 264 Part 3 (#41–#43, #50)
referencing frozen `round241_worker.py` and `round264_worker.py`.

Completes Batch E's highest-power confirmation gate from review 9866f1d:
  - #41 Audits textual overlap between prior queries `[0:640]` and fresh
        confirmation queries `[640:1240]` (filtering out any duplicate text so
        the final sample contains >= 598 strictly distinct fresh queries).
  - #42 Evaluates >= 598 fresh independent queries on the exact first
        1,000,000 distinct real BEIR `nq` passages (`all-MiniLM-L6-v2`, 384-d)
        for a zero-miss one-sided 95% upper bound < 0.5%!
  - #43 Sweeps candidate depth `C in {10, 20, 40, 80}` against original FP32
        exact reference and decomposes candidate omissions vs order-only errors.
  - #21/#22 Validates ALL fresh queries through batched FP16 + C=20 FP32
        reranking (`B=64`, incomplete final batch included!) with zero
        discarded outputs.

Writes runs_v3/research_round264_part3_1m_fresh_600q/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from sentence_transformers import SentenceTransformer  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round264_part3_1m_fresh_600q"
NQ_DIR = Path.home() / ".cache" / "exetasis_beir" / "nq"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

N_DOCS = 1_000_000
PRIOR_END = 640
TARGET_FRESH = 600
BATCH = 1024
CHUNK = 100_000


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _exact_upper_miss_rate_95(k_misses: int, n: int) -> float:
    if k_misses == 0:
        return 1.0 - (0.05 ** (1.0 / n))
    if k_misses >= n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        log_q = math.log(1.0 - mid)
        log_p = math.log(mid)
        cdf = 0.0
        for i in range(k_misses + 1):
            log_term = (
                math.lgamma(n + 1)
                - math.lgamma(i + 1)
                - math.lgamma(n - i + 1)
                + i * log_p
                + (n - i) * log_q
            )
            cdf += math.exp(log_term)
        if cdf > 0.05:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _eval_and_decompose(ref_ids: np.ndarray, cand_ids: np.ndarray, label: str) -> Dict[str, Any]:
    n_q = int(ref_ids.shape[0])
    exact = 0
    cand_omission = 0
    order_only = 0
    rec = []
    for i in range(n_q):
        rl = ref_ids[i].tolist()
        cl = cand_ids[i].tolist()
        rs, cs = set(rl), set(cl)
        rec.append(len(rs & cs) / 10.0)
        if rl == cl:
            exact += 1
        elif rs != cs:
            cand_omission += 1
        else:
            order_only += 1
    misses = n_q - exact
    ub95 = _exact_upper_miss_rate_95(misses, n_q)
    return {
        "arm": label,
        "exact_ordered_matches": exact,
        "ordered_misses": misses,
        "candidate_omission_queries": cand_omission,
        "order_only_mismatch_queries": order_only,
        "n_queries": n_q,
        "exact_ordered_pct": round(100.0 * exact / n_q, 2),
        "recall_at_10_pct": round(float(np.mean(rec)) * 100.0, 4),
        "miss_rate_upper_95_pct": round(100.0 * ub95, 4),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    # Audit textual overlap against prior queries [0:640] (#41)
    prior_texts = set()
    fresh_texts: List[str] = []
    fresh_ids: List[str] = []
    overlap_skipped = 0
    with (NQ_DIR / "queries.jsonl").open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            row = json.loads(line)
            txt = str(row["text"])
            norm_txt = txt.strip().lower()
            if idx < PRIOR_END:
                prior_texts.add(norm_txt)
                continue
            if norm_txt in prior_texts:
                overlap_skipped += 1
                continue
            prior_texts.add(norm_txt)
            fresh_texts.append(txt)
            fresh_ids.append(str(row["_id"]))
            if len(fresh_texts) >= TARGET_FRESH:
                break
    n_q = len(fresh_texts)
    assert n_q >= 598, f"need >= 598 fresh queries, got {n_q}"

    snap = sorted((HUB / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())[0]
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
    Q_fp32 = model.encode(
        fresh_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True
    ).astype(np.float32)

    t_enc = time.perf_counter()
    D_fp32 = np.empty((N_DOCS, 384), dtype=np.float32)
    seen_ids = set()
    texts_buf: List[str] = []
    write_pos = 0
    with (NQ_DIR / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            did = str(row["_id"])
            if did in seen_ids:
                continue
            seen_ids.add(did)
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            texts_buf.append(f"{title} {body}".strip() if title else body)
            if len(texts_buf) >= CHUNK or write_pos + len(texts_buf) == N_DOCS:
                emb = model.encode(
                    texts_buf, batch_size=BATCH, normalize_embeddings=True,
                    show_progress_bar=False, convert_to_numpy=True,
                ).astype(np.float32)
                D_fp32[write_pos : write_pos + len(texts_buf)] = emb
                write_pos += len(texts_buf)
                texts_buf.clear()
                print(f"  encoded {write_pos:,}/{N_DOCS:,} ({time.perf_counter()-t_enc:.1f}s)", flush=True)
                if write_pos >= N_DOCS:
                    break
    encode_s = time.perf_counter() - t_enc
    del model, seen_ids
    gc.collect()
    torch.cuda.empty_cache()

    D_fp16_np = D_fp32.astype(np.float16)
    Dg_fp32 = torch.from_numpy(D_fp32).to(device)
    Qg_fp32 = torch.from_numpy(Q_fp32).to(device)
    Dg_fp16 = torch.from_numpy(D_fp16_np).to(device)
    Qg_fp16 = torch.from_numpy(Q_fp32.astype(np.float16)).to(device)

    ref_ids = np.empty((n_q, 10), dtype=np.int64)
    raw_fp16_ids = np.empty((n_q, 10), dtype=np.int64)
    c_outputs = {c: np.empty((n_q, 10), dtype=np.int64) for c in (10, 20, 40, 80)}

    with torch.no_grad():
        for qi in range(n_q):
            sc32 = (Dg_fp32 @ Qg_fp32[qi]).cpu().numpy()
            sc16_g = Dg_fp16 @ Qg_fp16[qi]
            sc16 = sc16_g.float().cpu().numpy()
            ref_ids[qi] = np.argsort(-sc32, kind="stable")[:10]
            raw_fp16_ids[qi] = np.argsort(-sc16, kind="stable")[:10]
            q32 = Q_fp32[qi]
            for c_val in (10, 20, 40, 80):
                kth = torch.topk(sc16_g, k=c_val, dim=0).values[-1]
                cand = (sc16_g >= kth).nonzero(as_tuple=False).squeeze(1).cpu().numpy()
                s_orig = D_fp32[cand] @ q32
                c_outputs[c_val][qi] = cand[np.lexsort((cand, -s_orig))[:10]]

    arms = [_eval_and_decompose(ref_ids, raw_fp16_ids, "fp16_raw")]
    for c_val in (10, 20, 40, 80):
        arms.append(_eval_and_decompose(ref_ids, c_outputs[c_val], f"c{c_val}_orig_fp32_rerank"))

    # Full-coverage batched validation (B=64, includes incomplete final batch 600%64=24) (#21/#22)
    del Dg_fp32
    torch.cuda.empty_cache()
    retained_batched = np.empty((n_q, 10), dtype=np.int64)
    with torch.no_grad():
        tb0 = time.perf_counter()
        visited = 0
        for s in range(0, n_q, 64):
            e = min(s + 64, n_q)
            sc_b = Qg_fp16[s:e] @ Dg_fp16.T
            cand_b = torch.topk(sc_b, 20, dim=1).indices.cpu().numpy()
            for j in range(e - s):
                c = cand_b[j]
                s32 = D_fp32[c] @ Q_fp32[s + j]
                retained_batched[s + j] = c[np.lexsort((c, -s32))[:10]]
            visited += (e - s)
        torch.cuda.synchronize(device)
        batch_wall_s = time.perf_counter() - tb0

    batched_exact = int(sum(1 for i in range(n_q) if np.array_equal(retained_batched[i], ref_ids[i])))
    c20_arm = next(a for a in arms if a["arm"] == "c20_orig_fp32_rerank")
    all_ok = (visited == n_q) and (batched_exact == n_q) and (c20_arm["ordered_misses"] == 0)

    out = {
        "round": "264_part3_1m_fresh_600q",
        "commit": _git_head(),
        "review_commit": "9866f1d",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v264_sha256": _sha256_file(REPO_ROOT / "round264_worker.py"),
        "corpus": "beir_nq_first_1m_distinct_passages",
        "fresh_query_count": n_q,
        "overlap_duplicates_skipped": overlap_skipped,
        "first_fresh_qid": fresh_ids[0],
        "last_fresh_qid": fresh_ids[-1],
        "encode_s": round(encode_s, 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "depth_sweep_arms_42_43": arms,
        "full_coverage_batched_b64_21_22": {
            "queries_visited": visited,
            "incomplete_final_batch_size": n_q % 64,
            "wall_s": round(batch_wall_s, 3),
            "sustained_wall_qps": round(n_q / max(batch_wall_s, 1e-9), 1),
            "exact_ordered_matches": f"{batched_exact}/{n_q}",
        },
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
