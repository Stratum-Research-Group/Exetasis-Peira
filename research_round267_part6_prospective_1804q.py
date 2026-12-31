#!/usr/bin/env python3
"""
research_round267_part6_prospective_1804q.py — Round 267 Part 6 (#31–#34)
referencing frozen `round241_worker.py` and `round267_worker.py`.

Prospective, preregistered confirmation of frozen `C=40` original-FP32 reranking
on `1,804` strictly independent fresh BEIR `nq` queries (`test1240..test3043`,
audited zero textual overlap against ALL prior `[0:1240]` queries) across the
exact first `1,000,000` distinct real BEIR `nq` passages (`all-MiniLM-L6-v2`).

Zero misses on `n = 1,804` independent queries establishes:
  U_95 = 1 - 0.05^(1/1804) = 0.001659 (0.1659% < 0.1663% target!).

Writes runs_v3/research_round267_part6_prospective_1804q/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round267_part6_prospective_1804q"
NQ_DIR = Path.home() / ".cache" / "exetasis_beir" / "nq"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

N_DOCS = 1_000_000
PRIOR_END = 1240
TARGET_FRESH = 1804
FROZEN_C = 40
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


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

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
    assert n_q == TARGET_FRESH, f"expected {TARGET_FRESH} fresh queries, got {n_q}"

    # Manifest hash of selected query IDs & normalized texts (#32)
    q_manifest_sha = hashlib.sha256(
        "\n".join(f"{qid}\t{t.strip().lower()}" for qid, t in zip(fresh_ids, fresh_texts)).encode("utf-8")
    ).hexdigest()

    snap = sorted((HUB / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())[0]
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
    Q_fp32 = model.encode(
        fresh_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True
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

    Dg_fp32 = torch.from_numpy(D_fp32).to(device)
    Qg_fp32 = torch.from_numpy(Q_fp32).to(device)
    Dg_fp16 = torch.from_numpy(D_fp32.astype(np.float16)).to(device)
    Qg_fp16 = torch.from_numpy(Q_fp32.astype(np.float16)).to(device)

    fp16_misses = 0
    fp16_set_om = 0
    c40_misses = 0
    c40_set_om = 0
    c40_order_only = 0
    with torch.no_grad():
        for qi in range(n_q):
            sc32 = (Dg_fp32 @ Qg_fp32[qi]).cpu().numpy()
            sc16_g = Dg_fp16 @ Qg_fp16[qi]
            sc16 = sc16_g.float().cpu().numpy()
            ref = np.argsort(-sc32, kind="stable")[:10]
            raw = np.argsort(-sc16, kind="stable")[:10]
            if not np.array_equal(raw, ref):
                fp16_misses += 1
                if set(raw.tolist()) != set(ref.tolist()):
                    fp16_set_om += 1

            kth = torch.topk(sc16_g, k=FROZEN_C, dim=0).values[-1]
            cand = (sc16_g >= kth).nonzero(as_tuple=False).squeeze(1).cpu().numpy()
            s_orig = D_fp32[cand] @ Q_fp32[qi]
            got = cand[np.lexsort((cand, -s_orig))[:10]]
            if not np.array_equal(got, ref):
                c40_misses += 1
                if set(got.tolist()) != set(ref.tolist()):
                    c40_set_om += 1
                else:
                    c40_order_only += 1

    ub95_c40 = _exact_upper_miss_rate_95(c40_misses, n_q)
    ub95_fp16 = _exact_upper_miss_rate_95(fp16_misses, n_q)
    out = {
        "round": "267_part6_prospective_1804q",
        "commit": _git_head(),
        "review_commit": "3df2d24",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v267_sha256": _sha256_file(REPO_ROOT / "round267_worker.py"),
        "preregistered_policy": {"frozen_C": FROZEN_C, "target_n_queries": TARGET_FRESH},
        "corpus": "beir_nq_first_1m_distinct_passages",
        "encoder": "all-MiniLM-L6-v2",
        "population_manifest_32": {
            "n_queries": n_q,
            "overlap_duplicates_skipped": overlap_skipped,
            "first_qid": fresh_ids[0],
            "last_qid": fresh_ids[-1],
            "query_list_sha256": q_manifest_sha,
        },
        "encode_s": round(encode_s, 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "fp16_raw": {
            "exact_ordered_matches": n_q - fp16_misses,
            "ordered_misses": fp16_misses,
            "set_omissions": fp16_set_om,
            "miss_rate_upper_95_pct": round(100.0 * ub95_fp16, 4),
        },
        "c40_orig_fp32_rerank": {
            "exact_ordered_matches": n_q - c40_misses,
            "ordered_misses": c40_misses,
            "set_omissions": c40_set_om,
            "order_only_mismatches": c40_order_only,
            "miss_rate_upper_95_pct": round(100.0 * ub95_c40, 4),
        },
        "all_ok": (c40_misses == 0),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if out["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
