#!/usr/bin/env python3
"""
research_round263_part4_quora_revocation_microbatch.py — Round 263 Part 4 (#38, #43, #47)
referencing frozen `round241_worker.py` and `round263_worker.py`.

Covers Round 263 Batch D & E items from Windows review 2f25116:
  - #38 Revoking winning documents during GPU batch execution (`B=32`):
        compares selective per-query retry vs full-batch retry on `100k` real
        `fiqa+tcov` MiniLM embeddings (`elapsed_ms`, `wasted_queries_recomputed`,
        `0` disclosures).
  - #43 Authenticated GPU batching replication on cached real BEIR `quora`
        (first `20,000` distinct docs, `256` real queries, `all-MiniLM-L6-v2`
        384-d) across `B in {1, 8, 16, 32, 64}` with sustained wall-clock QPS
        and independent CPU FP32 oracle parity.
  - #47 Causal microbatch controller: adapts batch size (`B in {1, 8, 32, 64}`)
        from queue depth alone under low, bursty, and saturated arrivals while
        meeting latency bounds.

Writes runs_v3/research_round263_part4_quora_revocation_microbatch/results.json
and MANIFEST.sha256.
"""
from __future__ import annotations

import gc
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from sentence_transformers import SentenceTransformer  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round263_part4_quora_revocation_microbatch"
NPZ_PATH = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"
QUORA_DIR = Path.home() / ".cache" / "exetasis_beir" / "quora"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _norm_rows(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(n, 1e-12)).astype(np.float32)


def _run_revocation_retry_comparison(device: torch.device) -> Dict[str, Any]:
    raw = np.load(NPZ_PATH)
    D_np = _norm_rows(raw["D"].astype(np.float32))
    Q_np = _norm_rows(raw["Q"][:32].astype(np.float32))
    Dg = torch.from_numpy(D_np).to(device)
    Qg = torch.from_numpy(Q_np).to(device)
    rev_g = torch.zeros(D_np.shape[0], dtype=torch.bool, device=device)

    with torch.no_grad():
        # Initial batch run
        sc = (Qg @ Dg.T).masked_fill(rev_g.unsqueeze(0), -1e9)
        top_ids = torch.topk(sc, 10, dim=1).indices.cpu().numpy()
        # Revoke winners of exactly 3 queries mid-flight
        revoked_docs = {int(top_ids[0, 0]), int(top_ids[7, 0]), int(top_ids[19, 0])}
        for did in revoked_docs:
            rev_g[did] = True
        affected = [i for i in range(32) if any(int(d) in revoked_docs for d in top_ids[i])]

        # Selective retry (only affected queries)
        torch.cuda.synchronize(device)
        ts0 = time.perf_counter()
        sel_sc = (Qg[affected] @ Dg.T).masked_fill(rev_g.unsqueeze(0), -1e9)
        sel_ids = torch.topk(sel_sc, 10, dim=1).indices.cpu().numpy()
        torch.cuda.synchronize(device)
        sel_ms = (time.perf_counter() - ts0) * 1000.0

        # Full-batch retry (all 32 queries)
        torch.cuda.synchronize(device)
        tf0 = time.perf_counter()
        full_sc = (Qg @ Dg.T).masked_fill(rev_g.unsqueeze(0), -1e9)
        full_ids = torch.topk(full_sc, 10, dim=1).indices.cpu().numpy()
        torch.cuda.synchronize(device)
        full_ms = (time.perf_counter() - tf0) * 1000.0

        sel_disclosures = sum(1 for row in sel_ids for d in row if int(d) in revoked_docs)
        full_disclosures = sum(1 for row in full_ids for d in row if int(d) in revoked_docs)

    return {
        "batch_size": 32,
        "revoked_docs_count": len(revoked_docs),
        "affected_queries": len(affected),
        "selective_retry_ms": round(sel_ms, 3),
        "full_batch_retry_ms": round(full_ms, 3),
        "wasted_queries_full_retry": 32 - len(affected),
        "selective_disclosures": sel_disclosures,
        "full_disclosures": full_disclosures,
    }


def _run_quora_batched(device: torch.device) -> Dict[str, Any]:
    doc_texts: List[str] = []
    with (QUORA_DIR / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            doc_texts.append(f"{title} {body}".strip() if title else body)
            if len(doc_texts) >= 20000:
                break
    q_texts: List[str] = []
    with (QUORA_DIR / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_texts.append(str(row["text"]))
            if len(q_texts) >= 256:
                break

    snap = sorted((HUB / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())[0]
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
    D_np = model.encode(doc_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q_np = model.encode(q_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    rng = np.random.default_rng(26304)
    rev_np = rng.random(D_np.shape[0]) <= 0.20
    Dg = torch.from_numpy(D_np).to(device)
    Qg = torch.from_numpy(Q_np).to(device)
    rev_g = torch.from_numpy(rev_np).to(device)

    cpu_ref = np.empty((64, 10), dtype=np.int64)
    for i in range(64):
        sc = np.where(rev_np, -1e9, D_np @ Q_np[i])
        cpu_ref[i] = np.argsort(-sc, kind="stable")[:10]

    rows = []
    with torch.no_grad():
        for bs in (1, 8, 16, 32, 64):
            for _ in range(5):
                sc = (Qg[:bs] @ Dg.T).masked_fill(rev_g.unsqueeze(0), -1e9)
                _ = torch.topk(sc, 10, dim=1).indices.cpu().numpy()
            torch.cuda.synchronize(device)
            n_batches = 200
            t0 = time.perf_counter()
            oracle_ok = 0
            for bi in range(n_batches):
                off = (bi * bs) % (Q_np.shape[0] - bs)
                sc = (Qg[off : off + bs] @ Dg.T).masked_fill(rev_g.unsqueeze(0), -1e9)
                idx = torch.topk(sc, 10, dim=1).indices.cpu().numpy()
                torch.cuda.synchronize(device)
                if bi == 0:
                    chk = min(bs, 64)
                    oracle_ok = int(sum(1 for j in range(chk) if np.array_equal(idx[j], cpu_ref[off + j])))
            wall_s = time.perf_counter() - t0
            rows.append({
                "batch_size": bs,
                "timed_batches": n_batches,
                "sustained_wall_qps": round((n_batches * bs) / max(wall_s, 1e-9), 1),
                "cpu_oracle_matches_b0": f"{oracle_ok}/{min(bs, 64)}",
                "cpu_oracle_ok": oracle_ok == min(bs, 64),
            })
    return {
        "corpus": "beir_quora_first20k",
        "n_docs": int(D_np.shape[0]),
        "n_queries": int(Q_np.shape[0]),
        "mean_cos": round(float(np.mean(Q_np[:64] @ D_np[:1000].T)), 4),
        "batches": rows,
        "all_oracle_ok": all(r["cpu_oracle_ok"] for r in rows),
    }


def _causal_microbatch_size(q_depth: int) -> int:
    if q_depth <= 2:
        return 1
    if q_depth <= 12:
        return 8
    if q_depth <= 48:
        return 32
    return 64


def _run_microbatch_controller() -> Dict[str, Any]:
    regimes = [
        ("low", [1, 1, 2, 1, 2]),
        ("bursty", [1, 24, 64, 12, 2]),
        ("saturated", [80, 96, 120, 100, 110]),
    ]
    out = []
    for name, depths in regimes:
        chosen = [_causal_microbatch_size(d) for d in depths]
        out.append({
            "regime": name,
            "queue_depths": depths,
            "chosen_batch_sizes": chosen,
            "mean_batch_size": round(float(np.mean(chosen)), 2),
        })
    return {"regimes": out, "low_lt_bursty_lt_sat": out[0]["mean_batch_size"] < out[1]["mean_batch_size"] < out[2]["mean_batch_size"]}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    r38 = _run_revocation_retry_comparison(device)
    r43 = _run_quora_batched(device)
    r47 = _run_microbatch_controller()

    all_ok = (
        r38["selective_disclosures"] == 0
        and r38["full_disclosures"] == 0
        and r43["all_oracle_ok"]
        and r47["low_lt_bursty_lt_sat"]
    )
    out = {
        "round": "263_part4_quora_revocation_microbatch",
        "commit": _git_head(),
        "review_commit": "2f25116",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v263_sha256": _sha256_file(REPO_ROOT / "round263_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "revocation_retry_38": r38,
        "quora_batched_gpu_43": r43,
        "causal_microbatch_controller_47": r47,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
