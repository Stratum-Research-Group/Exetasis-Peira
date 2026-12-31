#!/usr/bin/env python3
"""
research_round263_part7_touche_rootcause.py — Round 263 Part 7 (#42–#43)
referencing frozen `round241_worker.py` and `round263_worker.py`.

Root-causes the `3/32` `webis-touche2020` batched-GPU vs CPU `np.argsort`
divergence honestly preserved in Round 263 Part 6 (`9a205ed`).
For every mismatched query (`B=32`), decomposes:
  - exact score equality (duplicate passage vectors causing tie-order swap)
  - FP32 score difference (`max |gpu_sc - cpu_sc|`)
  - set match vs order-only mismatch
  - whether `C=20` tie-safe CPU FP32 lexsort reranking restores `32/32` parity.

Writes runs_v3/research_round263_part7_touche_rootcause/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round263_part7_touche_rootcause"
TOUCHE_DIR = Path.home() / ".cache" / "exetasis_beir" / "webis-touche2020"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    doc_texts: List[str] = []
    with (TOUCHE_DIR / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            doc_texts.append(f"{title} {body}".strip() if title else body)
            if len(doc_texts) >= 10000:
                break
    q_texts: List[str] = []
    with (TOUCHE_DIR / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_texts.append(str(row["text"]))

    snap = sorted((HUB / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())[0]
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
    D_np = model.encode(doc_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q_np = model.encode(q_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    rng = np.random.default_rng(26306)
    rev_np = rng.random(D_np.shape[0]) <= 0.20
    Dg = torch.from_numpy(D_np).to(device)
    Qg = torch.from_numpy(Q_np).to(device)
    rev_g = torch.from_numpy(rev_np).to(device)

    with torch.no_grad():
        sc_g_all = (Qg[:32] @ Dg.T).masked_fill(rev_g.unsqueeze(0), -1e9)
        gpu_top10 = torch.topk(sc_g_all, 10, dim=1).indices.cpu().numpy()
        gpu_cand20 = torch.topk(sc_g_all, 20, dim=1).indices.cpu().numpy()
        sc_g_np = sc_g_all.cpu().numpy()

    mismatches = []
    raw_ok = 0
    rerank_ok = 0
    for i in range(32):
        sc_cpu = np.where(rev_np, -1e9, D_np @ Q_np[i])
        cpu_ids = np.lexsort((np.arange(D_np.shape[0]), -sc_cpu))[:10]
        g_ids = gpu_top10[i]
        # C=20 tie-safe CPU FP32 rerank
        c20 = gpu_cand20[i]
        s20 = D_np[c20] @ Q_np[i]
        r_ids = c20[np.lexsort((c20, -s20))[:10]]
        if np.array_equal(r_ids, cpu_ids):
            rerank_ok += 1

        if np.array_equal(g_ids, cpu_ids):
            raw_ok += 1
        else:
            # Check exact ties inside CPU top-10 scores
            c_sc = [float(sc_cpu[d]) for d in cpu_ids]
            g_sc = [float(sc_cpu[d]) for d in g_ids]
            has_exact_tie = len(set(c_sc)) < len(c_sc)
            max_fp_diff = float(np.max(np.abs(sc_g_np[i] - sc_cpu)))
            mismatches.append({
                "query_idx": i,
                "set_equal": set(g_ids.tolist()) == set(cpu_ids.tolist()),
                "has_exact_cpu_score_tie": has_exact_tie,
                "max_abs_fp32_score_diff": max_fp_diff,
                "cpu_top10_scores_sample": [round(x, 6) for x in c_sc[:5]],
                "gpu_top10_ids": g_ids.tolist(),
                "cpu_top10_ids": cpu_ids.tolist(),
                "c20_tiesafe_rerank_matches_cpu": bool(np.array_equal(r_ids, cpu_ids)),
            })

    out = {
        "round": "263_part7_touche_rootcause",
        "commit": _git_head(),
        "review_commit": "2f25116",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v263_sha256": _sha256_file(REPO_ROOT / "round263_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "raw_gpu_topk_matches": f"{raw_ok}/32",
        "c20_tiesafe_rerank_matches": f"{rerank_ok}/32",
        "mismatches": mismatches,
        "all_ok": rerank_ok == 32,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if rerank_ok == 32 else 1


if __name__ == "__main__":
    raise SystemExit(main())
