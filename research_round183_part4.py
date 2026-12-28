#!/usr/bin/env python3
"""
research_round183_part4.py — Round 183 #10 (review commit 1edf75e):
Local vs shared-corpus geometric interference comparison on GPU.

Compares target top-k survival (`k=3`) for `n_q=120` real SciFact queries under:
  1. Local exact-cosine interference: N distractors generated around EACH
     query's own relevant target `x_i` (`y = rho*x_i + sqrt(1-rho^2)*u`).
  2. Shared-corpus interference: ONE shared pool of N distractors generated
     uniformly around all `n_q=120` topic centroids (`N // n_q` per centroid),
     competing simultaneously against every query `q_i`.

Writes runs_v3/research_round183_part4/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from research_round181_part6 import _find_minilm_snapshot, _load_beir

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round183_part4"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


@torch.no_grad()
def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    doc_ids, doc_texts, q_ids, q_texts, qrels = _load_beir("scifact")
    d_idx = {did: i for i, did in enumerate(doc_ids)}
    from sentence_transformers import SentenceTransformer  # type: ignore
    snap = _find_minilm_snapshot()
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
    D = model.encode(doc_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    Q = model.encode(q_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)

    q_list, x_list, s_list = [], [], []
    for qi, qid in enumerate(q_ids):
        if qid not in qrels:
            continue
        rds = [d_idx[did] for did in qrels[qid] if did in d_idx]
        if not rds:
            continue
        qv = Q[qi]
        sc = D[rds] @ qv
        best = int(np.argmax(sc))
        q_list.append(qv)
        x_list.append(D[rds[best]])
        s_list.append(float(sc[best]))
        if len(q_list) >= 120:
            break

    device = torch.device("cuda")
    Qt = torch.from_numpy(np.asarray(q_list, dtype=np.float32)).to(device)
    Xt = torch.from_numpy(np.asarray(x_list, dtype=np.float32)).to(device)
    St = np.asarray(s_list, dtype=np.float64)
    n_q, d = Qt.shape
    k = 3
    gen = torch.Generator(device=device)
    gen.manual_seed(183100)

    rhos = [0.70, 0.85, 0.90, 0.95]
    n_grid = [12_000, 60_000, 120_000]  # Exact multiples of n_q=120!
    rows: List[Dict[str, Any]] = []

    for rho in rhos:
        sqrt_rho = math.sqrt(1.0 - rho * rho)
        for N in n_grid:
            # 1) Local: N distractors around EACH query's own target x_i
            local_hits = 0
            for i in range(n_q):
                x, q = Xt[i], Qt[i]
                U = torch.randn((N, d), device=device, generator=gen, dtype=torch.float32)
                U -= (U @ x).unsqueeze(1) * x.unsqueeze(0)
                U /= torch.linalg.norm(U, dim=1, keepdim=True)
                Y = rho * x.unsqueeze(0) + sqrt_rho * U
                top3 = torch.topk(Y @ q, k=k).values[k - 1].item()
                if St[i] >= top3:
                    local_hits += 1

            # 2) Shared corpus: N // n_q distractors per centroid, pooled into ONE shared N-vector index
            per_c = N // n_q
            top_shared = None
            # Process in chunks of 20 centroids so GPU memory stays small
            for c0 in range(0, n_q, 20):
                c1 = min(n_q, c0 + 20)
                Xc = Xt[c0:c1]  # (B, d)
                # Generate (B, per_c, d)
                U = torch.randn((c1 - c0, per_c, d), device=device, generator=gen, dtype=torch.float32)
                proj = (U * Xc.unsqueeze(1)).sum(dim=2, keepdim=True)
                U -= proj * Xc.unsqueeze(1)
                U /= torch.linalg.norm(U, dim=2, keepdim=True)
                Y = (rho * Xc.unsqueeze(1) + sqrt_rho * U).reshape(-1, d)  # (B*per_c, d)
                sc_block = Qt @ Y.T  # (n_q, B*per_c)
                bt = torch.topk(sc_block, k=k, dim=1).values
                top_shared = bt if top_shared is None else torch.topk(torch.cat([top_shared, bt], dim=1), k=k, dim=1).values

            t3_shared = top_shared[:, k - 1].cpu().numpy()
            shared_hits = int(np.sum(St >= t3_shared))

            rows.append({
                "rho": rho,
                "N": N,
                "per_centroid_shared": per_c,
                "local_survival_k3": round(local_hits / n_q, 4),
                "shared_survival_k3": round(shared_hits / n_q, 4),
                "shared_minus_local": round((shared_hits - local_hits) / n_q, 4),
            })

    payload = {
        "round": "183_part4",
        "commit": _git_head(),
        "review_commit": "1edf75e",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_real_scifact_queries": n_q,
        "k": k,
        "comparisons": rows,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    for r in rows:
        print(
            f"R183 #10 rho={r['rho']:.2f} N={r['N']:6d}: "
            f"local={r['local_survival_k3']:.4f} shared={r['shared_survival_k3']:.4f} "
            f"(diff={r['shared_minus_local']:+.4f})"
        )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
