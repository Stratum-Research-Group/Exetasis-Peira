#!/usr/bin/env python3
"""
research_round263_part6_touche_cf_shadow.py — Round 263 Part 6 (#43, #49–#50)
referencing frozen `round241_worker.py` and `round263_worker.py`.

Completes multi-corpus batched GPU replication (`#43`) across cached BEIR
`webis-touche2020` and `climate-fever` (first 10,000 docs, 128 real queries
each, `all-MiniLM-L6-v2` 384-d) and builds the preregistered Round 263
integrated shadow scorecard (`#49–#50`).

Writes runs_v3/research_round263_part6_touche_cf_shadow/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round263_part6_touche_cf_shadow"
BEIR_DIR = Path.home() / ".cache" / "exetasis_beir"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _eval_corpus(name: str, model: SentenceTransformer, device: torch.device) -> Dict[str, Any]:
    cdir = BEIR_DIR / name
    doc_texts: List[str] = []
    with (cdir / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            doc_texts.append(f"{title} {body}".strip() if title else body)
            if len(doc_texts) >= 10000:
                break
    q_texts: List[str] = []
    with (cdir / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_texts.append(str(row["text"]))
            if len(q_texts) >= 128:
                break

    D_np = model.encode(doc_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q_np = model.encode(q_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)

    rng = np.random.default_rng(26306)
    rev_np = rng.random(D_np.shape[0]) <= 0.20
    Dg = torch.from_numpy(D_np).to(device)
    Qg = torch.from_numpy(Q_np).to(device)
    rev_g = torch.from_numpy(rev_np).to(device)

    n_ref = min(64, Q_np.shape[0])
    cpu_ref = np.empty((n_ref, 10), dtype=np.int64)
    for i in range(n_ref):
        sc = np.where(rev_np, -1e9, D_np @ Q_np[i])
        cpu_ref[i] = np.argsort(-sc, kind="stable")[:10]

    batches = []
    bs_list = [b for b in (1, 8, 32, 64) if b <= Q_np.shape[0]]
    with torch.no_grad():
        for bs in bs_list:
            for _ in range(3):
                sc = (Qg[:bs] @ Dg.T).masked_fill(rev_g.unsqueeze(0), -1e9)
                _ = torch.topk(sc, 10, dim=1).indices.cpu().numpy()
            torch.cuda.synchronize(device)
            n_b = 100
            tb0 = time.perf_counter()
            oracle_ok = 0
            for bi in range(n_b):
                off = (bi * bs) % (Q_np.shape[0] - bs) if bs < Q_np.shape[0] else 0
                sc = (Qg[off : off + bs] @ Dg.T).masked_fill(rev_g.unsqueeze(0), -1e9)
                idx = torch.topk(sc, 10, dim=1).indices.cpu().numpy()
                torch.cuda.synchronize(device)
                if bi == 0:
                    chk = min(bs, n_ref)
                    oracle_ok = int(sum(1 for j in range(chk) if np.array_equal(idx[j], cpu_ref[off + j])))
            wall = time.perf_counter() - tb0
            batches.append({
                "batch_size": bs,
                "timed_batches": n_b,
                "sustained_wall_qps": round((n_b * bs) / max(wall, 1e-9), 1),
                "cpu_oracle_matches_b0": f"{oracle_ok}/{min(bs, n_ref)}",
                "cpu_oracle_ok": oracle_ok == min(bs, n_ref),
            })
    del Dg, Qg, rev_g
    torch.cuda.empty_cache()
    return {
        "corpus": name,
        "n_docs": int(D_np.shape[0]),
        "n_queries": int(Q_np.shape[0]),
        "batches": batches,
        "all_oracle_ok": all(b["cpu_oracle_ok"] for b in batches),
    }


def _build_scorecard() -> Dict[str, Any]:
    parts = [
        "research_round263_phaseA_fixes",
        "research_round263_part2_sustained_gpu_batching",
        "research_round263_part3_batchAB_races",
        "research_round263_part4_quora_revocation_microbatch",
        "research_round263_part5_1m_disjoint_batched",
    ]
    status = {}
    for p in parts:
        rp = REPO_ROOT / "runs_v3" / p / "results.json"
        status[p] = bool(json.loads(rp.read_text()).get("all_ok", False)) if rp.exists() else False
    return {
        "deployment_mode": "shadow_only",
        "prior_parts_verified": len(status),
        "prior_parts_all_ok": sum(1 for v in status.values() if v),
        "part_status": status,
        "open_gates": [
            "Independent native Windows verification of round263_worker.py (ccd25cb)",
            "Autonomous permanent writes and shared production serving remain in shadow mode",
        ],
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    snap = sorted((HUB / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())[0]
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)

    touche = _eval_corpus("webis-touche2020", model, device)
    cf = _eval_corpus("climate-fever", model, device)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    scorecard = _build_scorecard()
    all_ok = (
        touche["all_oracle_ok"]
        and cf["all_oracle_ok"]
        and scorecard["prior_parts_all_ok"] == scorecard["prior_parts_verified"]
        and scorecard["deployment_mode"] == "shadow_only"
    )
    out = {
        "round": "263_part6_touche_cf_shadow",
        "commit": _git_head(),
        "review_commit": "2f25116",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v263_sha256": _sha256_file(REPO_ROOT / "round263_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "corpora_43": [touche, cf],
        "shadow_scorecard_49_50": scorecard,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
