#!/usr/bin/env python3
"""
research_round202_part5.py — Round 202 #11 (review df9f26c):
  Locates and replays the EXACT real-world FP32 vs FP64 interior order
  mismatch discovered in Round 201 Part 4 (`quora[6000:9000]` x `57,638` real
  MiniLM docs) through `rerank_selective_fp64_v202`, confirming it triggers
  FP64 fallback and repairs the ordering to match full FP64 identically!

Writes runs_v3/research_round202_part5/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
from sentence_transformers import SentenceTransformer  # type: ignore

from round202_worker import rerank_selective_fp64_v202

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round202_part5"
BEIR_DIR = Path.home() / ".cache" / "exetasis_beir"
MODEL_DIR = (
    Path.home()
    / ".cache"
    / "exetasis_data"
    / "hf_cache"
    / "hub"
    / "models--sentence-transformers--all-MiniLM-L6-v2"
    / "snapshots"
    / "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
)


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    qdir = BEIR_DIR / "quora"
    quora_q: Dict[str, str] = {}
    with (qdir / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            quora_q[str(r["_id"])] = str(r.get("text", ""))
    qrels: Dict[str, Set[str]] = {}
    with (qdir / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t"); next(reader, None)
        for row in reader:
            if len(row) >= 3 and float(row[2]) > 0 and row[0] in quora_q:
                qrels.setdefault(row[0], set()).add(str(row[1]))

    fresh_qids = sorted(qrels.keys())[6000:9000]
    q_texts = [quora_q[q] for q in fresh_qids]
    model = SentenceTransformer(str(MODEL_DIR), device="cuda", local_files_only=True)
    Q32 = model.encode(q_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)

    data = np.load(BEIR_DIR / "real_100k_fiqa_tcov_minilm.npz")
    D32 = np.asarray(data["D"][:57_638], dtype=np.float32)
    D64 = D32.astype(np.float64)

    replays: List[Dict] = []
    bs = 250
    for qs in range(0, len(Q32), bs):
        qe = min(len(Q32), qs + bs)
        S32 = Q32[qs:qe] @ D32.T
        S64 = Q32[qs:qe].astype(np.float64) @ D64.T
        for i in range(qe - qs):
            i32 = np.argsort(-S32[i], kind="mergesort")[:10].tolist()
            i64 = np.argsort(-S64[i], kind="mergesort")[:10].tolist()
            if i32 != i64:
                qidx = qs + i
                got, mode = rerank_selective_fp64_v202(D32, Q32[qidx], k=10, tau=1e-5)
                sc11 = S32[i, i32]
                min_gap = float(np.min(sc11[:9] - sc11[1:10]))
                replays.append({
                    "query_index": qidx,
                    "query_id": fresh_qids[qidx],
                    "min_interior_gap_fp32": round(min_gap, 8),
                    "fp32_top10": i32,
                    "fp64_top10": i64,
                    "v202_mode": mode,
                    "v202_top10": got,
                    "repaired_exact_match": bool(got == i64),
                })

    all_repaired = (len(replays) >= 1 and all(r["repaired_exact_match"] for r in replays))
    payload = {
        "round": "202_part5_replay_known_mismatch",
        "commit": _git_head(),
        "review_commit": "df9f26c",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round202_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_queries_scanned": len(Q32),
        "n_mismatches_found": len(replays),
        "replays": replays,
        "all_ok": bool(all_repaired),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R202p5 #11 replay ok={all_repaired} found={len(replays)} replays={replays}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_repaired}")
    return 0 if all_repaired else 1


if __name__ == "__main__":
    raise SystemExit(main())
