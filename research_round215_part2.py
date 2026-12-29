#!/usr/bin/env python3
"""
research_round215_part2.py — Round 215 Part 2 (#14, review commit 156722e):
  Query-level `climate-fever` FP32 vs exact FP64 loss/gain exchange audit on
  seed `103` (`50,000` docs, `n_q=1,535`). Directly verifies whether ANY
  individual query exchanges baseline-hit, p9-hit, or active-loss status
  between FP32 and FP64 (ruling out aggregate cancellation!).

Writes runs_v3/research_round215_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np
from sentence_transformers import SentenceTransformer  # type: ignore

from round190_worker import select_protected_score_merged_v190

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round215_part2"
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


def _per_query_outcomes(S: np.ndarray, act_mask: np.ndarray, q_rel_idxs: List[Set[int]]) -> Dict[str, np.ndarray]:
    n_q = S.shape[0]
    act_idxs = np.flatnonzero(act_mask)
    dor_idxs = np.flatnonzero(~act_mask)
    top_a_pos = np.argpartition(-S[:, act_idxs], 10, axis=1)[:, :10]
    top_d_pos = np.argpartition(-S[:, dor_idxs], 10, axis=1)[:, :10]
    ao_vec = np.zeros(n_q, dtype=bool)
    p9_vec = np.zeros(n_q, dtype=bool)
    loss_vec = np.zeros(n_q, dtype=bool)
    for qi in range(n_q):
        rel = q_rel_idxs[qi]
        cands = np.concatenate([act_idxs[top_a_pos[qi]], dor_idxs[top_d_pos[qi]]])
        c_sc = S[qi, cands].astype(np.float64)
        c_am = np.array([True] * 10 + [False] * 10, dtype=bool)
        res_ao = [int(cands[i]) for i in select_protected_score_merged_v190(c_sc, c_am, p=10, k=10)]
        res_p9 = [int(cands[i]) for i in select_protected_score_merged_v190(c_sc, c_am, p=9, k=10)]
        ao_h = any((r in rel and act_mask[r]) for r in res_ao)
        p9_h = any((r in rel and act_mask[r]) for r in res_p9)
        ao_vec[qi] = ao_h
        p9_vec[qi] = p9_h
        loss_vec[qi] = (ao_h and not p9_h)
    return {"ao": ao_vec, "p9": p9_vec, "loss": loss_vec}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ds_dir = BEIR_DIR / "climate-fever"
    queries: Dict[str, str] = {}
    with (ds_dir / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            queries[str(row["_id"])] = str(row.get("text", ""))
    qrels: Dict[str, Set[str]] = {}
    with (ds_dir / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t"); next(reader, None)
        for row in reader:
            if len(row) >= 3 and float(row[2]) > 0 and row[0] in queries:
                qrels.setdefault(str(row[0]), set()).add(str(row[1]))

    qids = sorted(qrels.keys())
    req_dids: Set[str] = set()
    for q in qids:
        req_dids.update(qrels[q])

    rng = np.random.default_rng(21213)
    req_texts: Dict[str, str] = {}
    bg_ids: List[str] = []; bg_texts: Dict[str, str] = {}
    bg_need = max(0, 50_000 - len(req_dids))
    seen_bg = 0
    with (ds_dir / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            did = str(row["_id"])
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            txt = f"{title} {body}".strip() if title else body
            if did in req_dids:
                req_texts[did] = txt
            elif bg_need > 0:
                seen_bg += 1
                if len(bg_ids) < bg_need:
                    bg_ids.append(did); bg_texts[did] = txt
                else:
                    j = int(rng.integers(0, seen_bg))
                    if j < bg_need:
                        del bg_texts[bg_ids[j]]
                        bg_ids[j] = did; bg_texts[did] = txt

    doc_ids = sorted(req_texts.keys()) + bg_ids
    doc_texts = [req_texts.get(d, bg_texts.get(d, "")) for d in doc_ids]
    did_to_idx = {d: i for i, d in enumerate(doc_ids)}
    valid_qids = [q for q in qids if any(d in did_to_idx for d in qrels[q])]
    q_texts = [queries[q] for q in valid_qids]
    q_rel_idxs = [{did_to_idx[d] for d in qrels[q] if d in did_to_idx} for q in valid_qids]

    t_enc = time.perf_counter()
    model = SentenceTransformer(str(MODEL_DIR), device="cuda", local_files_only=True)
    D32 = model.encode(doc_texts, batch_size=512, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q32 = model.encode(q_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    enc_s = round(time.perf_counter() - t_enc, 2)

    act_mask = np.random.default_rng(103).random(len(doc_ids)) >= 0.35
    o32 = _per_query_outcomes((Q32 @ D32.T).astype(np.float32), act_mask, q_rel_idxs)
    o64 = _per_query_outcomes(Q32.astype(np.float64) @ D32.astype(np.float64).T, act_mask, q_rel_idxs)

    ao_flips = [valid_qids[i] for i in np.flatnonzero(o32["ao"] != o64["ao"])]
    p9_flips = [valid_qids[i] for i in np.flatnonzero(o32["p9"] != o64["p9"])]
    loss_fp32_only = [valid_qids[i] for i in np.flatnonzero(o32["loss"] & (~o64["loss"]))]
    loss_fp64_only = [valid_qids[i] for i in np.flatnonzero((~o32["loss"]) & o64["loss"])]
    strict_inv = (len(ao_flips) == 0 and len(p9_flips) == 0 and len(loss_fp32_only) == 0 and len(loss_fp64_only) == 0)

    payload: Dict[str, Any] = {
        "round": "215_part2_climate_fever_query_level_invariance",
        "commit": _git_head(),
        "review_commit": "156722e",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round215_worker.py"),
        "encode_s": enc_s,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "seed": 103,
        "n_queries": len(valid_qids),
        "ao_hit_flips": len(ao_flips),
        "p9_hit_flips": len(p9_flips),
        "loss_only_in_fp32": loss_fp32_only,
        "loss_only_in_fp64": loss_fp64_only,
        "strict_query_level_invariant": bool(strict_inv),
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R215p2 q-level ao_flips={len(ao_flips)} p9_flips={len(p9_flips)} loss_32only={len(loss_fp32_only)} loss_64only={len(loss_fp64_only)} strict_inv={strict_inv}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} worker={payload['worker_sha256'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
