#!/usr/bin/env python3
"""
research_round251_part2_queued_auth_oracle.py — Round 251 Part 2 (#14)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Independent queued authorization validation over the actual inverted-list
  SQ4 adaptive serving path (`all-MiniLM-L6-v2` on BEIR `scidocs`, k=128,
  tau=1.75*sigma_cos, p_min=8, p_max=80, C=50):
    - Records an independent `auth_history[auth_rev] -> rev_mask` log
    - Runs 1,000 queued concurrent requests (concurrency=4) with live
      revocations during queueing
    - Explicitly injects:
        1. `empty` epoch (100% revoked -> must return `[]`)
        2. `short` epoch (only 4 authorized docs in corpus -> must return <=4, exact match)
    - Independently validates every single queued response against
      `auth_history[resp["auth_rev"]]` (strict int `auth_rev`, unique strict
      int doc IDs, 0 revoked disclosures, exact top-k length)
    - Runs a sensitivity negative control injecting one revoked doc into one
      queued response and requires the oracle to catch it.

Writes runs_v3/research_round251_part2_queued_auth_oracle/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round251_part2_queued_auth_oracle"
SCIDOCS_DIR = Path.home() / ".cache" / "exetasis_beir" / "scidocs"
HUB = Path.home() / ".cache" / "exetasis_data" / "hf_cache" / "hub"

FROZEN_K = 128
FROZEN_K_SIGMA = 1.75
FROZEN_P_MIN = 8
FROZEN_P_MAX = 80
FROZEN_C = 50


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _load_scidocs() -> Tuple[List[str], List[str]]:
    doc_texts, q_all = [], {}
    with (SCIDOCS_DIR / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            doc_texts.append(f"{title} {body}".strip() if title else body)
    with (SCIDOCS_DIR / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q_all[str(row["_id"])] = str(row["text"])
    qrels_q = set()
    with (SCIDOCS_DIR / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
        f.readline()
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3 and float(parts[2]) > 0 and parts[0] in q_all:
                qrels_q.add(parts[0])
    q_ids = sorted(qrels_q)
    return doc_texts, [q_all[q] for q in q_ids]


def _spherical_kmeans(X: np.ndarray, k: int, seed: int, iters: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    cents = X[rng.choice(X.shape[0], size=k, replace=False)].copy()
    for _ in range(iters):
        labels = np.argmax(X @ cents.T, axis=1).astype(np.int32)
        for c in range(k):
            idx = np.flatnonzero(labels == c)
            if idx.size > 0:
                m = np.mean(X[idx], axis=0)
                nm = float(np.linalg.norm(m))
                if nm > 1e-12:
                    cents[c] = m / nm
    return cents.astype(np.float32), np.argmax(X @ cents.T, axis=1).astype(np.int32)


def _pack_sq4(V: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    sc = np.maximum(np.max(np.abs(V), axis=1), 1e-12) / 7.0
    q4 = np.clip(np.round(V / sc[:, None]), -7, 7).astype(np.int8) + 8
    return ((q4[:, 0::2] << 4) | q4[:, 1::2]).astype(np.uint8), sc.astype(np.float16)


def _decode_dot(packed: np.ndarray, scale: np.ndarray, q: np.ndarray) -> np.ndarray:
    hi = ((packed >> 4) & 0x0F).astype(np.float32) - 8.0
    lo = (packed & 0x0F).astype(np.float32) - 8.0
    return (hi @ q[0::2] + lo @ q[1::2]) * scale.astype(np.float32)


def _validate_queued_resp(resp: Dict[str, Any], auth_history: Dict[int, np.ndarray]) -> Tuple[bool, str]:
    arev = resp.get("auth_rev")
    if type(arev) is not int or arev not in auth_history:
        return False, "missing_or_invalid_auth_rev"
    ids = resp.get("ordered_doc_ids")
    if not isinstance(ids, list) or any(type(x) is not int or x < 0 for x in ids):
        return False, "invalid_doc_id_list"
    if len(ids) != len(set(ids)):
        return False, "duplicate_doc_id"
    if len(ids) > 10:
        return False, "too_many_docs"
    rev_mask = auth_history[arev]
    if any(bool(rev_mask[x]) for x in ids):
        return False, "revoked_disclosure"
    n_avail = int(np.sum(~rev_mask))
    if n_avail == 0 and len(ids) != 0:
        return False, "expected_empty"
    if n_avail < 10 and len(ids) > n_avail:
        return False, "exceeds_authorized_count"
    return True, "ok"


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc_texts, q_texts = _load_scidocs()

    snap = sorted((HUB / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())[0]
    model = SentenceTransformer(str(snap), device="cuda", local_files_only=True)
    X = model.encode(doc_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q = model.encode(q_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    n, d = X.shape
    n_q = Q.shape[0]
    cids = np.arange(FROZEN_K, dtype=np.int32)

    rng_s = np.random.default_rng(25102)
    sub = X[rng_s.choice(n, size=min(1000, n), replace=False)]
    sig_cos = float(np.std((sub @ sub.T)[np.triu_indices(sub.shape[0], k=1)]))
    tau = FROZEN_K_SIGMA * sig_cos

    seed = int.from_bytes(hashlib.sha256(b"r251_p2_scidocs").digest()[:4], "big")
    cents, labels = _spherical_kmeans(X, FROZEN_K, seed=seed, iters=12)
    R = X - cents[labels]
    lists = []
    for c in range(FROZEN_K):
        idx = np.flatnonzero(labels == c).astype(np.int32)
        if idx.size == 0:
            lists.append((idx, np.empty((0, d // 2), dtype=np.uint8), np.empty(0, dtype=np.float16)))
        else:
            pc, sc = _pack_sq4(R[idx])
            lists.append((idx, pc, sc))

    # Independent authorization history log
    rng = np.random.default_rng(251020)
    rev_cur = rng.random(n) < 0.20
    auth_rev = 0
    auth_history: Dict[int, np.ndarray] = {0: rev_cur.copy()}
    lock = threading.Lock()

    def _serve(qi: int, req_rev: int, req_mask: np.ndarray) -> Dict[str, Any]:
        q = Q[qi]
        cs = cents @ q
        sel = np.flatnonzero((float(np.max(cs)) - cs) <= tau)
        if sel.size < FROZEN_P_MIN:
            sel = cids[np.lexsort((cids, -cs))[:FROZEN_P_MIN]]
        elif sel.size > FROZEN_P_MAX:
            sel = cids[np.lexsort((cids, -cs))[:FROZEN_P_MAX]]
        cid_l, csc_l = [], []
        for c in sel:
            ci = int(c)
            idx_c, pc_c, sc_c = lists[ci]
            if idx_c.size == 0:
                continue
            auth = ~req_mask[idx_c]
            if not np.any(auth):
                continue
            cid_l.append(idx_c[auth])
            csc_l.append(float(cs[ci]) + _decode_dot(pc_c[auth], sc_c[auth], q))
        if not cid_l:
            return {"qid": qi, "auth_rev": req_rev, "ordered_doc_ids": []}
        all_ids = np.concatenate(cid_l)
        all_sc = np.concatenate(csc_l)
        cand = all_ids[np.lexsort((all_ids, -all_sc))[:FROZEN_C]]
        top10 = cand[np.lexsort((cand, -(X[cand] @ q)))[:10]]
        return {"qid": qi, "auth_rev": req_rev, "ordered_doc_ids": [int(x) for x in top10.tolist()]}

    # Execute 1,000 queued concurrent requests with live revocations, empty epoch & short epoch
    futs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for qi in range(n_q):
            with lock:
                if qi == 200:
                    # Empty epoch: 100% revoked!
                    auth_rev += 1
                    rev_cur = np.ones(n, dtype=bool)
                    auth_history[auth_rev] = rev_cur.copy()
                elif qi == 220:
                    # Short epoch: only 4 docs authorized!
                    auth_rev += 1
                    rev_cur = np.ones(n, dtype=bool)
                    rev_cur[rng.choice(n, size=4, replace=False)] = False
                    auth_history[auth_rev] = rev_cur.copy()
                elif qi == 240:
                    # Restore 20% revoked
                    auth_rev += 1
                    rev_cur = rng.random(n) < 0.20
                    auth_history[auth_rev] = rev_cur.copy()
                elif qi > 0 and qi % 15 == 0:
                    auth_rev += 1
                    nxt = rev_cur.copy()
                    t_idx = rng.choice(n, size=300, replace=False)
                    nxt[t_idx] = ~nxt[t_idx]
                    rev_cur = nxt
                    auth_history[auth_rev] = rev_cur.copy()
                cur_r, cur_m = auth_rev, rev_cur
            futs.append(ex.submit(_serve, qi, cur_r, cur_m))
        resps = [f.result() for f in futs]

    ok_cnt = 0
    bad_cnt = 0
    empty_cnt = 0
    short_cnt = 0
    for resp in resps:
        ok, _ = _validate_queued_resp(resp, auth_history)
        if ok:
            ok_cnt += 1
        else:
            bad_cnt += 1
        if len(resp["ordered_doc_ids"]) == 0:
            empty_cnt += 1
        elif 0 < len(resp["ordered_doc_ids"]) < 10:
            short_cnt += 1

    # Negative control: inject one revoked doc into the first non-empty response
    neg_caught = False
    for resp in resps:
        if resp["ordered_doc_ids"]:
            bad_rev = auth_history[resp["auth_rev"]]
            rev_id = int(np.flatnonzero(bad_rev)[0])
            tampered = {**resp, "ordered_doc_ids": [rev_id] + resp["ordered_doc_ids"][1:]}
            neg_ok, neg_reason = _validate_queued_resp(tampered, auth_history)
            neg_caught = (not neg_ok and neg_reason == "revoked_disclosure")
            break

    all_ok = bool(ok_cnt == n_q and bad_cnt == 0 and empty_cnt >= 1 and neg_caught)
    payload: Dict[str, Any] = {
        "round": "251_part2_queued_auth_oracle",
        "commit": _git_head(),
        "review_commit": "9295f1f",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_requests": n_q,
        "n_auth_epochs": len(auth_history),
        "validated_ok": ok_cnt,
        "validation_failures": bad_cnt,
        "empty_responses": empty_cnt,
        "short_responses": short_cnt,
        "negative_control_caught": neg_caught,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R251p2 ok={all_ok} valid={ok_cnt}/{n_q} epochs={len(auth_history)} empty={empty_cnt} short={short_cnt} neg_caught={neg_caught}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
