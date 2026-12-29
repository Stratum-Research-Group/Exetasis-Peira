#!/usr/bin/env python3
"""
research_round192_part2.py — Round 192 Part 2 (review commit 9062384):
  - #6 Full untouched BEIR Quora corpus (`522,931` documents) encoded with
       offline `all-MiniLM-L6-v2` on GPU, evaluating `2,000` sorted test
       queries across 5 archiving seeds (`frac=0.35`) using
       `select_protected_score_merged_v190`. Reports exact one-sided 95%
       Clopper-Pearson upper bounds on active-hit loss vs `10+0`.
  - #7 Authenticated live serving benchmark at `57,638` and `100,000`
       documents using real `AuthBoundCompactCacheV192` +
       `query_dual_channel_authoritative` calls on real cached vectors
       (`real_100k_fiqa_tcov_minilm.npz`), reporting `p50/p95/p99` ms, QPS,
       cache loads/hits, and exact `unique_backing_bytes_v192`.

Writes runs_v3/research_round192_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np
import torch
from scipy.stats import beta as beta_dist  # type: ignore
from sentence_transformers import SentenceTransformer  # type: ignore

from round192_worker import (
    AuthBoundCompactCacheV192,
    publish_membership_snapshot_v179,
    select_protected_score_merged_v190,
    update_eligibility_atomic_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round192_part2"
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


def _cp_upper_95(losses: int, n: int) -> float:
    if n <= 0 or losses >= n:
        return 1.0
    return float(beta_dist.ppf(0.95, losses + 1, n - losses))


def _ndcg_at_10(ranked: List[int], rel_set: Set[int]) -> float:
    if not rel_set:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 1.0) for r, idx in enumerate(ranked[:10], start=1) if idx in rel_set)
    idcg = sum(1.0 / math.log2(r + 1.0) for r in range(1, min(10, len(rel_set)) + 1))
    return dcg / idcg if idcg > 0 else 0.0


@torch.no_grad()
def run_item6_full_quora() -> Dict[str, Any]:
    qdir = BEIR_DIR / "quora"
    quora_queries: Dict[str, str] = {}
    with (qdir / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            quora_queries[str(row["_id"])] = str(row.get("text", ""))

    qrels: Dict[str, Set[str]] = {}
    with (qdir / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader, None)
        for row in reader:
            if len(row) >= 3 and float(row[2]) > 0 and row[0] in quora_queries:
                qrels.setdefault(row[0], set()).add(str(row[1]))

    selected_qids = sorted(qrels.keys())[:2000]
    doc_ids: List[str] = []
    doc_texts: List[str] = []
    with (qdir / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_ids.append(str(row["_id"]))
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            doc_texts.append(f"{title} {body}".strip() if title else body)

    did_to_idx = {d: i for i, d in enumerate(doc_ids)}
    n_docs = len(doc_ids)
    valid_qids = [q for q in selected_qids if any(d in did_to_idx for d in qrels[q])]
    q_texts = [quora_queries[q] for q in valid_qids]
    q_rel_idxs = [{did_to_idx[d] for d in qrels[q] if d in did_to_idx} for q in valid_qids]
    n_q = len(valid_qids)

    t_enc = time.perf_counter()
    model = SentenceTransformer(str(MODEL_DIR), device="cuda", local_files_only=True)
    # Encode full 522,931 docs in FP16 on GPU, keep as FP16 tensor on GPU for ultra-fast exact scoring!
    D_chunks: List[torch.Tensor] = []
    bs = 1024
    for start in range(0, n_docs, bs):
        emb = model.encode(
            doc_texts[start:start + bs],
            batch_size=bs,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        D_chunks.append(torch.from_numpy(emb.astype(np.float16)).cuda())
    D_gpu = torch.cat(D_chunks, dim=0)
    del D_chunks
    Q_np = model.encode(
        q_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True
    ).astype(np.float16)
    Q_gpu = torch.from_numpy(Q_np).cuda()
    enc_s = round(time.perf_counter() - t_enc, 2)

    # Full exact similarity matrix computed in query chunks on GPU (FP32 accumulation for accuracy)
    # Extract per-seed top-10 active & top-10 dormant candidates directly on GPU without materializing 4GB RAM!
    policies = ("active_only_10_0", "global_p0", "p7_merged", "p8_merged", "p9_merged")
    agg: Dict[str, List[Dict[str, Any]]] = {p: [] for p in policies}

    for seed in (101, 102, 103, 104, 105):
        srng = np.random.default_rng(seed)
        act_mask_np = srng.random(n_docs) >= 0.35
        act_mask_gpu = torch.from_numpy(act_mask_np).cuda()
        act_idxs_np = np.flatnonzero(act_mask_np)
        dor_idxs_np = np.flatnonzero(~act_mask_np)
        act_idxs_gpu = torch.from_numpy(act_idxs_np).cuda()
        dor_idxs_gpu = torch.from_numpy(dor_idxs_np).cuda()

        top_a_list: List[np.ndarray] = []
        top_a_sc_list: List[np.ndarray] = []
        top_d_list: List[np.ndarray] = []
        top_d_sc_list: List[np.ndarray] = []

        qbs = 250
        D_act = D_gpu[act_idxs_gpu]
        D_dor = D_gpu[dor_idxs_gpu]
        for qs in range(0, n_q, qbs):
            Qb = Q_gpu[qs:qs + qbs]
            Sa = (Qb @ D_act.T).float()
            va, ia = torch.topk(Sa, k=10, dim=1)
            top_a_list.append(act_idxs_np[ia.cpu().numpy()])
            top_a_sc_list.append(va.cpu().numpy())
            del Sa, va, ia

            Sd = (Qb @ D_dor.T).float()
            vd, id_ = torch.topk(Sd, k=10, dim=1)
            top_d_list.append(dor_idxs_np[id_.cpu().numpy()])
            top_d_sc_list.append(vd.cpu().numpy())
            del Sd, vd, id_

        del D_act, D_dor, act_mask_gpu, act_idxs_gpu, dor_idxs_gpu
        top_a_idx = np.concatenate(top_a_list, axis=0)
        top_a_sc = np.concatenate(top_a_sc_list, axis=0)
        top_d_idx = np.concatenate(top_d_list, axis=0)
        top_d_sc = np.concatenate(top_d_sc_list, axis=0)

        per_pol_act = {p: 0 for p in policies}
        per_pol_dor = {p: 0 for p in policies}
        per_pol_loss = {p: 0 for p in policies}
        per_pol_ndcg = {p: 0.0 for p in policies}
        n_act_elig = 0
        n_dor_elig = 0
        n_base_ok = 0

        for qi in range(n_q):
            rel = q_rel_idxs[qi]
            if any(act_mask_np[r] for r in rel):
                n_act_elig += 1
            if any(not act_mask_np[r] for r in rel):
                n_dor_elig += 1
            cands = np.concatenate([top_a_idx[qi], top_d_idx[qi]])
            c_sc = np.concatenate([top_a_sc[qi], top_d_sc[qi]]).astype(np.float64)
            c_am = np.array([True] * 10 + [False] * 10, dtype=bool)

            ord_ao = select_protected_score_merged_v190(c_sc, c_am, p=10, k=10)
            res_ao = [int(cands[i]) for i in ord_ao]
            ao_hit = any((r in rel and act_mask_np[r]) for r in res_ao)
            if ao_hit:
                n_base_ok += 1
            per_pol_act["active_only_10_0"] += int(ao_hit)
            per_pol_ndcg["active_only_10_0"] += _ndcg_at_10(res_ao, rel)

            for pol, p_val in (("global_p0", 0), ("p7_merged", 7), ("p8_merged", 8), ("p9_merged", 9)):
                ord_p = select_protected_score_merged_v190(c_sc, c_am, p=p_val, k=10)
                res_p = [int(cands[i]) for i in ord_p]
                ah = any((r in rel and act_mask_np[r]) for r in res_p)
                dh = any((r in rel and not act_mask_np[r]) for r in res_p)
                per_pol_act[pol] += int(ah)
                per_pol_dor[pol] += int(dh)
                if ao_hit and not ah:
                    per_pol_loss[pol] += 1
                per_pol_ndcg[pol] += _ndcg_at_10(res_p, rel)

        for pol in policies:
            losses = per_pol_loss[pol]
            ub95 = _cp_upper_95(losses, n_base_ok) if pol != "active_only_10_0" else 0.0
            agg[pol].append({
                "seed": seed,
                "n_base_ok": n_base_ok,
                "active_losses": losses,
                "ub95": round(ub95, 5),
                "pass_5pct": bool(ub95 < 0.05),
                "active_hit10": round(per_pol_act[pol] / max(n_act_elig, 1), 5),
                "dormant_hit10": round(per_pol_dor[pol] / max(n_dor_elig, 1), 5),
                "ndcg10": round(per_pol_ndcg[pol] / n_q, 5),
            })

    summary = {}
    for pol, rows in agg.items():
        summary[pol] = {
            "mean_n_base_ok": round(float(np.mean([r["n_base_ok"] for r in rows])), 1),
            "mean_active_losses": round(float(np.mean([r["active_losses"] for r in rows])), 2),
            "max_ub95": round(float(max(r["ub95"] for r in rows)), 5),
            "seeds_pass_5pct": sum(1 for r in rows if r["pass_5pct"]),
            "mean_active_hit10": round(float(np.mean([r["active_hit10"] for r in rows])), 5),
            "mean_dormant_hit10": round(float(np.mean([r["dormant_hit10"] for r in rows])), 5),
            "mean_ndcg10": round(float(np.mean([r["ndcg10"] for r in rows])), 5),
            "per_seed": rows,
        }
    return {
        "dataset": "beir/quora-full",
        "corpus_docs": n_docs,
        "n_queries": n_q,
        "encode_s": enc_s,
        "archive_frac": 0.35,
        "n_seeds": 5,
        "policies": summary,
        "ok": bool(n_docs == 522931 and n_q >= 1900),
    }


def _build_real_live_store(root: Path, tag: str, store_id: str, Y_mat: np.ndarray) -> tuple[Path, Path, Path, int]:
    n, d = Y_mat.shape
    ckpt = root / f"{tag}.npz"
    stg = root / f"{tag}_stg.db"
    jrn = root / f"{tag}_jrn.db"

    np.savez(
        ckpt,
        version=np.array([1], dtype=np.int64),
        Y=Y_mat.astype(np.float32),
        X_mig=Y_mat.astype(np.float32),
        mask=np.ones(n, dtype=bool),
        cal=np.zeros(d, dtype=np.float32),
        digest="r192_real",
        committed_keys=json.dumps([]),
    )
    conn = sqlite3.connect(str(stg))
    try:
        with conn:
            conn.execute("CREATE TABLE IF NOT EXISTS store_meta (key TEXT PRIMARY KEY, value TEXT)")
            conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('store_id', ?)", (store_id,))
            conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('auth_rev', '0')")
            conn.execute("CREATE TABLE IF NOT EXISTS row_eligibility (session_id TEXT, fact_id INT, eligible INT, status TEXT, reason TEXT, PRIMARY KEY (session_id, fact_id))")
            conn.execute("CREATE TABLE IF NOT EXISTS fact_revisions (session_id TEXT, fact_id INT, rev INT, PRIMARY KEY (session_id, fact_id))")
    finally:
        conn.close()
    conn_j = sqlite3.connect(str(jrn))
    try:
        with conn_j:
            conn_j.execute("CREATE TABLE IF NOT EXISTS journal (id INTEGER PRIMARY KEY AUTOINCREMENT, state TEXT)")
    finally:
        conn_j.close()

    ar = update_eligibility_atomic_v166(str(stg), "S", 0, 1, "eligible", "init")
    n_act = int(n * 0.65)
    publish_membership_snapshot_v179(str(stg), store_id, "S", 1, set(range(0, n_act)), set(range(n_act, n)))
    return ckpt, stg, jrn, ar


def run_item7_authenticated_serving(root: Path) -> Dict[str, Any]:
    data = np.load(BEIR_DIR / "real_100k_fiqa_tcov_minilm.npz")
    D_all = np.asarray(data["D"], dtype=np.float32)
    Q_all = np.asarray(data["Q"], dtype=np.float32)

    results = {}
    for n_docs in (57_638, 100_000):
        sid = f"store-{n_docs}"
        ckpt, stg, jrn, ar = _build_real_live_store(root, f"r192_{n_docs}", sid, D_all[:n_docs])
        cache = AuthBoundCompactCacheV192(max_entries=2)
        n_q = 200
        # Warmup (builds Y cache + membership slice once)
        _ = cache.query_dual_channel_authoritative(
            str(ckpt), str(stg), str(jrn), "S", Q_all[0], 1, 7, 3,
            min_auth_rev=ar, expected_store_id=sid,
            expected_membership_ver=1, expected_gen=1, score_merged=True,
        )
        lats: List[float] = []
        ok_cnt = 0
        t0 = time.perf_counter()
        for i in range(n_q):
            qv = Q_all[i % len(Q_all)]
            t1 = time.perf_counter()
            act, dor, comb, gg, gar, gmv, gr, reason = cache.query_dual_channel_authoritative(
                str(ckpt), str(stg), str(jrn), "S", qv, 1, 7, 3,
                min_auth_rev=ar, expected_store_id=sid,
                expected_membership_ver=1, expected_gen=1, score_merged=True,
            )
            lats.append((time.perf_counter() - t1) * 1000.0)
            if reason is None and len(comb) == 10 and int(gg) == 1 and int(gmv) == 1:
                ok_cnt += 1
        wall_s = time.perf_counter() - t0
        la = np.asarray(lats, dtype=np.float64)
        snap = cache.inspect_actual_cached_bytes()
        own_b = cache.backing_ownership_bytes()
        results[str(n_docs)] = {
            "n_docs": n_docs,
            "n_queries": n_q,
            "ok_responses": ok_cnt,
            "wall_s": round(wall_s, 3),
            "throughput_qps": round(n_q / max(wall_s, 1e-9), 1),
            "p50_ms": round(float(np.percentile(la, 50)), 3),
            "p95_ms": round(float(np.percentile(la, 95)), 3),
            "p99_ms": round(float(np.percentile(la, 99)), 3),
            "y_cache_loads": snap["y_cache_loads"],
            "y_cache_hits": snap["y_cache_hits"],
            "unique_backing_bytes_v192": own_b,
            "owning_mib": round(own_b / (1024 * 1024), 2),
            "ok": bool(ok_cnt == n_q and snap["y_cache_loads"] == 1),
        }
    return {"benchmarks": results, "ok": all(v["ok"] for v in results.values())}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r6 = run_item6_full_quora()
    with tempfile.TemporaryDirectory() as td:
        r7 = run_item7_authenticated_serving(Path(td))
    all_ok = bool(r6["ok"] and r7["ok"])
    payload = {
        "round": "192_part2_full_quora_and_auth_bench",
        "commit": _git_head(),
        "review_commit": "9062384",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round192_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item6_full_quora": r6,
        "item7_authenticated_serving": r7,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R192p2 #6 full_quora ok={r6['ok']} docs={r6['corpus_docs']} q={r6['n_queries']} enc={r6['encode_s']}s")
    for pol in ("active_only_10_0", "global_p0", "p7_merged", "p8_merged", "p9_merged"):
        s = r6["policies"][pol]
        print(f"  {pol:18s} ndcg={s['mean_ndcg10']:.4f} act={s['mean_active_hit10']:.4f} dor={s['mean_dormant_hit10']:.4f} max_ub95={s['max_ub95']:.4f} pass5%={s['seeds_pass_5pct']}/5")
    for k, v in r7["benchmarks"].items():
        print(f"R192p2 #7 auth_{k}: ok={v['ok']} qps={v['throughput_qps']} p50={v['p50_ms']}ms p99={v['p99_ms']}ms own={v['owning_mib']}MiB hits={v['y_cache_hits']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
