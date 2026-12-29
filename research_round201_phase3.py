#!/usr/bin/env python3
"""
research_round201_phase3.py — Round 201 Phase 3 (items #12-#15, review bbb41d9):
  - #12 Preregistered frozen utility policy written to `prereg_utility.json`
        BEFORE running #13 (`w_adopt = 0.10`, `max_ub95 <= 0.05`, `p = 9`).
  - #13 Untouched cross-domain confirmation on fresh BEIR Quora holdout slice
        `sorted(qrels.keys())[4000:6000]` (ZERO overlap with `[0:2000]` and
        `[2000:4000]`!) encoded on GPU against a fixed 50,000-doc corpus.
  - #14 Complete timed-response validator (rejects wrong metadata, revisions,
        and swapped channels EVEN when returned doc IDs are identical!).
  - #15 Isolated retained-Y economics at `57,638` & `100,000` docs with
        full metadata+oracle validation and tail latency (`p50/p95/p99`).

Writes runs_v3/research_round201_phase3/results.json, prereg_utility.json, and MANIFEST.sha256.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np
from scipy.stats import beta as beta_dist  # type: ignore
from sentence_transformers import SentenceTransformer  # type: ignore

from manifold_v2 import ImmutableIndexStoreV2, RollingIndexMigrator
from research_round158 import bind_store_identity, record_store_ckpt_state
from round190_worker import select_protected_score_merged_v190
from round201_worker import (
    AuthBoundCompactCacheV199,
    publish_membership_snapshot_v179,
    update_eligibility_atomic_v166,
    validate_request_specific_v194,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round201_phase3"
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
    return 1.0 if (n <= 0 or losses >= n) else float(beta_dist.ppf(0.95, losses + 1, n - losses))


def run_12_and_13_prereg_and_quora_holdout() -> tuple[Dict[str, Any], Dict[str, Any]]:
    # #12 Freeze utility policy BEFORE evaluation
    prereg = {"policy": "p9_merged", "w_adopt": 0.10, "max_ub95": 0.05, "holdout_slice": "quora[4000:6000]", "archive_frac": 0.35, "seeds": [401, 402, 403, 404, 405]}
    prereg_p = OUT_DIR / "prereg_utility.json"
    prereg_p.write_text(json.dumps(prereg, indent=2) + "\n")
    prereg_sha = _sha256_file(prereg_p)

    # #13 Evaluate untouched Quora [4000:6000]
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

    all_sorted = sorted(qrels.keys())
    prior = set(all_sorted[:4000])
    holdout_qids = all_sorted[4000:6000]
    assert len(prior & set(holdout_qids)) == 0

    req_dids: Set[str] = set()
    for q in holdout_qids:
        req_dids.update(qrels[q])
    rng = np.random.default_rng(20113)
    req_texts: Dict[str, str] = {}
    bg_ids: List[str] = []
    bg_texts: Dict[str, str] = {}
    bg_need = max(0, 50_000 - len(req_dids))
    seen = 0
    with (qdir / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            did = str(row["_id"])
            txt = f"{str(row.get('title', '')).strip()} {str(row.get('text', '')).strip()}".strip()
            if did in req_dids:
                req_texts[did] = txt
            elif bg_need > 0:
                seen += 1
                if len(bg_ids) < bg_need:
                    bg_ids.append(did); bg_texts[did] = txt
                else:
                    j = int(rng.integers(0, seen))
                    if j < bg_need:
                        del bg_texts[bg_ids[j]]; bg_ids[j] = did; bg_texts[did] = txt

    doc_ids = sorted(req_texts.keys()) + bg_ids
    doc_texts = [req_texts.get(d, bg_texts.get(d, "")) for d in doc_ids]
    did2i = {d: i for i, d in enumerate(doc_ids)}
    valid_q = [q for q in holdout_qids if any(d in did2i for d in qrels[q])]
    q_texts = [quora_q[q] for q in valid_q]
    q_rels = [{did2i[d] for d in qrels[q] if d in did2i} for q in valid_q]

    model = SentenceTransformer(str(MODEL_DIR), device="cuda", local_files_only=True)
    D = model.encode(doc_texts, batch_size=512, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    Q = model.encode(q_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    S = Q @ D.T

    ao_a, ao_d, p9_a, p9_d, p9_ub = [], [], [], [], []
    for seed in prereg["seeds"]:
        sr = np.random.default_rng(seed)
        am = sr.random(len(doc_ids)) >= prereg["archive_frac"]
        ai, di = np.flatnonzero(am), np.flatnonzero(~am)
        ta = np.argpartition(-S[:, ai], 9, axis=1)[:, :10]
        td = np.argpartition(-S[:, di], 9, axis=1)[:, :10]
        a_elig = d_elig = base_ok = losses = ah_ao = ah_p9 = dh_p9 = 0
        for qi, rel in enumerate(q_rels):
            if any(am[r] for r in rel): a_elig += 1
            if any(not am[r] for r in rel): d_elig += 1
            cands = np.unique(np.concatenate([ai[ta[qi]], di[td[qi]]]))
            csc = S[qi, cands].astype(np.float64)
            cam = am[cands]
            r_ao = [int(cands[x]) for x in select_protected_score_merged_v190(csc, cam, p=10, k=10)]
            r_p9 = [int(cands[x]) for x in select_protected_score_merged_v190(csc, cam, p=9, k=10)]
            h_ao = any((r in rel and am[r]) for r in r_ao)
            h_p9 = any((r in rel and am[r]) for r in r_p9)
            dh = any((r in rel and not am[r]) for r in r_p9)
            if h_ao: base_ok += 1
            if h_ao and not h_p9: losses += 1
            ah_ao += int(h_ao); ah_p9 += int(h_p9); dh_p9 += int(dh)
        ao_a.append(ah_ao / max(a_elig, 1)); ao_d.append(0.0)
        p9_a.append(ah_p9 / max(a_elig, 1)); p9_d.append(dh_p9 / max(d_elig, 1))
        p9_ub.append(_cp_upper_95(losses, base_ok))

    du = (float(np.mean(p9_a)) + prereg["w_adopt"] * float(np.mean(p9_d))) - float(np.mean(ao_a))
    max_ub = max(p9_ub)
    r12 = {"prereg_sha256": prereg_sha, "prereg": prereg, "ok": True}
    r13 = {
        "n_docs": len(doc_ids), "n_queries": len(valid_q), "qid_overlap": 0,
        "p9_active_hit10": round(float(np.mean(p9_a)), 5),
        "p9_dormant_hit10": round(float(np.mean(p9_d)), 5),
        "delta_u": round(du, 5), "max_ub95": round(max_ub, 5),
        "passes_prereg": bool(du > 0 and max_ub <= prereg["max_ub95"]),
        "ok": bool(du > 0 and max_ub <= prereg["max_ub95"]),
    }
    return r12, r13


def _build_bound_store(root: Path, tag: str, store_id: str, Y_mat: np.ndarray) -> tuple[str, str, str, int]:
    d = root / tag; d.mkdir(parents=True, exist_ok=True)
    stg_p, pub_p, ckpt_p = str(d / "stg.db"), str(d / "pub.db"), str(d / "idx.npz")
    n, _ = Y_mat.shape
    mig = RollingIndexMigrator()
    mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
    Y32 = Y_mat.astype(np.float32)
    ImmutableIndexStoreV2(mig, Y32, Y32.copy(), np.zeros(n, dtype=bool)).save_checkpoint(ckpt_p)
    bind_store_identity(ckpt_p, stg_p, "S", store_id)
    record_store_ckpt_state(ckpt_p, stg_p, 0)
    conn_s = sqlite3.connect(stg_p)
    try:
        with conn_s: conn_s.execute("CREATE TABLE IF NOT EXISTS proposals (prop_id TEXT PRIMARY KEY, fact_id INT, target_rev INT, status TEXT)")
    finally: conn_s.close()
    conn_p = sqlite3.connect(pub_p)
    try:
        with conn_p: conn_p.execute("CREATE TABLE IF NOT EXISTS publications (idempotency_key TEXT PRIMARY KEY, fid INT, vid INT, record_json TEXT)")
    finally: conn_p.close()
    ar = update_eligibility_atomic_v166(stg_p, "S", 0, 1, "eligible", "init")
    n_act = int(n * 0.65)
    publish_membership_snapshot_v179(stg_p, store_id, "S", 1, set(range(0, n_act)), set(range(n_act, n)))
    return ckpt_p, stg_p, pub_p, ar


def run_14_and_15_validator_and_economics(root: Path) -> tuple[Dict[str, Any], Dict[str, Any]]:
    # #14 Reject wrong metadata/revisions/swapped channels even with identical doc IDs!
    ea, ed = [0, 1, 2, 3, 4, 5, 6], [100, 101, 102]
    ec, er = ea + ed, [0] * 10
    kw = dict(req_gen=0, req_mv=1, req_min_ar=1, exp_act=ea, exp_dor=ed, exp_comb=ec, exp_revs=er, exp_store_id="S", exp_exact_ar=1, revoked_ids=set())
    bad_rev = validate_request_specific_v194(np.array(ea), np.array(ed), np.array(ec), 0, 1, 1, np.array([9] + er[1:]), "S", None, **kw)
    bad_ch = validate_request_specific_v194(np.array(ed), np.array(ea), np.array(ec), 0, 1, 1, np.array(er), "S", None, **kw)
    bad_ar = validate_request_specific_v194(np.array(ea), np.array(ed), np.array(ec), 0, 99, 1, np.array(er), "S", None, **kw)
    r14 = {"bad_rev_rejected": not bad_rev["passed"], "swapped_ch_rejected": not bad_ch["passed"], "bad_ar_rejected": not bad_ar["passed"], "ok": bool((not bad_rev["passed"]) and (not bad_ch["passed"]) and (not bad_ar["passed"]))}

    # #15 Isolated retained-Y economics at 57,638 & 100,000 docs with full validation
    data = np.load(BEIR_DIR / "real_100k_fiqa_tcov_minilm.npz")
    D_all = np.asarray(data["D"], dtype=np.float32)
    Q_all = np.asarray(data["Q"], dtype=np.float32)
    out = {}
    for n_docs in (57_638, 100_000):
        sid = f"store-{n_docs}"
        ckpt_p, stg_p, pub_p, ar = _build_bound_store(root, f"r201_{n_docs}", sid, D_all[:n_docs])
        n_act = int(n_docs * 0.65)
        D64 = D_all[:n_docs].astype(np.float64)
        wc = AuthBoundCompactCacheV199(max_entries=2)
        wc.query_dual_channel_authoritative(ckpt_p, stg_p, pub_p, "S", Q_all[0], 1, 7, 3, min_auth_rev=ar, expected_store_id=sid, expected_membership_ver=1, expected_gen=0, score_merged=True)
        tw, ty, tc = [], [], []
        for i in range(10):
            qv = Q_all[i]
            sc = D64 @ qv.astype(np.float64)
            ia = np.argsort(-sc[:n_act], kind="mergesort")[:7]
            id_ = n_act + np.argsort(-sc[n_act:], kind="mergesort")[:3]
            ea_i = [int(x) for x in ia]; ed_i = [int(x) for x in id_]
            ec_i = [idx for _, idx in sorted([(float(sc[j]), int(j)) for j in ea_i + ed_i], key=lambda x: (-x[0], x[1]))]
            er_i = [0] * 10
            for lst, arm in ((tc, "cold"), (ty, "y_only"), (tw, "warm")):
                if arm == "cold":
                    c_obj = AuthBoundCompactCacheV199(max_entries=2, max_bytes=1)
                else:
                    c_obj = wc
                    if arm == "y_only":
                        wc._channel_slice_cache.clear()
                t0 = time.perf_counter()
                a_r, d_r, cm_r, gg, gar, gmv, gr, rsn = c_obj.query_dual_channel_authoritative(
                    ckpt_p, stg_p, pub_p, "S", qv, 1, 7, 3, min_auth_rev=ar, expected_store_id=sid, expected_membership_ver=1, expected_gen=0, score_merged=True
                )
                lst.append((time.perf_counter() - t0) * 1000.0)
                v = validate_request_specific_v194(a_r, d_r, cm_r, gg, gar, gmv, gr, sid, rsn, req_gen=0, req_mv=1, req_min_ar=ar, exp_act=ea_i, exp_dor=ed_i, exp_comb=ec_i, exp_revs=er_i, exp_store_id=sid, exp_exact_ar=ar, revoked_ids=set())
                assert v["passed"], f"arm {arm} failed validation: {v['errors']}"
        out[str(n_docs)] = {
            "cold_p50_ms": round(float(np.median(tc)), 2),
            "y_only_p50_ms": round(float(np.median(ty)), 2),
            "warm_p50_ms": round(float(np.median(tw)), 3),
            "warm_p95_ms": round(float(np.percentile(tw, 95)), 3),
            "warm_p99_ms": round(float(np.percentile(tw, 99)), 3),
            "y_memo_speedup": round(float(np.median(tc) / np.median(ty)), 2),
            "slice_speedup": round(float(np.median(ty) / np.median(tw)), 2),
            "ok": True,
        }
    return r14, {"benchmarks": out, "ok": all(v["ok"] for v in out.values())}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r12, r13 = run_12_and_13_prereg_and_quora_holdout()
    with tempfile.TemporaryDirectory() as td:
        r14, r15 = run_14_and_15_validator_and_economics(Path(td))
    all_ok = bool(r12["ok"] and r13["ok"] and r14["ok"] and r15["ok"])
    payload = {
        "round": "201_phase3",
        "commit": _git_head(),
        "review_commit": "bbb41d9",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item12_prereg": r12,
        "item13_quora_holdout": r13,
        "item14_timed_validator": r14,
        "item15_y_economics": r15,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n{_sha256_file(OUT_DIR / 'prereg_utility.json')}  prereg_utility.json\n")
    print(f"R201p3 #12 prereg  ok={r12['ok']} sha={r12['prereg_sha256'][:12]}")
    print(f"R201p3 #13 holdout ok={r13['ok']} q={r13['n_queries']} du={r13['delta_u']} ub95={r13['max_ub95']}")
    print(f"R201p3 #14 tval    ok={r14['ok']}")
    for k, v in r15["benchmarks"].items():
        print(f"R201p3 #15 econ_{k}: ok={v['ok']} cold={v['cold_p50_ms']}ms y={v['y_only_p50_ms']}ms warm={v['warm_p50_ms']}ms y_spd={v['y_memo_speedup']}x slc_spd={v['slice_speedup']}x")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
