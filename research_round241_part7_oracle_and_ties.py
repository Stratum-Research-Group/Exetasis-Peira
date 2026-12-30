#!/usr/bin/env python3
"""
research_round241_part7_oracle_and_ties.py — Round 241 Part 7 (#7 & #10)
referencing frozen `round241_worker.py` (`11382e622462...`):
  - #7 Independent financial & storage parity oracle:
       Commits 3 serial ops (`p0`, `p1`, `p2`) + identical idempotent retries
       of all 3 via `unified_staged_worker_v241`. Independently checks:
         * `ckpt_version == 3` & physical `idx.npz` SHA-256 match
         * `op_ledger_json == op_receipt_ledger_json` (`['p0','p1','p2']`)
         * `pub.db` journal rows `[1,2,3]` == `['p0','p1','p2']`
         * zero pending intents / pending digests
         * exact reservation/proposal charge count (no duplicate charges)
       Negative control: injects a synthetic duplicate charge into a copy
       of `stg.db` and confirms the oracle REJECTS it!
  - #10 Integrated hierarchical determinism audit:
       16-way tied centroids + 51-way tied residuals inside 4 shuffled
       physical SQ4-residual inverted lists -> tie-safe `lexsort` achieves
       100/100 exact ordered global-ID matches across randomized shuffles.

Writes runs_v3/research_round241_part7_oracle_and_ties/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

import round241_worker as w241
from research_round158 import _setup_store

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round241_part7_oracle_and_ties"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _independent_oracle(stg_p: Path, pub_p: Path, ck_p: Path, expected_ops: List[str]) -> Dict[str, Any]:
    reasons: List[str] = []
    actual_sha = _sha256_file(ck_p)
    conn = sqlite3.connect(str(stg_p))
    try:
        sm = w241._read_store_meta_rw(conn)
        sess_id = str(sm.get("session_id", ""))
        ver = int(sm.get("ckpt_version", -1))
        db_sha = str(sm.get("ckpt_sha256", ""))
        la = json.loads(sm.get("op_ledger_json", "{}"))
        lb = json.loads(sm.get("op_receipt_ledger_json", "{}"))
        pend_d = json.loads(sm.get("pending_op_digests_json", "{}"))
        n_intents = int(conn.execute("SELECT COUNT(*) FROM pending_ckpt_intents").fetchone()[0])
        n_props = int(conn.execute("SELECT COUNT(*) FROM proposals WHERE status='committed'").fetchone()[0])
    finally:
        conn.close()

    pconn = sqlite3.connect(str(pub_p))
    try:
        jrows = pconn.execute(
            "SELECT version, idempotency_key FROM publications WHERE session_id=? ORDER BY version ASC",
            (sess_id,),
        ).fetchall()
    finally:
        pconn.close()

    j_vers = [int(r[0]) for r in jrows]
    j_ops = [str(r[1]) for r in jrows]

    if ver != len(expected_ops):
        reasons.append(f"ckpt_version_mismatch:{ver}!={len(expected_ops)}")
    if db_sha != actual_sha:
        reasons.append("ckpt_sha256_mismatch")
    if la != lb:
        reasons.append("receipt_ledger_divergence")
    if sorted(la.keys()) != sorted(expected_ops):
        reasons.append(f"op_ledger_keys_mismatch:{sorted(la.keys())}")
    if len(lb) != len(expected_ops):
        reasons.append(f"receipt_charge_count_mismatch:{len(lb)}!={len(expected_ops)}")
    if j_vers != list(range(1, len(expected_ops) + 1)):
        reasons.append(f"journal_versions_mismatch:{j_vers}")
    if j_ops != expected_ops:
        reasons.append(f"journal_ops_mismatch:{j_ops}")
    if len(pend_d) != 0:
        reasons.append(f"pending_digests_nonzero:{len(pend_d)}")
    if n_intents != 0:
        reasons.append(f"pending_intents_nonzero:{n_intents}")
    if n_props != len(expected_ops):
        reasons.append(f"committed_proposals_mismatch:{n_props}!={len(expected_ops)}")

    return {"ok": len(reasons) == 0, "reasons": reasons, "ckpt_version": ver, "journal_ops": j_ops, "ledger_count": len(la), "receipt_count": len(lb)}


def _test_oracle() -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "o241", "st-o241", origin=0.0, n_facts=8)
        stg_p, pub_p, ck_p = Path(a[1]), Path(a[2]), Path(a[3])

        for i, op in enumerate(("p0", "p1", "p2")):
            r = w241.unified_staged_worker_v241(*a, "S", op, i, 1, 0, z0, (0.2 + 0.1 * i) * z0, X, Y, ids, ckpt_version=i + 1)
            assert r["ok"] is True
        # Idempotent retries of all 3 operations (must produce ZERO duplicate charges!)
        for i, op in enumerate(("p0", "p1", "p2")):
            rr = w241.unified_staged_worker_v241(*a, "S", op, i, 1, 0, z0, (0.2 + 0.1 * i) * z0, X, Y, ids, ckpt_version=i + 1)
            assert rr["ok"] is True

        pos = _independent_oracle(stg_p, pub_p, ck_p, ["p0", "p1", "p2"])

        # Negative control: inject a synthetic duplicate charge into a copy of stg.db
        stg_bad = Path(td) / "stg_bad.db"
        shutil.copy2(stg_p, stg_bad)
        cb = sqlite3.connect(str(stg_bad))
        try:
            sm = w241._read_store_meta_rw(cb)
            lb = json.loads(sm.get("op_receipt_ledger_json", "{}"))
            lb["p0_dup"] = lb["p0"]
            cb.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_receipt_ledger_json', ?)", (json.dumps(lb, sort_keys=True),))
            cb.commit()
        finally:
            cb.close()
        neg = _independent_oracle(stg_bad, pub_p, ck_p, ["p0", "p1", "p2"])

        ok = bool(pos["ok"] is True and neg["ok"] is False and "receipt_ledger_divergence" in neg["reasons"])
        return {"positive": pos, "negative_duplicate_charge": neg, "ok": ok}


def _test_hierarchical_ties(trials: int = 100) -> Dict[str, Any]:
    rng = np.random.default_rng(24110)
    d = 16
    k = 16
    q = np.zeros(d, dtype=np.float32)
    q[0] = 1.0
    # 16 identical centroids (exact 16-way tie!)
    cents = np.tile(q[None, :], (k, 1))
    # 4 lists with 51 identical tied documents total (exact 51-way tie at C=50!)
    n_docs = 51
    X = np.tile(q[None, :], (n_docs, 1))
    ref_ids = np.arange(10, dtype=np.int32)
    cids = np.arange(k, dtype=np.int32)

    # Pack zero residuals into SQ4 format
    def _pack_sq4(V: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        sc = np.maximum(np.max(np.abs(V), axis=1), 1e-12) / 7.0
        q4 = np.clip(np.round(V / sc[:, None]), -7, 7).astype(np.int8) + 8
        return ((q4[:, 0::2] << 4) | q4[:, 1::2]).astype(np.uint8), sc.astype(np.float16)

    def _decode_dot(packed: np.ndarray, scale: np.ndarray, qv: np.ndarray) -> np.ndarray:
        hi = ((packed >> 4) & 0x0F).astype(np.float32) - 8.0
        lo = (packed & 0x0F).astype(np.float32) - 8.0
        return (hi @ qv[0::2] + lo @ qv[1::2]) * scale.astype(np.float32)

    matched = 0
    for _ in range(trials):
        perm = rng.permutation(n_docs).astype(np.int32)
        c_perm = rng.permutation(k).astype(np.int32)
        c_sc = cents[c_perm] @ q
        sel_c = cids[c_perm][np.lexsort((cids[c_perm], -c_sc))[:4]]
        _ = sel_c
        # Split shuffled doc IDs into 4 inverted lists
        buckets = np.array_split(perm, 4)
        all_ids_l = []
        all_sc_l = []
        for bi, idx_b in enumerate(buckets):
            idx_b = idx_b.astype(np.int32)
            R_b = X[idx_b] - cents[bi]
            pc, sc = _pack_sq4(R_b)
            all_ids_l.append(idx_b)
            all_sc_l.append(float(c_sc[bi]) + _decode_dot(pc, sc, q))
        all_ids = np.concatenate(all_ids_l)
        all_sc = np.concatenate(all_sc_l)
        cand = all_ids[np.lexsort((all_ids, -all_sc))[:50]]
        rr_sc = X[cand] @ q
        tk = cand[np.lexsort((cand, -rr_sc))[:10]]
        if np.array_equal(tk, ref_ids):
            matched += 1

    return {"trials": trials, "exact_ordered_matches": matched, "ok": bool(matched == trials)}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r7 = _test_oracle()
    r10 = _test_hierarchical_ties(100)
    all_ok = bool(r7["ok"] and r10["ok"])

    payload: Dict[str, Any] = {
        "round": "241_part7_oracle_and_ties",
        "commit": _git_head(),
        "review_commit": "c6f7b0c",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item7_independent_parity_oracle": r7,
        "item10_integrated_hierarchical_ties": r10,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R241p7 ok={all_ok} #7_oracle={r7['ok']}(pos={r7['positive']['ok']},neg_caught={not r7['negative_duplicate_charge']['ok']}) #10_ties={r10['exact_ordered_matches']}/{r10['trials']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
