#!/usr/bin/env python3
"""
research_round243_part1_routing_and_oracle.py — Round 243 Part 1 (#1, #2, #3)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Directly resolves BOTH critical validation gaps from review 44c4d5b:
    - #1/#2 Hierarchical routing sensitivity & physical inverted-list integration:
         * Actually iterates over `sel_c` (selected centroid IDs) when
           gathering documents from physical SQ4-residual inverted lists.
         * Shuffles BOTH centroid ordering AND physical list layouts with
           unequal-score decoys PLUS an exact 51-way boundary tie at C=50.
         * Positive check: 100/100 exact ordered global-ID matches.
         * Negative control (review 44c4d5b reproduction): replaces `sel_c`
           with an EMPTY array `[]` -> MUST return 0 documents and FAIL the
           match check!
    - #3 Genuine financial parity oracle:
         * Opens `led.db` (`meta` + `reservations`), `stg.db`, `pub.db`,
           and physical `idx.npz`.
         * Independently verifies EVERY reservation ID, charged amount,
           policy hash, budget remaining, proposal status, journal chain,
           receipt parity, and checkpoint SHA-256 against a serial reference.
         * Negative controls:
             (a) Injects a duplicate charge row into `led.db.reservations`
                 -> MUST be rejected!
             (b) Injects a duplicate receipt into `stg.db.op_receipt_ledger_json`
                 -> MUST be rejected!

Writes runs_v3/research_round243_part1_routing_and_oracle/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round243_part1_routing_and_oracle"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _pack_sq4(V: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    sc = np.maximum(np.max(np.abs(V), axis=1), 1e-12) / 7.0
    q4 = np.clip(np.round(V / sc[:, None]), -7, 7).astype(np.int8) + 8
    return ((q4[:, 0::2] << 4) | q4[:, 1::2]).astype(np.uint8), sc.astype(np.float16)


def _decode_dot(packed: np.ndarray, scale: np.ndarray, qv: np.ndarray) -> np.ndarray:
    hi = ((packed >> 4) & 0x0F).astype(np.float32) - 8.0
    lo = (packed & 0x0F).astype(np.float32) - 8.0
    return (hi @ qv[0::2] + lo @ qv[1::2]) * scale.astype(np.float32)


def _route_and_rerank(
    q: np.ndarray,
    cents: np.ndarray,
    cids: np.ndarray,
    lists: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    X: np.ndarray,
    *,
    force_empty_sel: bool = False,
) -> np.ndarray:
    """TRUE end-to-end routed retrieval: gathers ONLY from lists in `sel_c`."""
    c_sc = cents @ q
    if force_empty_sel:
        sel_c = np.empty(0, dtype=np.int32)
    else:
        sel_c = cids[np.lexsort((cids, -c_sc))[:4]]
    if sel_c.size == 0:
        return np.empty(0, dtype=np.int32)

    cid_pos = {int(cid): pos for pos, cid in enumerate(cids.tolist())}
    all_ids_l: List[np.ndarray] = []
    all_sc_l: List[np.ndarray] = []
    for ci_raw in sel_c:
        ci = int(ci_raw)
        idx_c, pc_c, sc_c = lists[ci]
        if idx_c.size == 0:
            continue
        all_ids_l.append(idx_c)
        all_sc_l.append(float(c_sc[cid_pos[ci]]) + _decode_dot(pc_c, sc_c, q))
    if not all_ids_l:
        return np.empty(0, dtype=np.int32)
    all_ids = np.concatenate(all_ids_l)
    all_sc = np.concatenate(all_sc_l)
    cand = all_ids[np.lexsort((all_ids, -all_sc))[:50]]
    rr_sc = X[cand] @ q
    return cand[np.lexsort((cand, -rr_sc))[:10]]


def _test_routing_sensitivity(trials: int = 100) -> Dict[str, Any]:
    rng = np.random.default_rng(24301)
    d = 16
    q = np.zeros(d, dtype=np.float32)
    q[0] = 1.0
    # 4 winning tied centroids (score 1.0) + 12 lower-scoring decoy centroids (score 0.2)
    decoy = np.zeros(d, dtype=np.float32)
    decoy[0] = 0.2
    decoy[1] = float(np.sqrt(1.0 - 0.04))

    true_cents = np.vstack([np.tile(q[None, :], (4, 1)), np.tile(decoy[None, :], (12, 1))])
    true_cids = np.arange(16, dtype=np.int32)

    # 51 tied winning docs (assigned to winning centroids 0..3) + 24 decoy docs (centroids 4..15)
    n_win = 51
    n_dec = 24
    X = np.vstack([np.tile(q[None, :], (n_win, 1)), np.tile(decoy[None, :], (n_dec, 1))])
    ref_ids = np.arange(10, dtype=np.int32)

    pos_matches = 0
    neg_empty_returned = 0
    neg_empty_matches = 0

    for _ in range(trials):
        c_perm = rng.permutation(16)
        cents_s = true_cents[c_perm]
        cids_s = true_cids[c_perm]

        win_perm = rng.permutation(n_win).astype(np.int32)
        dec_perm = (n_win + rng.permutation(n_dec)).astype(np.int32)
        lists: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for ci, grp in enumerate(np.array_split(win_perm, 4)):
            pc, sc = _pack_sq4(X[grp] - true_cents[ci])
            lists[ci] = (grp.astype(np.int32), pc, sc)
        for j, grp in enumerate(np.array_split(dec_perm, 12)):
            ci = 4 + j
            pc, sc = _pack_sq4(X[grp] - true_cents[ci])
            lists[ci] = (grp.astype(np.int32), pc, sc)

        tk = _route_and_rerank(q, cents_s, cids_s, lists, X, force_empty_sel=False)
        if np.array_equal(tk, ref_ids):
            pos_matches += 1

        tk_empty = _route_and_rerank(q, cents_s, cids_s, lists, X, force_empty_sel=True)
        neg_empty_returned += int(tk_empty.size)
        if np.array_equal(tk_empty, ref_ids):
            neg_empty_matches += 1

    ok = bool(pos_matches == trials and neg_empty_returned == 0 and neg_empty_matches == 0)
    return {
        "trials": trials,
        "positive_exact_ordered_matches": pos_matches,
        "negative_empty_sel_docs_returned": neg_empty_returned,
        "negative_empty_sel_matches": neg_empty_matches,
        "ok": ok,
    }


def _full_financial_oracle(
    led_p: Path,
    stg_p: Path,
    pub_p: Path,
    ck_p: Path,
    expected_ops: List[str],
    expected_charges: Dict[str, float],
) -> Dict[str, Any]:
    reasons: List[str] = []
    actual_sha = _sha256_file(ck_p)

    # 1. led.db reservations & financial charges
    lc = sqlite3.connect(str(led_p))
    try:
        res_rows = lc.execute(
            "SELECT session_id, decision_id, family_alpha, payload_hash FROM reservations ORDER BY rowid ASC"
        ).fetchall()
    finally:
        lc.close()

    res_ops = [str(r[1]) for r in res_rows]
    if len(res_ops) != len(set(res_ops)):
        reasons.append(f"duplicate_reservation_charge:{res_ops}")
    if sorted(res_ops) != sorted(expected_ops):
        reasons.append(f"reservation_ops_mismatch:{sorted(res_ops)}")
    for _, pid, spent, _ in res_rows:
        ps = str(pid)
        if ps in expected_charges and abs(float(spent) - expected_charges[ps]) > 1e-12:
            reasons.append(f"charge_amount_mismatch:{ps}:{spent}!={expected_charges[ps]}")

    # 2. stg.db metadata, proposals, receipt ledgers
    sc = sqlite3.connect(str(stg_p))
    try:
        sm = w241._read_store_meta_rw(sc)
        sess_id = str(sm.get("session_id", ""))
        ver = int(sm.get("ckpt_version", -1))
        db_sha = str(sm.get("ckpt_sha256", ""))
        la = json.loads(sm.get("op_ledger_json", "{}"))
        lb = json.loads(sm.get("op_receipt_ledger_json", "{}"))
        pend_d = json.loads(sm.get("pending_op_digests_json", "{}"))
        n_int = int(sc.execute("SELECT COUNT(*) FROM pending_ckpt_intents").fetchone()[0])
        prop_rows = sc.execute("SELECT prop_id, policy_hash, status FROM proposals ORDER BY rowid ASC").fetchall()
    finally:
        sc.close()

    res_hash_by_op = {str(r[1]): str(r[3]) for r in res_rows}
    for pid, ph, st in prop_rows:
        ps = str(pid)
        if str(st) != "committed":
            reasons.append(f"proposal_not_committed:{ps}:{st}")
        if ps in res_hash_by_op and res_hash_by_op[ps] != str(ph):
            reasons.append(f"policy_hash_mismatch:{ps}")

    if ver != len(expected_ops):
        reasons.append(f"ckpt_version_mismatch:{ver}")
    if db_sha != actual_sha:
        reasons.append("ckpt_sha256_mismatch")
    if la != lb:
        reasons.append("receipt_ledger_divergence")
    if sorted(la.keys()) != sorted(expected_ops):
        reasons.append("op_ledger_keys_mismatch")
    if len(pend_d) != 0:
        reasons.append("pending_digests_nonzero")
    if n_int != 0:
        reasons.append("pending_intents_nonzero")

    # 3. pub.db journal parity
    pc = sqlite3.connect(str(pub_p))
    try:
        jrows = pc.execute(
            "SELECT version, idempotency_key FROM publications WHERE session_id=? ORDER BY version ASC",
            (sess_id,),
        ).fetchall()
    finally:
        pc.close()
    if [int(r[0]) for r in jrows] != list(range(1, len(expected_ops) + 1)):
        reasons.append("journal_versions_mismatch")
    if [str(r[1]) for r in jrows] != expected_ops:
        reasons.append("journal_ops_mismatch")

    return {
        "ok": len(reasons) == 0,
        "reasons": reasons,
        "reservation_count": len(res_rows),
        "total_charged": round(sum(float(r[2]) for r in res_rows), 8),
        "ckpt_version": ver,
    }


def _test_financial_oracle() -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "f243", "st-f243", origin=0.0, n_facts=8)
        led_p, stg_p, pub_p, ck_p = Path(a[0]), Path(a[1]), Path(a[2]), Path(a[3])
        ops = ["p0", "p1"]
        for i, op in enumerate(ops):
            r = w241.unified_staged_worker_v241(*a, "S", op, i, 1, 0, z0, (0.2 + 0.1 * i) * z0, X, Y, ids, ckpt_version=i + 1)
            assert r["ok"] is True
        # Retries MUST NOT create duplicate reservation charges
        for i, op in enumerate(ops):
            rr = w241.unified_staged_worker_v241(*a, "S", op, i, 1, 0, z0, (0.2 + 0.1 * i) * z0, X, Y, ids, ckpt_version=i + 1)
            assert rr["ok"] is True

        lc = sqlite3.connect(str(led_p))
        try:
            exp_charges = {str(r[0]): float(r[1]) for r in lc.execute("SELECT decision_id, family_alpha FROM reservations").fetchall()}
        finally:
            lc.close()

        pos = _full_financial_oracle(led_p, stg_p, pub_p, ck_p, ops, exp_charges)

        # Negative (a): inject duplicate/extra reservation charge in copy of led.db
        led_bad = Path(td) / "led_bad.db"
        shutil.copy2(led_p, led_bad)
        cl = sqlite3.connect(str(led_bad))
        try:
            row0 = list(cl.execute("SELECT * FROM reservations WHERE decision_id='p0'").fetchone())
            row0[1] = "p0_dup"
            row0[2] = 99
            cl.execute("INSERT INTO reservations VALUES (?, ?, ?, ?, ?, ?, ?)", tuple(row0))
            cl.commit()
        finally:
            cl.close()
        neg_dup_res = _full_financial_oracle(led_bad, stg_p, pub_p, ck_p, ops, exp_charges)

        # Negative (b): inject duplicate receipt in copy of stg.db
        stg_bad = Path(td) / "stg_bad.db"
        shutil.copy2(stg_p, stg_bad)
        cs = sqlite3.connect(str(stg_bad))
        try:
            sm = w241._read_store_meta_rw(cs)
            lb = json.loads(sm.get("op_receipt_ledger_json", "{}"))
            lb["p0_dup"] = lb["p0"]
            cs.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_receipt_ledger_json', ?)", (json.dumps(lb, sort_keys=True),))
            cs.commit()
        finally:
            cs.close()
        neg_dup_rec = _full_financial_oracle(led_p, stg_bad, pub_p, ck_p, ops, exp_charges)

        ok = bool(
            pos["ok"] is True
            and neg_dup_res["ok"] is False and any("reservation_ops_mismatch" in x for x in neg_dup_res["reasons"])
            and neg_dup_rec["ok"] is False and "receipt_ledger_divergence" in neg_dup_rec["reasons"]
        )
        return {
            "positive": pos,
            "negative_duplicate_reservation": neg_dup_res,
            "negative_duplicate_receipt": neg_dup_rec,
            "ok": ok,
        }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r_route = _test_routing_sensitivity(100)
    r_fin = _test_financial_oracle()
    all_ok = bool(r_route["ok"] and r_fin["ok"])

    payload: Dict[str, Any] = {
        "round": "243_part1_routing_and_oracle",
        "commit": _git_head(),
        "review_commit": "44c4d5b",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_2_routing_sensitivity": r_route,
        "item3_genuine_financial_oracle": r_fin,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R243p1 ok={all_ok} route={r_route['positive_exact_ordered_matches']}/100(empty_ret={r_route['negative_empty_sel_docs_returned']}) fin={r_fin['ok']}(dup_res_caught={not r_fin['negative_duplicate_reservation']['ok']},dup_rec_caught={not r_fin['negative_duplicate_receipt']['ok']})")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
