#!/usr/bin/env python3
"""
research_round253_part7_independent_49controls.py — Round 253 Part 7 (#1)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Closes Item #1 from independent Windows review 2844ff1:
    - Derives expected `policy_hash` (`payload_hash`) **100% INDEPENDENTLY
      BEFORE the initial write** in BOTH validation fixtures (`positive`/tamper
      fixture AND repeated-fact interleaved fixture) — ZERO reads from
      `proposals.policy_hash` to construct expected values!
    - Also verifies:
        * `exp_op_sha` derived before write from request inputs
        * `exp_ckpt_shas` hashed directly from physical `ck_p` after each gen
        * ALL 49 negative controls (`12` metadata + `37` storage) rejected
        * Positive control & repeated-fact interleaved control accepted!

Writes runs_v3/research_round253_part7_independent_49controls/results.json and MANIFEST.sha256.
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
from typing import Any, Dict, List

import numpy as np

import round241_worker as w241
from research_round158 import _setup_store
from research_round252_phaseA_49controls import (
    FROZEN_ALPHA,
    FROZEN_CHARGES,
    FROZEN_OPS,
    FROZEN_REP,
    FROZEN_SESSION,
    FROZEN_STAGE_SIZES,
    FROZEN_STAGE_WEIGHTS,
    FROZEN_STORE,
    _derive_op_sha,
    _validate_response_v252,
    _validate_storage_v252,
)
from round160_worker import _hash_payload, _select_ordered_complete

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round253_part7_independent_49controls"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _derive_policy_hash_prewrite(
    session_id: str,
    prop_id: str,
    fact_id: int,
    base_rev: int,
    target_rev: int,
    x_q: np.ndarray,
    m_base: np.ndarray,
    target: np.ndarray,
    X_arr: np.ndarray,
    Y_arr: np.ndarray,
    b_arr: np.ndarray,
    stage_sizes: List[int] = FROZEN_STAGE_SIZES,
    stage_weights: List[float] = FROZEN_STAGE_WEIGHTS,
    rep: int = FROZEN_REP,
    replaces_prop_id: str | None = None,
) -> str:
    p1 = _select_ordered_complete(X_arr, Y_arr, b_arr, stage_sizes[0], rep=rep, prior_order=None)
    assert p1 is not None, "insufficient evidence for stage 1"
    meta = json.dumps({
        "session": session_id,
        "prop_id": prop_id,
        "fact_id": fact_id,
        "base_rev": base_rev,
        "target_rev": target_rev,
        "x_q": np.asarray(x_q, dtype=np.float64).tolist(),
        "m_base": np.asarray(m_base, dtype=np.float64).tolist(),
        "target": np.asarray(target, dtype=np.float64).tolist(),
        "sizes": list(stage_sizes),
        "weights": [float(w) for w in stage_weights],
        "rep": rep,
        "replaces_prop_id": replaces_prop_id,
    }, sort_keys=True, separators=(",", ":"))
    return _hash_payload(meta, p1[0], p1[1], p1[2])


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z0 = np.eye(4, dtype=np.float64)[0]
    zeros = np.zeros(4, dtype=np.float64)

    # 12 metadata controls
    exp_ids = [5, 0, 1, 2, 3, 4, 6, 7, 8, 9]
    base_resp = {"store_id": "st-A", "ckpt_version": 1, "journal_len": 1, "auth_rev": 1, "ordered_doc_ids": list(exp_ids)}
    meta_pos = _validate_response_v252(base_resp, "st-A", 1, 1, 1, exp_ids, {99})
    meta_negs: Dict[str, Any] = {}
    for field in ("ckpt_version", "journal_len", "auth_rev"):
        for label, bad_val in (("bool_true", True), ("float_1_0", 1.0), ("neg_int", -1), ("str_1", "1")):
            meta_negs[f"{field}_{label}"] = _validate_response_v252({**base_resp, field: bad_val}, "st-A", 1, 1, 1, exp_ids, {99})

    # Fixture 1: 37 storage controls with ZERO reads from proposals for expectations!
    stor: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids, X, Y, *_ = _setup_store(root, "r253p7", FROZEN_STORE, origin=0.0, n_facts=8)
        led_p, stg_p, pub_p, ck_p = Path(a[0]), Path(a[1]), Path(a[2]), Path(a[3])

        exp_requests: Dict[str, Dict[str, Any]] = {}
        exp_op_shas: Dict[str, str] = {}
        exp_payload_hashes: Dict[str, str] = {}
        exp_ckpt_shas: Dict[str, str] = {}

        for i, op in enumerate(FROZEN_OPS):
            delta_vec = (0.2 + 0.1 * i) * z0
            cum_vec = delta_vec.copy()
            exp_requests[op] = {
                "fact_id": i, "target_rev": 1, "prev_rev": 0,
                "q_vec": z0, "m_base_vec": zeros, "delta_vec": delta_vec, "cum_target_vec": cum_vec,
            }
            exp_op_shas[op] = _derive_op_sha(FROZEN_SESSION, op, i, 1, 0, z0, delta_vec)
            # INDEPENDENT pre-write policy_hash derivation BEFORE calling worker!
            exp_payload_hashes[op] = _derive_policy_hash_prewrite(
                FROZEN_SESSION, op, i, 0, 1, z0, zeros, cum_vec, X, Y, ids,
            )
            r = w241.unified_staged_worker_v241(*a, FROZEN_SESSION, op, i, 1, 0, z0, delta_vec, X, Y, ids, ckpt_version=i + 1)
            assert r["ok"] is True
            exp_ckpt_shas[op] = _sha256_file(ck_p)

        def _val(lp: Path = led_p, sp: Path = stg_p, pp: Path = pub_p, cp: Path = ck_p) -> Dict[str, Any]:
            return _validate_storage_v252(
                lp, sp, pp, cp, FROZEN_STORE, FROZEN_SESSION, FROZEN_OPS, exp_requests,
                FROZEN_CHARGES, exp_op_shas, exp_ckpt_shas, exp_payload_hashes,
            )

        stor["positive"] = _val()

        def _mut(src: Path, tag: str, sqls: List[str]) -> Path:
            dst = root / f"{src.stem}_{tag}.db"
            shutil.copy2(src, dst)
            c = sqlite3.connect(str(dst))
            try:
                for q in sqls:
                    c.execute(q)
                c.commit()
            finally:
                c.close()
            return dst

        def _mut_ledgers(tag: str, fn) -> Path:
            dst = root / f"stg_{tag}.db"
            shutil.copy2(stg_p, dst)
            c = sqlite3.connect(str(dst))
            try:
                la = json.loads(w241._read_store_meta_rw(c)["op_ledger_json"])
                fn(la)
                blob = json.dumps(la, sort_keys=True)
                c.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_ledger_json', ?)", (blob,))
                c.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_receipt_ledger_json', ?)", (blob,))
                c.commit()
            finally:
                c.close()
            return dst

        def _mut_pub_rec(tag: str, ver: int, fn) -> Path:
            dst = root / f"pub_{tag}.db"
            shutil.copy2(pub_p, dst)
            c = sqlite3.connect(str(dst))
            try:
                raw = c.execute("SELECT record_json FROM publications WHERE version=?", (ver,)).fetchone()[0]
                rec = json.loads(raw)
                fn(rec)
                c.execute("UPDATE publications SET record_json=? WHERE version=?", (json.dumps(rec, sort_keys=True), ver))
                c.commit()
            finally:
                c.close()
            return dst

        def _mut_pub_real_v1() -> Path:
            dst = root / "pub_v10_real.db"
            shutil.copy2(pub_p, dst)
            c = sqlite3.connect(str(dst))
            try:
                rows_raw = c.execute(
                    "SELECT session_id, idempotency_key, doc_id, fid, vid, version, payload_hash, record_json FROM publications"
                ).fetchall()
                c.execute("DROP TABLE publications")
                c.execute(
                    "CREATE TABLE publications (session_id TEXT, idempotency_key TEXT, doc_id TEXT, fid INT, vid INT, version, payload_hash TEXT, record_json TEXT)"
                )
                for row in rows_raw:
                    rlist = list(row)
                    if rlist[5] == 1:
                        rlist[5] = 1.0
                    c.execute("INSERT INTO publications VALUES (?,?,?,?,?,?,?,?)", rlist)
                c.commit()
            finally:
                c.close()
            return dst

        # All 37 storage negative controls
        stor["neg_bump_0001"] = _val(lp=_mut(led_p, "bump", ["UPDATE reservations SET family_alpha=family_alpha+0.001 WHERE decision_id='p0'"]))
        stor["neg_extra_res"] = _val(lp=_mut(led_p, "extra", ["INSERT INTO reservations VALUES ('S','p0_dup',99,1,0.025,0.025,'h')"]))
        stor["neg_missing_p1"] = _val(lp=_mut(led_p, "miss", ["DELETE FROM reservations WHERE decision_id='p1'"]))
        stor["neg_wrong_session"] = _val(lp=_mut(led_p, "sess", ["UPDATE reservations SET session_id='BAD' WHERE decision_id='p0'"]))
        stor["neg_same_total_swap"] = _val(lp=_mut(led_p, "swap", ["UPDATE reservations SET family_alpha=family_alpha+0.001 WHERE decision_id='p0'", "UPDATE reservations SET family_alpha=family_alpha-0.001 WHERE decision_id='p1'"]))
        stor["neg_deleted_pub_gen2"] = _val(pp=_mut(pub_p, "del2", ["DELETE FROM publications WHERE version=2"]))
        stor["neg_changed_res_payload_hash"] = _val(lp=_mut(led_p, "phash", ["UPDATE reservations SET payload_hash='0000bad' WHERE decision_id='p0'"]))
        stor["neg_emptied_both_ledgers"] = _val(sp=_mut(stg_p, "empty", ["UPDATE store_meta SET value='{}' WHERE key IN ('op_ledger_json','op_receipt_ledger_json')"]))
        stor["neg_deleted_proposal_p1"] = _val(sp=_mut(stg_p, "delprop", ["DELETE FROM proposals WHERE prop_id='p1'"]))
        stor["neg_both_receipts_gen99"] = _val(sp=_mut_ledgers("gen99", lambda d: d["p1"].__setitem__("ckpt_version", 99)))
        stor["neg_both_receipts_op_sha"] = _val(sp=_mut_ledgers("badsha", lambda d: d["p0"].__setitem__("op_sha", "deadbeef")))
        stor["neg_pub_fid_99"] = _val(pp=_mut(pub_p, "fid99", ["UPDATE publications SET fid=99 WHERE version=1"]))
        stor["neg_journal_ver_2_5"] = _val(pp=_mut(pub_p, "v25", ["UPDATE publications SET version=2.5 WHERE version=2"]))
        stor["neg_res_text_nan"] = _val(lp=_mut(led_p, "nan", ["UPDATE reservations SET family_alpha='NaN' WHERE decision_id='p0'"]))
        stor["neg_null_receipts_both"] = _val(sp=_mut_ledgers("nullrec", lambda d: d.__setitem__("p0", None)))
        stor["neg_wrong_ckpt_sha_both"] = _val(sp=_mut_ledgers("badckpt", lambda d: d["p1"].__setitem__("ckpt_sha256", "a" * 64)))
        stor["neg_journal_ver_1_0"] = _val(pp=_mut_pub_real_v1())
        stor["neg_journal_wrong_session"] = _val(pp=_mut(pub_p, "badsess", ["UPDATE publications SET session_id='BAD' WHERE version=1"]))
        stor["neg_journal_wrong_payload_hash"] = _val(pp=_mut(pub_p, "badph", ["UPDATE publications SET payload_hash='" + ("b" * 64) + "' WHERE version=1"]))
        stor["neg_committed_vec_zeros"] = _val(pp=_mut_pub_rec("zeros", 1, lambda r: r.__setitem__("committed_value", [0.0, 0.0, 0.0, 0.0])))
        stor["neg_vec_shape_99"] = _val(pp=_mut_pub_rec("shape99", 1, lambda r: r.__setitem__("shape", [99])))
        stor["neg_vec_dtype_float32"] = _val(pp=_mut_pub_rec("dt32", 1, lambda r: r.__setitem__("dtype", "float32")))
        stor["neg_prev_rev_17"] = _val(pp=_mut_pub_rec("prev17", 1, lambda r: r.__setitem__("prev_rev", 17)))
        stor["neg_res_alloc_j_99"] = _val(lp=_mut(led_p, "aj99", ["UPDATE reservations SET alloc_j=99 WHERE decision_id='p1'"]))
        stor["neg_wrong_store_id"] = _val(sp=_mut(stg_p, "badstid", ["UPDATE store_meta SET value='st-WRONG' WHERE key='store_id'"]))
        stor["neg_proposal_wrong_session"] = _val(sp=_mut(stg_p, "propsess", ["UPDATE proposals SET session_id='BAD' WHERE prop_id='p0'"]))
        stor["neg_proposal_target_zeros"] = _val(sp=_mut(stg_p, "proptgt", ["UPDATE proposals SET target_json='[0.0, 0.0, 0.0, 0.0]' WHERE prop_id='p0'"]))
        stor["neg_proposal_base_rev_17"] = _val(sp=_mut(stg_p, "propbrev", ["UPDATE proposals SET expected_base_rev=17 WHERE prop_id='p0'"]))
        stor["neg_proposal_alpha_j_99"] = _val(sp=_mut(stg_p, "propaj", ["UPDATE proposals SET alpha_j=0.99 WHERE prop_id='p0'"]))
        stor["neg_res_per_test_alpha_99"] = _val(lp=_mut(led_p, "respta", ["UPDATE reservations SET per_test_alpha=0.99 WHERE decision_id='p0'"]))
        stor["neg_res_split_k_99"] = _val(lp=_mut(led_p, "resspk", ["UPDATE reservations SET split_k=99 WHERE decision_id='p0'"]))
        stor["neg_pub_doc_id_bad"] = _val(pp=_mut(pub_p, "pubdid", ["UPDATE publications SET doc_id='f99' WHERE version=1"]))
        stor["neg_proposal_xq_zeros"] = _val(sp=_mut(stg_p, "pxq", ["UPDATE proposals SET x_q_json='[0.0, 0.0, 0.0, 0.0]' WHERE prop_id='p0'"]))
        stor["neg_proposal_mbase_bad"] = _val(sp=_mut(stg_p, "pmb", ["UPDATE proposals SET m_base_json='[9.0, 0.0, 0.0, 0.0]' WHERE prop_id='p0'"]))
        stor["neg_proposal_stage_sizes_empty"] = _val(sp=_mut(stg_p, "pss", ["UPDATE proposals SET stage_sizes_json='[]' WHERE prop_id='p0'"]))
        stor["neg_proposal_stage_weights_empty"] = _val(sp=_mut(stg_p, "psw", ["UPDATE proposals SET stage_weights_json='[]' WHERE prop_id='p0'"]))
        stor["neg_proposal_rep_99"] = _val(sp=_mut(stg_p, "prep", ["UPDATE proposals SET rep=99 WHERE prop_id='p0'"]))

    # Fixture 2: Repeated-fact interleaved positive test with INDEPENDENT pre-write policy_hash!
    with tempfile.TemporaryDirectory() as td2:
        root2 = Path(td2)
        a2, ids2, X2, Y2, *_ = _setup_store(root2, "r253rep", "st-rep", origin=0.0, n_facts=8)
        seq = [
            ("r0", 0, 0, 1, 0.20 * z0),
            ("r1", 1, 0, 1, 0.30 * z0),
            ("r2", 0, 1, 2, 0.30 * z0),
        ]
        cum_state: Dict[int, np.ndarray] = {}
        rep_reqs: Dict[str, Dict[str, Any]] = {}
        rep_op_shas: Dict[str, str] = {}
        rep_ph: Dict[str, str] = {}
        rep_ckpt_shas: Dict[str, str] = {}
        rep_charges: Dict[str, float] = {}
        for j, (op, fid, prev_r, next_r, delta_v) in enumerate(seq):
            m_base_v = cum_state.get(fid, zeros).copy()
            cum_v = m_base_v + delta_v
            cum_state[fid] = cum_v
            rep_reqs[op] = {
                "fact_id": fid, "prev_rev": prev_r, "target_rev": next_r,
                "q_vec": z0, "m_base_vec": m_base_v, "delta_vec": delta_v, "cum_target_vec": cum_v,
            }
            rep_op_shas[op] = _derive_op_sha(FROZEN_SESSION, op, fid, next_r, prev_r, z0, delta_v)
            # INDEPENDENT pre-write policy_hash derivation BEFORE calling worker!
            rep_ph[op] = _derive_policy_hash_prewrite(
                FROZEN_SESSION, op, fid, prev_r, next_r, z0, m_base_v, cum_v, X2, Y2, ids2,
            )
            rep_charges[op] = FROZEN_ALPHA / float((j + 1) * (j + 2))
            rr = w241.unified_staged_worker_v241(*a2, FROZEN_SESSION, op, fid, next_r, prev_r, z0, delta_v, X2, Y2, ids2, ckpt_version=j + 1)
            assert rr["ok"] is True
            rep_ckpt_shas[op] = _sha256_file(Path(a2[3]))
        rep_pos = _validate_storage_v252(
            Path(a2[0]), Path(a2[1]), Path(a2[2]), Path(a2[3]),
            "st-rep", FROZEN_SESSION, [x[0] for x in seq], rep_reqs,
            rep_charges, rep_op_shas, rep_ckpt_shas, rep_ph,
        )

    m_rej = sum(1 for v in meta_negs.values() if not v["ok"])
    s_keys = [k for k in stor if k.startswith("neg_")]
    s_rej = sum(1 for k in s_keys if not stor[k]["ok"])
    all_ok = bool(meta_pos["ok"] and stor["positive"]["ok"] and rep_pos["ok"] and m_rej == len(meta_negs) and s_rej == len(s_keys) and (m_rej + s_rej) == 49)

    payload: Dict[str, Any] = {
        "round": "253_part7_independent_49controls",
        "commit": _git_head(),
        "review_commit": "2844ff1",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "independent_prewrite_policy_hash": True,
        "meta_controls_rejected": f"{m_rej}/{len(meta_negs)}",
        "storage_controls_rejected": f"{s_rej}/{len(s_keys)}",
        "total_controls_rejected": f"{m_rej + s_rej}/49",
        "positive": stor["positive"],
        "repeated_fact_positive": rep_pos,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R253p7 ok={all_ok} prewrite_ph=True total={m_rej + s_rej}/49 rep_pos={rep_pos['ok']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
