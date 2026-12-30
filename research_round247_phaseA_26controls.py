#!/usr/bin/env python3
"""
research_round247_phaseA_26controls.py — Round 247 Phase A (#1–#7)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Consolidated 26-control strict validation regression suite closing ALL 6
  newly reproduced findings from independent Windows review 0f7c539:
    - 12 metadata type controls (`True`, `1.0`, `-1`, `"1"` x 3 fields)
    -  8 previous financial/storage controls (`+0.001` bump, extra res,
         missing `p1`, wrong session, same-total swap, deleted pub gen 2,
         changed res `payload_hash`, emptied both receipt ledgers)
    -  6 NEW review 0f7c539 storage controls:
         1. Deleted proposal `p1`
         2. Both receipt copies changed to `ckpt_version = 99`
         3. Both receipt copies changed `op_sha` digest
         4. Publication `fid` changed to `99`
         5. Journal generation changed from `2` to `2.5` (float!)
         6. Reservation `family_alpha` changed to textual `'NaN'`
  TOTAL: 26/26 negative controls rejected + positive control accepted!

Writes runs_v3/research_round247_phaseA_26controls/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np

import round241_worker as w241
from research_round158 import _setup_store

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round247_phaseA_26controls"

FROZEN_SESSION = "S"
FROZEN_ALPHA = 0.05
FROZEN_OPS = ["p0", "p1"]
FROZEN_CHARGES = {op: FROZEN_ALPHA / float((j + 1) * (j + 2)) for j, op in enumerate(FROZEN_OPS)}


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _is_strict_nonneg_int(v: Any) -> bool:
    return type(v) is int and v >= 0


def _is_finite_nonneg_num(v: Any) -> bool:
    return (type(v) is int or type(v) is float) and math.isfinite(float(v)) and float(v) >= 0.0


def _validate_response_v247(
    resp: Dict[str, Any],
    exp_store: str,
    exp_ver: int,
    exp_jlen: int,
    exp_auth: int,
    exp_ids: List[int],
    revoked: Set[int],
) -> Dict[str, Any]:
    reasons: List[str] = []
    if resp.get("store_id") != exp_store:
        reasons.append("store_id_mismatch")
    for field, exp_val in (("ckpt_version", exp_ver), ("journal_len", exp_jlen), ("auth_rev", exp_auth)):
        got_v = resp.get(field)
        if not _is_strict_nonneg_int(got_v):
            reasons.append(f"invalid_type:{field}:{type(got_v).__name__}")
        elif got_v != exp_val:
            reasons.append(f"{field}_mismatch")
    got = resp.get("ordered_doc_ids")
    if not isinstance(got, list) or any(not _is_strict_nonneg_int(x) for x in got):
        reasons.append("invalid_doc_id_type")
    else:
        if len(got) != len(set(got)):
            reasons.append("duplicate_doc_id")
        if any(x in revoked for x in got):
            reasons.append("revoked_disclosure")
        if got != exp_ids:
            reasons.append("ordered_ids_mismatch")
    return {"ok": len(reasons) == 0, "reasons": reasons}


def _validate_storage_v247(
    led_p: Path,
    stg_p: Path,
    pub_p: Path,
    ck_p: Path,
    exp_session: str,
    exp_ops: List[str],
    exp_charges: Dict[str, float],
    exp_op_shas: Dict[str, str],
) -> Dict[str, Any]:
    reasons: List[str] = []
    actual_sha = _sha256_file(ck_p)

    # 1. led.db.reservations (strict finite numeric amounts!)
    lc = sqlite3.connect(str(led_p))
    try:
        res_rows = lc.execute(
            "SELECT session_id, decision_id, family_alpha, payload_hash FROM reservations ORDER BY alloc_j ASC"
        ).fetchall()
    finally:
        lc.close()

    res_ids: List[str] = []
    res_hash: Dict[str, str] = {}
    tot_obs = 0.0
    for sid, did, amt, ph in res_rows:
        ds = str(did)
        res_ids.append(ds)
        res_hash[ds] = str(ph)
        if str(sid) != exp_session:
            reasons.append(f"wrong_session:{ds}")
        if not _is_finite_nonneg_num(amt):
            reasons.append(f"nonfinite_or_nonnumeric_charge:{ds}:{type(amt).__name__}")
            continue
        tot_obs += float(amt)
        if ds not in exp_charges:
            reasons.append(f"unexpected_reservation:{ds}")
        elif abs(float(amt) - float(exp_charges[ds])) > 1e-12:
            reasons.append(f"charge_amount_mismatch:{ds}")

    if sorted(res_ids) != sorted(exp_ops):
        reasons.append("reservation_set_mismatch")
    if abs(tot_obs - sum(exp_charges[o] for o in exp_ops)) > 1e-12:
        reasons.append("total_charge_mismatch")

    # 2. stg.db proposals, metadata, receipt ledgers
    sc = sqlite3.connect(str(stg_p))
    try:
        sm = w241._read_store_meta_rw(sc)
        prop_rows = sc.execute(
            "SELECT prop_id, policy_hash, fact_id, target_rev, status FROM proposals ORDER BY rowid ASC"
        ).fetchall()
        n_int = int(sc.execute("SELECT COUNT(*) FROM pending_ckpt_intents").fetchone()[0])
    finally:
        sc.close()

    prop_map: Dict[str, Dict[str, Any]] = {}
    for pid, ph, fid, trev, st in prop_rows:
        ps = str(pid)
        prop_map[ps] = {"policy_hash": str(ph), "fact_id": fid, "target_rev": trev, "status": str(st)}
        if str(st) != "committed":
            reasons.append(f"proposal_not_committed:{ps}")
        if ps in res_hash and res_hash[ps] != str(ph):
            reasons.append(f"payload_hash_mismatch:res_vs_prop:{ps}")
    # #1 Exact proposal membership!
    if sorted(prop_map.keys()) != sorted(exp_ops):
        reasons.append("proposal_set_mismatch")

    ver_s = sm.get("ckpt_version")
    try:
        ver_i = int(ver_s) if (isinstance(ver_s, str) and ver_s.isdigit()) else -1
    except Exception:
        ver_i = -1
    if ver_i != len(exp_ops):
        reasons.append("ckpt_version_mismatch")
    if str(sm.get("ckpt_sha256", "")) != actual_sha:
        reasons.append("ckpt_sha256_mismatch")

    # 3. pub.db.publications (strict int version BEFORE int() conversion + fact/rev binding!)
    pc = sqlite3.connect(str(pub_p))
    try:
        jrows = pc.execute(
            "SELECT version, idempotency_key, fid, vid, payload_hash, record_json "
            "FROM publications WHERE session_id=? ORDER BY rowid ASC",
            (exp_session,),
        ).fetchall()
    finally:
        pc.close()

    j_vers: List[int] = []
    j_ops: List[str] = []
    j_ver_by_op: Dict[str, int] = {}
    for raw_ver, op_j, fid_j, vid_j, ph_j, rec_json in jrows:
        os_j = str(op_j)
        # #5 Strict integer version type check BEFORE conversion!
        if not _is_strict_nonneg_int(raw_ver) or raw_ver < 1:
            reasons.append(f"invalid_journal_version_type:{os_j}:{type(raw_ver).__name__}")
            continue
        j_vers.append(raw_ver)
        j_ops.append(os_j)
        j_ver_by_op[os_j] = raw_ver
        if os_j in res_hash and res_hash[os_j] != str(ph_j):
            reasons.append(f"payload_hash_mismatch:res_vs_pub:{os_j}")
        # #4 Journal fact & revision binding against proposal & record_json!
        if os_j in prop_map:
            pm = prop_map[os_j]
            if pm["policy_hash"] != str(ph_j):
                reasons.append(f"payload_hash_mismatch:prop_vs_pub:{os_j}")
            if not _is_strict_nonneg_int(fid_j) or fid_j != pm["fact_id"]:
                reasons.append(f"journal_fact_id_mismatch:{os_j}:{fid_j}!={pm['fact_id']}")
            if not _is_strict_nonneg_int(vid_j) or vid_j != pm["target_rev"]:
                reasons.append(f"journal_rev_mismatch:{os_j}:{vid_j}!={pm['target_rev']}")
        try:
            rec = json.loads(rec_json)
            if rec.get("fact_id") != fid_j or rec.get("next_rev") != vid_j or rec.get("ver") != raw_ver:
                reasons.append(f"journal_record_json_mismatch:{os_j}")
        except Exception:
            reasons.append(f"journal_record_json_invalid:{os_j}")

    if j_vers != list(range(1, len(exp_ops) + 1)):
        reasons.append("journal_versions_mismatch")
    if j_ops != exp_ops:
        reasons.append("journal_ops_mismatch")

    # 4. Receipt ledgers (#2 generation ownership + #3 independent op_sha digest!)
    la = json.loads(sm.get("op_ledger_json", "{}"))
    lb = json.loads(sm.get("op_receipt_ledger_json", "{}"))
    pend_d = json.loads(sm.get("pending_op_digests_json", "{}"))
    if la != lb:
        reasons.append("receipt_ledger_divergence")
    if sorted(la.keys()) != sorted(exp_ops):
        reasons.append("op_ledger_keys_mismatch")
    if sorted(lb.keys()) != sorted(exp_ops):
        reasons.append("receipt_ledger_keys_mismatch")
    for op in exp_ops:
        ent = la.get(op)
        if not isinstance(ent, dict):
            continue
        rver = ent.get("ckpt_version")
        if not _is_strict_nonneg_int(rver) or (op in j_ver_by_op and rver != j_ver_by_op[op]):
            reasons.append(f"receipt_gen_mismatch:{op}:{rver}")
        if op in exp_op_shas and str(ent.get("op_sha", "")) != exp_op_shas[op]:
            reasons.append(f"receipt_op_sha_mismatch:{op}")
    if len(pend_d) != 0 or n_int != 0:
        reasons.append("pending_state_nonzero")

    return {"ok": len(reasons) == 0, "reasons": reasons}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z0 = np.eye(4, dtype=np.float64)[0]

    # 12 metadata controls
    exp_ids = [5, 0, 1, 2, 3, 4, 6, 7, 8, 9]
    base_resp = {"store_id": "st-A", "ckpt_version": 1, "journal_len": 1, "auth_rev": 1, "ordered_doc_ids": list(exp_ids)}
    meta_pos = _validate_response_v247(base_resp, "st-A", 1, 1, 1, exp_ids, {99})
    meta_negs: Dict[str, Any] = {}
    for field in ("ckpt_version", "journal_len", "auth_rev"):
        for label, bad_val in (("bool_true", True), ("float_1_0", 1.0), ("neg_int", -1), ("str_1", "1")):
            meta_negs[f"{field}_{label}"] = _validate_response_v247({**base_resp, field: bad_val}, "st-A", 1, 1, 1, exp_ids, {99})

    # 14 storage controls (8 previous + 6 NEW from review 0f7c539)
    stor: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids, X, Y, *_ = _setup_store(root, "r247", "st-r247", origin=0.0, n_facts=8)
        led_p, stg_p, pub_p, ck_p = Path(a[0]), Path(a[1]), Path(a[2]), Path(a[3])
        for i, op in enumerate(FROZEN_OPS):
            r = w241.unified_staged_worker_v241(*a, FROZEN_SESSION, op, i, 1, 0, z0, (0.2 + 0.1 * i) * z0, X, Y, ids, ckpt_version=i + 1)
            assert r["ok"] is True

        # Snapshot original legitimate op_sha digests right after clean creation
        sc0 = sqlite3.connect(str(stg_p))
        try:
            sm0 = w241._read_store_meta_rw(sc0)
        finally:
            sc0.close()
        la0 = json.loads(sm0["op_ledger_json"])
        exp_op_shas = {op: str(la0[op]["op_sha"]) for op in FROZEN_OPS}

        stor["positive"] = _validate_storage_v247(led_p, stg_p, pub_p, ck_p, FROZEN_SESSION, FROZEN_OPS, FROZEN_CHARGES, exp_op_shas)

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

        # Previous 8 controls
        stor["neg_bump_0001"] = _validate_storage_v247(_mut(led_p, "bump", ["UPDATE reservations SET family_alpha=family_alpha+0.001 WHERE decision_id='p0'"]), stg_p, pub_p, ck_p, FROZEN_SESSION, FROZEN_OPS, FROZEN_CHARGES, exp_op_shas)
        stor["neg_extra_res"] = _validate_storage_v247(_mut(led_p, "extra", ["INSERT INTO reservations VALUES ('S','p0_dup',99,1,0.025,0.025,'h')"]), stg_p, pub_p, ck_p, FROZEN_SESSION, FROZEN_OPS, FROZEN_CHARGES, exp_op_shas)
        stor["neg_missing_p1"] = _validate_storage_v247(_mut(led_p, "miss", ["DELETE FROM reservations WHERE decision_id='p1'"]), stg_p, pub_p, ck_p, FROZEN_SESSION, FROZEN_OPS, FROZEN_CHARGES, exp_op_shas)
        stor["neg_wrong_session"] = _validate_storage_v247(_mut(led_p, "sess", ["UPDATE reservations SET session_id='BAD' WHERE decision_id='p0'"]), stg_p, pub_p, ck_p, FROZEN_SESSION, FROZEN_OPS, FROZEN_CHARGES, exp_op_shas)
        stor["neg_same_total_swap"] = _validate_storage_v247(_mut(led_p, "swap", ["UPDATE reservations SET family_alpha=family_alpha+0.001 WHERE decision_id='p0'", "UPDATE reservations SET family_alpha=family_alpha-0.001 WHERE decision_id='p1'"]), stg_p, pub_p, ck_p, FROZEN_SESSION, FROZEN_OPS, FROZEN_CHARGES, exp_op_shas)
        stor["neg_deleted_pub_gen2"] = _validate_storage_v247(led_p, stg_p, _mut(pub_p, "del2", ["DELETE FROM publications WHERE version=2"]), ck_p, FROZEN_SESSION, FROZEN_OPS, FROZEN_CHARGES, exp_op_shas)
        stor["neg_changed_res_payload_hash"] = _validate_storage_v247(_mut(led_p, "phash", ["UPDATE reservations SET payload_hash='0000bad' WHERE decision_id='p0'"]), stg_p, pub_p, ck_p, FROZEN_SESSION, FROZEN_OPS, FROZEN_CHARGES, exp_op_shas)
        stor["neg_emptied_both_ledgers"] = _validate_storage_v247(led_p, _mut(stg_p, "empty", ["UPDATE store_meta SET value='{}' WHERE key IN ('op_ledger_json','op_receipt_ledger_json')"]), pub_p, ck_p, FROZEN_SESSION, FROZEN_OPS, FROZEN_CHARGES, exp_op_shas)

        # 6 NEW review 0f7c539 controls!
        stor["neg_deleted_proposal_p1"] = _validate_storage_v247(led_p, _mut(stg_p, "delprop", ["DELETE FROM proposals WHERE prop_id='p1'"]), pub_p, ck_p, FROZEN_SESSION, FROZEN_OPS, FROZEN_CHARGES, exp_op_shas)
        stor["neg_both_receipts_gen99"] = _validate_storage_v247(led_p, _mut_ledgers("gen99", lambda d: d["p1"].__setitem__("ckpt_version", 99)), pub_p, ck_p, FROZEN_SESSION, FROZEN_OPS, FROZEN_CHARGES, exp_op_shas)
        stor["neg_both_receipts_op_sha"] = _validate_storage_v247(led_p, _mut_ledgers("badsha", lambda d: d["p0"].__setitem__("op_sha", "deadbeef")), pub_p, ck_p, FROZEN_SESSION, FROZEN_OPS, FROZEN_CHARGES, exp_op_shas)
        stor["neg_pub_fid_99"] = _validate_storage_v247(led_p, stg_p, _mut(pub_p, "fid99", ["UPDATE publications SET fid=99 WHERE version=1"]), ck_p, FROZEN_SESSION, FROZEN_OPS, FROZEN_CHARGES, exp_op_shas)
        stor["neg_journal_ver_2_5"] = _validate_storage_v247(led_p, stg_p, _mut(pub_p, "v25", ["UPDATE publications SET version=2.5 WHERE version=2"]), ck_p, FROZEN_SESSION, FROZEN_OPS, FROZEN_CHARGES, exp_op_shas)
        stor["neg_res_text_nan"] = _validate_storage_v247(_mut(led_p, "nan", ["UPDATE reservations SET family_alpha='NaN' WHERE decision_id='p0'"]), stg_p, pub_p, ck_p, FROZEN_SESSION, FROZEN_OPS, FROZEN_CHARGES, exp_op_shas)

    m_rej = sum(1 for v in meta_negs.values() if not v["ok"])
    s_keys = [k for k in stor if k.startswith("neg_")]
    s_rej = sum(1 for k in s_keys if not stor[k]["ok"])
    all_ok = bool(meta_pos["ok"] and stor["positive"]["ok"] and m_rej == len(meta_negs) and s_rej == len(s_keys) and (m_rej + s_rej) == 26)

    payload: Dict[str, Any] = {
        "round": "247_phaseA_26controls",
        "commit": _git_head(),
        "review_commit": "0f7c539",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "meta_controls_rejected": f"{m_rej}/{len(meta_negs)}",
        "storage_controls_rejected": f"{s_rej}/{len(s_keys)}",
        "total_controls_rejected": f"{m_rej + s_rej}/26",
        "meta_positive": meta_pos,
        "meta_negatives": meta_negs,
        "storage": stor,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R247 PhaseA ok={all_ok} total={m_rej + s_rej}/26 (meta={m_rej}/{len(meta_negs)}, storage={s_rej}/{len(s_keys)})")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
