#!/usr/bin/env python3
"""
research_round252_phaseA_49controls.py — Round 252 Phase A (#1–#3)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Consolidated 49-control strict validation regression suite closing ALL 5
  newly reproduced findings from independent Windows review e295e82:
    - 12 metadata type controls (`True`, `1.0`, `-1`, `"1"` x 3 fields)
    - 32 previous storage controls (R244–R251)
    -  5 NEW review e295e82 proposal-field controls:
         1. Zeroed `proposals.x_q_json` query vector
         2. Incorrect `proposals.m_base_json` base-memory vector
         3. Empty `proposals.stage_sizes_json` (`"[]"`)
         4. Empty `proposals.stage_weights_json` (`"[]"`)
         5. `proposals.rep` changed from `2` to `99`
  Also includes the repeated-fact interleaved positive test (`rep_pos=True`)
  and strict SQLite `typeof(rep) == 'integer'` check.

Writes runs_v3/research_round252_phaseA_49controls/results.json and MANIFEST.sha256.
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
from round210_worker import _canonical_sha

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round252_phaseA_49controls"

FROZEN_STORE = "st-r252"
FROZEN_SESSION = "S"
FROZEN_ALPHA = 0.05
FROZEN_OPS = ["p0", "p1"]
FROZEN_CHARGES = {op: FROZEN_ALPHA / float((j + 1) * (j + 2)) for j, op in enumerate(FROZEN_OPS)}
FROZEN_STAGE_SIZES = [8, 16, 32]
FROZEN_STAGE_WEIGHTS = [1.0 / 9.0, 2.0 / 9.0, 6.0 / 9.0]
FROZEN_REP = 2
HEX_CHARS = set("0123456789abcdef")
REQUIRED_RECEIPT_KEYS = frozenset({"op_sha", "ckpt_version", "ckpt_sha256"})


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


def _is_hex64(v: Any) -> bool:
    return type(v) is str and len(v) == 64 and all(ch in HEX_CHARS for ch in v)


def _derive_op_sha(
    session_id: str,
    prop_id: str,
    fact_id: int,
    target_rev: int,
    base_rev: int,
    q_vec: np.ndarray,
    delta_vec: np.ndarray,
) -> str:
    return _canonical_sha({
        "session_id": str(session_id),
        "prop_id": str(prop_id),
        "fact_id": int(fact_id),
        "target_rev": int(target_rev),
        "base_rev": int(base_rev),
        "q_vec": [round(float(x), 12) for x in np.asarray(q_vec, dtype=np.float64).ravel().tolist()],
        "t_vec": [round(float(x), 12) for x in np.asarray(delta_vec, dtype=np.float64).ravel().tolist()],
    })


def _validate_response_v252(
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


def _check_vec_json(raw: Any, exp_vec: np.ndarray, label: str, ps: str, reasons: List[str]) -> None:
    try:
        arr_raw = json.loads(raw)
        if not isinstance(arr_raw, list) or any(type(x) not in (int, float) or not math.isfinite(float(x)) for x in arr_raw):
            reasons.append(f"{label}_invalid:{ps}")
            return
        arr = np.asarray(arr_raw, dtype=np.float64)
        exp_a = np.asarray(exp_vec, dtype=np.float64)
        if arr.shape != exp_a.shape or not np.allclose(arr, exp_a, rtol=0.0, atol=1e-12):
            reasons.append(f"{label}_mismatch:{ps}")
    except Exception:
        reasons.append(f"{label}_invalid_json:{ps}")


def _validate_storage_v252(
    led_p: Path,
    stg_p: Path,
    pub_p: Path,
    ck_p: Path,
    exp_store_id: str,
    exp_session: str,
    exp_ops: List[str],
    exp_requests: Dict[str, Dict[str, Any]],
    exp_charges: Dict[str, float],
    exp_op_shas: Dict[str, str],
    exp_ckpt_shas: Dict[str, str],
    exp_payload_hashes: Dict[str, str],
    alpha_total: float = FROZEN_ALPHA,
    exp_split_k: int = 1,
    exp_stage_sizes: List[int] = FROZEN_STAGE_SIZES,
    exp_stage_weights: List[float] = FROZEN_STAGE_WEIGHTS,
    exp_rep: int = FROZEN_REP,
) -> Dict[str, Any]:
    reasons: List[str] = []
    actual_sha = _sha256_file(ck_p)

    # 1. led.db.reservations
    lc = sqlite3.connect(str(led_p))
    try:
        res_rows = lc.execute(
            "SELECT session_id, decision_id, alloc_j, typeof(alloc_j), "
            "split_k, typeof(split_k), family_alpha, per_test_alpha, payload_hash "
            "FROM reservations ORDER BY rowid ASC"
        ).fetchall()
    finally:
        lc.close()

    res_ids: List[str] = []
    res_hash: Dict[str, str] = {}
    alloc_js: List[int] = []
    tot_obs = 0.0
    for sid, did, alloc_j, aj_t, split_k, sk_t, amt, pta, ph in res_rows:
        ds = str(did)
        res_ids.append(ds)
        res_hash[ds] = str(ph)
        if type(sid) is not str or sid != exp_session:
            reasons.append(f"wrong_session:{ds}")
        if aj_t != "integer" or not _is_strict_nonneg_int(alloc_j) or alloc_j < 1:
            reasons.append(f"invalid_alloc_j:{ds}:{aj_t}:{alloc_j}")
        else:
            alloc_js.append(alloc_j)
        if sk_t != "integer" or not _is_strict_nonneg_int(split_k) or split_k != exp_split_k:
            reasons.append(f"invalid_split_k:{ds}:{sk_t}:{split_k}")
        if not _is_finite_nonneg_num(amt):
            reasons.append(f"nonfinite_or_nonnumeric_charge:{ds}:{type(amt).__name__}")
            continue
        if not _is_finite_nonneg_num(pta):
            reasons.append(f"nonfinite_per_test_alpha:{ds}:{type(pta).__name__}")
        elif abs(float(pta) - float(amt) / float(exp_split_k)) > 1e-12:
            reasons.append(f"per_test_alpha_mismatch:{ds}:{pta}")
        tot_obs += float(amt)
        if ds not in exp_charges:
            reasons.append(f"unexpected_reservation:{ds}")
        elif abs(float(amt) - float(exp_charges[ds])) > 1e-12:
            reasons.append(f"charge_amount_mismatch:{ds}")
        if aj_t == "integer" and _is_strict_nonneg_int(alloc_j) and alloc_j >= 1:
            exp_aj_charge = alpha_total / float(alloc_j * (alloc_j + 1))
            if abs(float(amt) - exp_aj_charge) > 1e-12:
                reasons.append(f"charge_alloc_j_mismatch:{ds}:aj={alloc_j}")
        if ds in exp_payload_hashes and str(ph) != exp_payload_hashes[ds]:
            reasons.append(f"payload_hash_mismatch:res_vs_exp:{ds}")

    if alloc_js != list(range(1, len(exp_ops) + 1)):
        reasons.append(f"alloc_j_sequence_mismatch:{alloc_js}")
    if sorted(res_ids) != sorted(exp_ops):
        reasons.append("reservation_set_mismatch")
    if abs(tot_obs - sum(exp_charges[o] for o in exp_ops)) > 1e-12:
        reasons.append("total_charge_mismatch")

    # 2. stg.db store_id + complete proposal fields (incl. x_q, m_base, stage_sizes, stage_weights, rep!)
    sc = sqlite3.connect(str(stg_p))
    try:
        sm = w241._read_store_meta_rw(sc)
        prop_rows = sc.execute(
            "SELECT prop_id, session_id, policy_hash, fact_id, expected_base_rev, typeof(expected_base_rev), "
            "target_rev, typeof(target_rev), x_q_json, m_base_json, target_json, alpha_j, "
            "stage_sizes_json, stage_weights_json, rep, typeof(rep), status "
            "FROM proposals ORDER BY rowid ASC"
        ).fetchall()
        n_int = int(sc.execute("SELECT COUNT(*) FROM pending_ckpt_intents").fetchone()[0])
    finally:
        sc.close()

    if sm.get("store_id") != exp_store_id:
        reasons.append(f"store_id_mismatch:{sm.get('store_id')}!={exp_store_id}")

    prop_map: Dict[str, Dict[str, Any]] = {}
    for (
        pid, psid, ph, fid, ebrev, ebrev_t, trev, trev_t,
        xq_json, mb_json, tjson, alpha_j, ss_json, sw_json, rep, rep_t, st,
    ) in prop_rows:
        ps = str(pid)
        prop_map[ps] = {"policy_hash": str(ph), "fact_id": fid, "target_rev": trev, "status": str(st)}
        if type(psid) is not str or psid != exp_session:
            reasons.append(f"proposal_session_mismatch:{ps}:{psid}")
        if str(st) != "committed":
            reasons.append(f"proposal_not_committed:{ps}")
        if ps in res_hash and res_hash[ps] != str(ph):
            reasons.append(f"payload_hash_mismatch:res_vs_prop:{ps}")
        if ps in exp_payload_hashes and str(ph) != exp_payload_hashes[ps]:
            reasons.append(f"payload_hash_mismatch:prop_vs_exp:{ps}")
        if not _is_finite_nonneg_num(alpha_j):
            reasons.append(f"proposal_alpha_j_invalid:{ps}:{type(alpha_j).__name__}")
        elif ps in exp_charges and abs(float(alpha_j) - float(exp_charges[ps])) > 1e-12:
            reasons.append(f"proposal_alpha_j_mismatch:{ps}:{alpha_j}")
        if ebrev_t != "integer" or not _is_strict_nonneg_int(ebrev):
            reasons.append(f"proposal_base_rev_type:{ps}:{ebrev_t}")
        if trev_t != "integer" or not _is_strict_nonneg_int(trev):
            reasons.append(f"proposal_target_rev_type:{ps}:{trev_t}")
        # #3 Stage sizes, stage weights, and rep validation!
        try:
            ss = json.loads(ss_json)
            if not isinstance(ss, list) or not ss or any(not _is_strict_nonneg_int(x) or x < 1 for x in ss) or ss != exp_stage_sizes:
                reasons.append(f"proposal_stage_sizes_mismatch:{ps}:{ss}")
        except Exception:
            reasons.append(f"proposal_stage_sizes_invalid:{ps}")
        try:
            sw = json.loads(sw_json)
            if (
                not isinstance(sw, list)
                or len(sw) != len(exp_stage_weights)
                or any(not _is_finite_nonneg_num(x) for x in sw)
                or not np.allclose(np.asarray(sw, dtype=np.float64), np.asarray(exp_stage_weights, dtype=np.float64), rtol=0.0, atol=1e-12)
            ):
                reasons.append(f"proposal_stage_weights_mismatch:{ps}")
        except Exception:
            reasons.append(f"proposal_stage_weights_invalid:{ps}")
        if rep_t != "integer" or not _is_strict_nonneg_int(rep) or rep != exp_rep:
            reasons.append(f"proposal_rep_mismatch:{ps}:{rep_t}:{rep}")

        if ps in exp_requests:
            req = exp_requests[ps]
            if ebrev != int(req["prev_rev"]):
                reasons.append(f"proposal_base_rev_mismatch:{ps}:{ebrev}!={req['prev_rev']}")
            if trev != int(req["target_rev"]):
                reasons.append(f"proposal_target_rev_mismatch:{ps}:{trev}!={req['target_rev']}")
            # #2 Query vector, base-memory vector & cumulative target vector binding!
            _check_vec_json(xq_json, req["q_vec"], "proposal_xq", ps, reasons)
            _check_vec_json(mb_json, req["m_base_vec"], "proposal_mbase", ps, reasons)
            _check_vec_json(tjson, req["cum_target_vec"], "proposal_target", ps, reasons)

    if sorted(prop_map.keys()) != sorted(exp_ops):
        reasons.append("proposal_set_mismatch")

    ver_s = sm.get("ckpt_version")
    ver_i = int(ver_s) if (type(ver_s) is str and ver_s.isdigit()) else -1
    if ver_i != len(exp_ops):
        reasons.append("ckpt_version_mismatch")
    if str(sm.get("ckpt_sha256", "")) != actual_sha:
        reasons.append("ckpt_sha256_mismatch")

    # 3. pub.db.publications
    pc = sqlite3.connect(str(pub_p))
    try:
        jrows = pc.execute(
            "SELECT session_id, version, typeof(version), idempotency_key, doc_id, "
            "fid, typeof(fid), vid, typeof(vid), payload_hash, record_json "
            "FROM publications ORDER BY rowid ASC"
        ).fetchall()
    finally:
        pc.close()

    j_vers: List[int] = []
    j_ops: List[str] = []
    j_ver_by_op: Dict[str, int] = {}
    fact_rev_state: Dict[int, int] = {}
    prev_ev_hash = "GENESIS"
    for sid_j, raw_ver, ver_t, op_j, doc_id_j, fid_j, fid_t, vid_j, vid_t, ph_j, rec_json in jrows:
        os_j = str(op_j)
        if type(sid_j) is not str or sid_j != exp_session:
            reasons.append(f"journal_session_mismatch:{os_j}:{sid_j}")
        if ver_t != "integer" or not _is_strict_nonneg_int(raw_ver) or raw_ver < 1:
            reasons.append(f"invalid_journal_version_type:{os_j}:{ver_t}:{type(raw_ver).__name__}")
            continue
        if fid_t != "integer" or not _is_strict_nonneg_int(fid_j):
            reasons.append(f"invalid_journal_fid_type:{os_j}:{fid_t}:{type(fid_j).__name__}")
        if vid_t != "integer" or not _is_strict_nonneg_int(vid_j):
            reasons.append(f"invalid_journal_vid_type:{os_j}:{vid_t}:{type(vid_j).__name__}")
        if type(doc_id_j) is not str or doc_id_j != f"f{fid_j}":
            reasons.append(f"journal_doc_id_mismatch:{os_j}:{doc_id_j}!=f{fid_j}")

        j_vers.append(raw_ver)
        j_ops.append(os_j)
        j_ver_by_op[os_j] = raw_ver

        if os_j in exp_payload_hashes and str(ph_j) != exp_payload_hashes[os_j]:
            reasons.append(f"payload_hash_mismatch:pub_vs_exp:{os_j}")
        if os_j in res_hash and res_hash[os_j] != str(ph_j):
            reasons.append(f"payload_hash_mismatch:res_vs_pub:{os_j}")
        if os_j in prop_map:
            pm = prop_map[os_j]
            if pm["policy_hash"] != str(ph_j):
                reasons.append(f"payload_hash_mismatch:prop_vs_pub:{os_j}")
            if fid_j != pm["fact_id"]:
                reasons.append(f"journal_fact_id_mismatch:{os_j}:{fid_j}!={pm['fact_id']}")
            if vid_j != pm["target_rev"]:
                reasons.append(f"journal_rev_mismatch:{os_j}:{vid_j}!={pm['target_rev']}")

        try:
            rec = json.loads(rec_json)
            if not isinstance(rec, dict):
                raise ValueError("record_not_dict")
            for k in ("fact_id", "prev_rev", "next_rev", "ver"):
                if not _is_strict_nonneg_int(rec.get(k)):
                    reasons.append(f"journal_record_invalid_int:{os_j}:{k}")
            if rec.get("session_id") != exp_session or rec.get("prop_id") != os_j:
                reasons.append(f"journal_record_provenance_mismatch:{os_j}")
            if rec.get("fact_id") != fid_j or rec.get("next_rev") != vid_j or rec.get("ver") != raw_ver:
                reasons.append(f"journal_record_json_mismatch:{os_j}")
            if rec.get("payload_hash") != str(ph_j):
                reasons.append(f"journal_record_payload_hash_mismatch:{os_j}")
            if rec.get("prev_event_hash") != prev_ev_hash:
                reasons.append(f"journal_event_chain_break:{os_j}")
            if rec.get("dtype") != "float64":
                reasons.append(f"journal_record_invalid_dtype:{os_j}:{rec.get('dtype')}")
            r_shape = rec.get("shape")
            if not isinstance(r_shape, list) or not r_shape or any(not _is_strict_nonneg_int(d) or d < 1 for d in r_shape):
                reasons.append(f"journal_record_invalid_shape:{os_j}:{r_shape}")

            cval = rec.get("committed_value")
            if not isinstance(cval, list) or any(type(x) not in (int, float) or not math.isfinite(float(x)) for x in cval):
                reasons.append(f"journal_committed_value_invalid:{os_j}")
                cval_arr = None
            else:
                cval_arr = np.asarray(cval, dtype=np.float64)
                if isinstance(r_shape, list) and all(_is_strict_nonneg_int(d) and d >= 1 for d in r_shape):
                    if list(cval_arr.shape) != r_shape:
                        reasons.append(f"journal_committed_value_shape_mismatch:{os_j}")
                cval_sha = hashlib.sha256(cval_arr.tobytes()).hexdigest()
                if rec.get("value_sha256") != cval_sha:
                    reasons.append(f"journal_committed_value_sha_mismatch:{os_j}")

            exp_prev_rev = fact_rev_state.get(int(fid_j), 0) if _is_strict_nonneg_int(fid_j) else -1
            if rec.get("prev_rev") != exp_prev_rev:
                reasons.append(f"journal_prev_rev_mismatch:{os_j}:{rec.get('prev_rev')}!={exp_prev_rev}")
            if _is_strict_nonneg_int(fid_j) and _is_strict_nonneg_int(vid_j):
                if vid_j != exp_prev_rev + 1:
                    reasons.append(f"journal_next_rev_mismatch:{os_j}:{vid_j}!={exp_prev_rev + 1}")
                fact_rev_state[int(fid_j)] = int(vid_j)

            if os_j in exp_requests:
                req = exp_requests[os_j]
                val_arr = np.asarray(req["cum_target_vec"], dtype=np.float64)
                if r_shape != [int(x) for x in val_arr.shape]:
                    reasons.append(f"journal_expected_shape_mismatch:{os_j}:{r_shape}")
                if cval_arr is None or cval_arr.shape != val_arr.shape or not np.allclose(cval_arr, val_arr, rtol=0.0, atol=1e-12):
                    reasons.append(f"journal_committed_value_mismatch:{os_j}")
                exp_val_sha = hashlib.sha256(val_arr.tobytes()).hexdigest()
                if rec.get("value_sha256") != exp_val_sha:
                    reasons.append(f"journal_value_sha_mismatch:{os_j}")
                ev_body = {
                    "prop_id": os_j,
                    "session_id": exp_session,
                    "fact_id": int(req["fact_id"]),
                    "prev_rev": int(req["prev_rev"]),
                    "next_rev": int(req["target_rev"]),
                    "ver": int(raw_ver),
                    "payload_hash": exp_payload_hashes[os_j],
                    "dtype": "float64",
                    "shape": [int(x) for x in val_arr.shape],
                    "value_sha256": exp_val_sha,
                    "prev_event_hash": prev_ev_hash,
                }
                exp_ev_hash = hashlib.sha256(json.dumps(ev_body, sort_keys=True).encode()).hexdigest()
                if rec.get("event_hash") != exp_ev_hash:
                    reasons.append(f"journal_event_hash_mismatch:{os_j}")
                prev_ev_hash = str(rec.get("event_hash", ""))
            else:
                prev_ev_hash = str(rec.get("event_hash", ""))
        except Exception:
            reasons.append(f"journal_record_json_invalid:{os_j}")

    if j_vers != list(range(1, len(exp_ops) + 1)):
        reasons.append("journal_versions_mismatch")
    if j_ops != exp_ops:
        reasons.append("journal_ops_mismatch")

    # 4. Receipt ledgers
    try:
        la = json.loads(sm.get("op_ledger_json", ""))
        lb = json.loads(sm.get("op_receipt_ledger_json", ""))
        pend_d = json.loads(sm.get("pending_op_digests_json", ""))
    except Exception:
        reasons.append("receipt_ledger_invalid_json")
        return {"ok": False, "reasons": reasons}

    if not isinstance(la, dict) or not isinstance(lb, dict) or not isinstance(pend_d, dict):
        reasons.append("receipt_ledger_not_dict")
        return {"ok": False, "reasons": reasons}
    if la != lb:
        reasons.append("receipt_ledger_divergence")
    if sorted(la.keys()) != sorted(exp_ops):
        reasons.append("op_ledger_keys_mismatch")
    if sorted(lb.keys()) != sorted(exp_ops):
        reasons.append("receipt_ledger_keys_mismatch")

    for lname, ledger in (("op_ledger", la), ("op_receipt_ledger", lb)):
        for op in exp_ops:
            if op not in ledger:
                reasons.append(f"{lname}_missing_entry:{op}")
                continue
            ent = ledger[op]
            if not isinstance(ent, dict):
                reasons.append(f"{lname}_non_dict_entry:{op}:{type(ent).__name__}")
                continue
            if set(ent.keys()) != REQUIRED_RECEIPT_KEYS:
                reasons.append(f"{lname}_incomplete_keys:{op}:{sorted(ent.keys())}")
                continue
            rver = ent["ckpt_version"]
            if not _is_strict_nonneg_int(rver) or (op in j_ver_by_op and rver != j_ver_by_op[op]):
                reasons.append(f"{lname}_gen_mismatch:{op}:{rver}")
            if not _is_hex64(ent["op_sha"]) or (op in exp_op_shas and ent["op_sha"] != exp_op_shas[op]):
                reasons.append(f"{lname}_op_sha_mismatch:{op}")
            rsha = ent["ckpt_sha256"]
            if not _is_hex64(rsha) or (op in exp_ckpt_shas and rsha != exp_ckpt_shas[op]):
                reasons.append(f"{lname}_ckpt_sha_mismatch:{op}")
            if op == exp_ops[-1] and rsha != actual_sha:
                reasons.append(f"{lname}_terminal_ckpt_sha_mismatch:{op}")

    if len(pend_d) != 0 or n_int != 0:
        reasons.append("pending_state_nonzero")

    return {"ok": len(reasons) == 0, "reasons": reasons}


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

    # 37 storage controls (32 prev + 5 NEW review e295e82)
    stor: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids, X, Y, *_ = _setup_store(root, "r252", FROZEN_STORE, origin=0.0, n_facts=8)
        led_p, stg_p, pub_p, ck_p = Path(a[0]), Path(a[1]), Path(a[2]), Path(a[3])

        exp_requests: Dict[str, Dict[str, Any]] = {}
        exp_op_shas: Dict[str, str] = {}
        exp_ckpt_shas: Dict[str, str] = {}
        for i, op in enumerate(FROZEN_OPS):
            delta_vec = (0.2 + 0.1 * i) * z0
            exp_requests[op] = {
                "fact_id": i, "target_rev": 1, "prev_rev": 0,
                "q_vec": z0, "m_base_vec": zeros, "delta_vec": delta_vec, "cum_target_vec": delta_vec.copy(),
            }
            exp_op_shas[op] = _derive_op_sha(FROZEN_SESSION, op, i, 1, 0, z0, delta_vec)
            r = w241.unified_staged_worker_v241(*a, FROZEN_SESSION, op, i, 1, 0, z0, delta_vec, X, Y, ids, ckpt_version=i + 1)
            assert r["ok"] is True
            exp_ckpt_shas[op] = _sha256_file(ck_p)

        sc0 = sqlite3.connect(str(stg_p))
        try:
            exp_payload_hashes = {
                str(pid): str(ph)
                for pid, ph in sc0.execute("SELECT prop_id, policy_hash FROM proposals").fetchall()
            }
        finally:
            sc0.close()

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
                assert c.execute("SELECT typeof(version) FROM publications WHERE idempotency_key='p0'").fetchone()[0] == "real"
                c.commit()
            finally:
                c.close()
            return dst

        # Previous 32 storage controls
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

        # 5 NEW review e295e82 controls!
        stor["neg_proposal_xq_zeros"] = _val(sp=_mut(stg_p, "pxq", ["UPDATE proposals SET x_q_json='[0.0, 0.0, 0.0, 0.0]' WHERE prop_id='p0'"]))
        stor["neg_proposal_mbase_bad"] = _val(sp=_mut(stg_p, "pmb", ["UPDATE proposals SET m_base_json='[9.0, 0.0, 0.0, 0.0]' WHERE prop_id='p0'"]))
        stor["neg_proposal_stage_sizes_empty"] = _val(sp=_mut(stg_p, "pss", ["UPDATE proposals SET stage_sizes_json='[]' WHERE prop_id='p0'"]))
        stor["neg_proposal_stage_weights_empty"] = _val(sp=_mut(stg_p, "psw", ["UPDATE proposals SET stage_weights_json='[]' WHERE prop_id='p0'"]))
        stor["neg_proposal_rep_99"] = _val(sp=_mut(stg_p, "prep", ["UPDATE proposals SET rep=99 WHERE prop_id='p0'"]))

    # Interleaved repeated-fact positive test
    with tempfile.TemporaryDirectory() as td2:
        root2 = Path(td2)
        a2, ids2, X2, Y2, *_ = _setup_store(root2, "r252rep", "st-rep", origin=0.0, n_facts=8)
        seq = [
            ("r0", 0, 0, 1, 0.20 * z0),
            ("r1", 1, 0, 1, 0.30 * z0),
            ("r2", 0, 1, 2, 0.30 * z0),
        ]
        cum_state: Dict[int, np.ndarray] = {}
        rep_reqs: Dict[str, Dict[str, Any]] = {}
        rep_op_shas: Dict[str, str] = {}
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
            rep_charges[op] = FROZEN_ALPHA / float((j + 1) * (j + 2))
            rr = w241.unified_staged_worker_v241(*a2, FROZEN_SESSION, op, fid, next_r, prev_r, z0, delta_v, X2, Y2, ids2, ckpt_version=j + 1)
            assert rr["ok"] is True
            rep_ckpt_shas[op] = _sha256_file(Path(a2[3]))
        sc2 = sqlite3.connect(str(a2[1]))
        try:
            rep_ph = {str(p): str(h) for p, h in sc2.execute("SELECT prop_id, policy_hash FROM proposals").fetchall()}
        finally:
            sc2.close()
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
        "round": "252_phaseA_49controls",
        "commit": _git_head(),
        "review_commit": "e295e82",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "meta_controls_rejected": f"{m_rej}/{len(meta_negs)}",
        "storage_controls_rejected": f"{s_rej}/{len(s_keys)}",
        "total_controls_rejected": f"{m_rej + s_rej}/49",
        "repeated_fact_positive": rep_pos,
        "meta_positive": meta_pos,
        "meta_negatives": meta_negs,
        "storage": stor,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R252 PhaseA ok={all_ok} total={m_rej + s_rej}/49 (meta={m_rej}/{len(meta_negs)}, storage={s_rej}/{len(s_keys)}, rep_pos={rep_pos['ok']})")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
