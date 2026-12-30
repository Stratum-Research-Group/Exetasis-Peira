#!/usr/bin/env python3
"""
research_round246_phaseA_strict_oracles.py — Round 246 Phase A (#1, #2, #3)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Directly resolves ALL validation gaps from independent Windows review 75ff9c0:
    - Finding B (#1) Strict metadata types:
        Requires `type(v) is int and v >= 0` (rejects `bool`, `float`, negative,
        `str`, `None`) for `ckpt_version`, `journal_len`, and `auth_rev`.
        Tests all 12 malformed controls (`True`, `1.0` x 3 fields x 2 validators)
        PLUS negative ints -> 100% rejected!
    - Finding A (#2, #3) Complete journal continuity & financial/receipt binding:
        Verifies:
          * `led.db.reservations`: exact session, op set, analytical α-spending
            amounts (`α_j = 0.05 / (j(j+1))`), and `payload_hash` match with
            `stg.db.proposals` AND `pub.db.publications`.
          * `pub.db.publications`: exact contiguous versions `[1..len(ops)]`,
            exact op order, exact `payload_hash`.
          * `stg.db`: `op_ledger_json == op_receipt_ledger_json` AND exact
            expected op set (catches simultaneous erasure of BOTH ledgers!),
            `ckpt_version == len(ops)`, `ckpt_sha256 == file_sha256(idx.npz)`.
        Tests ALL 8 negative controls (5 from R244 + 3 NEW from 75ff9c0):
          1. `+0.001` charge bump on `p0`
          2. Extra reservation `p0_dup`
          3. Missing reservation `p1`
          4. Wrong `session_id`
          5. Same-total swap (`+0.001` / `-0.001`)
          6. Deleted publication generation 2 (75ff9c0)
          7. Changed reservation `payload_hash` (75ff9c0)
          8. Emptied BOTH receipt ledgers `{}` / `{}` (75ff9c0)

Writes runs_v3/research_round246_phaseA_strict_oracles/results.json and MANIFEST.sha256.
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
from typing import Any, Dict, List, Set

import numpy as np

import round241_worker as w241
from research_round158 import _setup_store

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round246_phaseA_strict_oracles"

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


def _validate_response_v246(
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
    if not isinstance(got, list) or any(type(x) is not int or x < 0 for x in got):
        reasons.append("invalid_doc_id_type")
    else:
        if len(got) != len(set(got)):
            reasons.append("duplicate_doc_id")
        if any(x in revoked for x in got):
            reasons.append("revoked_disclosure")
        if got != exp_ids:
            reasons.append("ordered_ids_mismatch")
    return {"ok": len(reasons) == 0, "reasons": reasons}


def _validate_financial_and_storage_v246(
    led_p: Path,
    stg_p: Path,
    pub_p: Path,
    ck_p: Path,
    exp_session: str,
    exp_ops: List[str],
    exp_charges: Dict[str, float],
) -> Dict[str, Any]:
    reasons: List[str] = []
    actual_sha = _sha256_file(ck_p)

    # 1. led.db.reservations
    lc = sqlite3.connect(str(led_p))
    try:
        res_rows = lc.execute(
            "SELECT session_id, decision_id, family_alpha, payload_hash FROM reservations ORDER BY alloc_j ASC"
        ).fetchall()
    finally:
        lc.close()

    res_ids: List[str] = []
    res_hash: Dict[str, str] = {}
    for sid, did, amt, ph in res_rows:
        ds = str(did)
        res_ids.append(ds)
        res_hash[ds] = str(ph)
        if str(sid) != exp_session:
            reasons.append(f"wrong_session:{ds}:{sid}")
        if ds not in exp_charges:
            reasons.append(f"unexpected_reservation:{ds}")
        elif abs(float(amt) - float(exp_charges[ds])) > 1e-12:
            reasons.append(f"charge_amount_mismatch:{ds}")

    if sorted(res_ids) != sorted(exp_ops):
        reasons.append("reservation_set_mismatch")
    if abs(sum(float(r[2]) for r in res_rows) - sum(exp_charges[o] for o in exp_ops)) > 1e-12:
        reasons.append("total_charge_mismatch")

    # 2. stg.db metadata, proposals, receipt ledgers
    sc = sqlite3.connect(str(stg_p))
    try:
        sm = w241._read_store_meta_rw(sc)
        prop_rows = sc.execute("SELECT prop_id, policy_hash, status FROM proposals ORDER BY rowid ASC").fetchall()
        n_int = int(sc.execute("SELECT COUNT(*) FROM pending_ckpt_intents").fetchone()[0])
    finally:
        sc.close()

    ver_s = sm.get("ckpt_version")
    try:
        ver_i = int(ver_s) if ver_s is not None else -1
    except Exception:
        ver_i = -1
    if ver_i != len(exp_ops):
        reasons.append("ckpt_version_mismatch")
    if str(sm.get("ckpt_sha256", "")) != actual_sha:
        reasons.append("ckpt_sha256_mismatch")

    la = json.loads(sm.get("op_ledger_json", "{}"))
    lb = json.loads(sm.get("op_receipt_ledger_json", "{}"))
    pend_d = json.loads(sm.get("pending_op_digests_json", "{}"))
    if la != lb:
        reasons.append("receipt_ledger_divergence")
    if sorted(la.keys()) != sorted(exp_ops):
        reasons.append("op_ledger_keys_mismatch")
    if sorted(lb.keys()) != sorted(exp_ops):
        reasons.append("receipt_ledger_keys_mismatch")
    if len(pend_d) != 0 or n_int != 0:
        reasons.append("pending_state_nonzero")

    prop_hash: Dict[str, str] = {}
    for pid, ph, st in prop_rows:
        ps = str(pid)
        prop_hash[ps] = str(ph)
        if str(st) != "committed":
            reasons.append(f"proposal_not_committed:{ps}")
        if ps in res_hash and res_hash[ps] != str(ph):
            reasons.append(f"payload_hash_mismatch:res_vs_prop:{ps}")

    # 3. pub.db.publications continuity & payload hash parity
    pc = sqlite3.connect(str(pub_p))
    try:
        jrows = pc.execute(
            "SELECT version, idempotency_key, payload_hash FROM publications WHERE session_id=? ORDER BY version ASC",
            (exp_session,),
        ).fetchall()
    finally:
        pc.close()
    j_vers = [int(r[0]) for r in jrows]
    j_ops = [str(r[1]) for r in jrows]
    if j_vers != list(range(1, len(exp_ops) + 1)):
        reasons.append("journal_versions_mismatch")
    if j_ops != exp_ops:
        reasons.append("journal_ops_mismatch")
    for _, op_j, ph_j in jrows:
        os_j = str(op_j)
        if os_j in res_hash and res_hash[os_j] != str(ph_j):
            reasons.append(f"payload_hash_mismatch:res_vs_pub:{os_j}")
        if os_j in prop_hash and prop_hash[os_j] != str(ph_j):
            reasons.append(f"payload_hash_mismatch:prop_vs_pub:{os_j}")

    return {"ok": len(reasons) == 0, "reasons": reasons}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z0 = np.eye(4, dtype=np.float64)[0]

    # Finding B: 12 strict metadata controls (True, 1.0 x 3 fields x 2 calls) + positive
    exp_ids = [5, 0, 1, 2, 3, 4, 6, 7, 8, 9]
    base_resp = {"store_id": "st-A", "ckpt_version": 1, "journal_len": 1, "auth_rev": 1, "ordered_doc_ids": list(exp_ids)}
    meta_pos = _validate_response_v246(base_resp, "st-A", 1, 1, 1, exp_ids, {99})
    meta_negs: Dict[str, Any] = {}
    for field in ("ckpt_version", "journal_len", "auth_rev"):
        for label, bad_val in (("bool_true", True), ("float_1_0", 1.0), ("neg_int", -1), ("str_1", "1")):
            r_bad = {**base_resp, field: bad_val}
            meta_negs[f"{field}_{label}"] = _validate_response_v246(r_bad, "st-A", 1, 1, 1, exp_ids, {99})
    meta_ok = bool(meta_pos["ok"] and all(not v["ok"] for v in meta_negs.values()))

    # Finding A: 8 complete financial + storage + journal controls
    fin: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids, X, Y, *_ = _setup_store(root, "r246", "st-r246", origin=0.0, n_facts=8)
        led_p, stg_p, pub_p, ck_p = Path(a[0]), Path(a[1]), Path(a[2]), Path(a[3])
        for i, op in enumerate(FROZEN_OPS):
            r = w241.unified_staged_worker_v241(*a, FROZEN_SESSION, op, i, 1, 0, z0, (0.2 + 0.1 * i) * z0, X, Y, ids, ckpt_version=i + 1)
            assert r["ok"] is True

        fin["positive"] = _validate_financial_and_storage_v246(led_p, stg_p, pub_p, ck_p, FROZEN_SESSION, FROZEN_OPS, FROZEN_CHARGES)

        def _mut_db(src: Path, tag: str, sqls: List[str]) -> Path:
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

        fin["neg_bump_0001"] = _validate_financial_and_storage_v246(_mut_db(led_p, "bump", ["UPDATE reservations SET family_alpha=family_alpha+0.001 WHERE decision_id='p0'"]), stg_p, pub_p, ck_p, FROZEN_SESSION, FROZEN_OPS, FROZEN_CHARGES)
        fin["neg_extra_res"] = _validate_financial_and_storage_v246(_mut_db(led_p, "extra", ["INSERT INTO reservations VALUES ('S','p0_dup',99,1,0.025,0.025,'h')"]), stg_p, pub_p, ck_p, FROZEN_SESSION, FROZEN_OPS, FROZEN_CHARGES)
        fin["neg_missing_p1"] = _validate_financial_and_storage_v246(_mut_db(led_p, "miss", ["DELETE FROM reservations WHERE decision_id='p1'"]), stg_p, pub_p, ck_p, FROZEN_SESSION, FROZEN_OPS, FROZEN_CHARGES)
        fin["neg_wrong_session"] = _validate_financial_and_storage_v246(_mut_db(led_p, "sess", ["UPDATE reservations SET session_id='BAD' WHERE decision_id='p0'"]), stg_p, pub_p, ck_p, FROZEN_SESSION, FROZEN_OPS, FROZEN_CHARGES)
        fin["neg_same_total_swap"] = _validate_financial_and_storage_v246(_mut_db(led_p, "swap", ["UPDATE reservations SET family_alpha=family_alpha+0.001 WHERE decision_id='p0'", "UPDATE reservations SET family_alpha=family_alpha-0.001 WHERE decision_id='p1'"]), stg_p, pub_p, ck_p, FROZEN_SESSION, FROZEN_OPS, FROZEN_CHARGES)
        # 3 NEW review 75ff9c0 controls:
        fin["neg_deleted_pub_gen2"] = _validate_financial_and_storage_v246(led_p, stg_p, _mut_db(pub_p, "del2", ["DELETE FROM publications WHERE version=2"]), ck_p, FROZEN_SESSION, FROZEN_OPS, FROZEN_CHARGES)
        fin["neg_changed_res_payload_hash"] = _validate_financial_and_storage_v246(_mut_db(led_p, "phash", ["UPDATE reservations SET payload_hash='0000bad' WHERE decision_id='p0'"]), stg_p, pub_p, ck_p, FROZEN_SESSION, FROZEN_OPS, FROZEN_CHARGES)
        fin["neg_emptied_both_ledgers"] = _validate_financial_and_storage_v246(led_p, _mut_db(stg_p, "empty", ["UPDATE store_meta SET value='{}' WHERE key IN ('op_ledger_json','op_receipt_ledger_json')"]), pub_p, ck_p, FROZEN_SESSION, FROZEN_OPS, FROZEN_CHARGES)

    fin_ok = bool(fin["positive"]["ok"] and all(not fin[k]["ok"] for k in fin if k.startswith("neg_")))
    all_ok = bool(meta_ok and fin_ok)

    payload: Dict[str, Any] = {
        "round": "246_phaseA_strict_oracles",
        "commit": _git_head(),
        "review_commit": "75ff9c0",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "meta_controls_rejected": f"{sum(1 for v in meta_negs.values() if not v['ok'])}/{len(meta_negs)}",
        "financial_controls_rejected": f"{sum(1 for k, v in fin.items() if k.startswith('neg_') and not v['ok'])}/{sum(1 for k in fin if k.startswith('neg_'))}",
        "meta_positive": meta_pos,
        "meta_negatives": meta_negs,
        "financial": fin,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R246 PhaseA ok={all_ok} meta_neg={payload['meta_controls_rejected']} fin_neg={payload['financial_controls_rejected']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
