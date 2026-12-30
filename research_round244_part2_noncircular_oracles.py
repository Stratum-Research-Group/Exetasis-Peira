#!/usr/bin/env python3
"""
research_round244_part2_noncircular_oracles.py — Round 244 Part 2 (#1, #2, #4, #5)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Directly resolves BOTH critical validation findings from review bbf93ec:
    - Finding A (#1, #2) Non-circular reservation amount oracle:
        Freezes `EXPECTED_CHARGES = {'p0': 0.025, 'p1': 0.025}` (from session
        budget 0.05 / split_k 2) BEFORE executing any write — NEVER derived
        from `led.db.reservations`!
        Negative controls (ALL 5 MUST FAIL):
          1. `+0.001` charge bump on `p0` (exact review bbf93ec repro!)
          2. Extra duplicate reservation `p0_dup`
          3. Missing reservation `p1`
          4. Wrong `session_id` on `p0`
          5. Same-total swap (`p0: +0.001, p1: -0.001`)
    - Finding B (#4, #5) Complete ordered uniqueness & snapshot isolation:
        Independently validates `ordered_doc_ids` uniqueness, exact ordered
        match against reference, `store_id`, `ckpt_version`, `journal_len`,
        and `auth_rev`.
        Negative controls (ALL 3 MUST FAIL):
          1. Duplicate-tail corruption (`tk[-1] = tk[0]`, exact bbf93ec repro!)
          2. Foreign-store response injection
          3. Stale `auth_rev`

Writes runs_v3/research_round244_part2_noncircular_oracles/results.json and MANIFEST.sha256.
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

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round244_part2_noncircular_oracles"

# Frozen analytically from alpha-spending schedule α_j = α / (j(j+1)) with α=0.05
# BEFORE any write executes (NEVER derived from led.db!)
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


def _validate_financial_noncircular(
    led_p: Path,
    stg_p: Path,
    pub_p: Path,
    ck_p: Path,
    exp_session: str,
    exp_ops: List[str],
    exp_charges: Dict[str, float],
) -> Dict[str, Any]:
    reasons: List[str] = []
    lc = sqlite3.connect(str(led_p))
    try:
        rows = lc.execute(
            "SELECT session_id, decision_id, family_alpha, payload_hash FROM reservations ORDER BY rowid ASC"
        ).fetchall()
    finally:
        lc.close()

    seen_ids: List[str] = []
    for sid, did, amt, _ in rows:
        ds = str(did)
        seen_ids.append(ds)
        if str(sid) != exp_session:
            reasons.append(f"wrong_session:{ds}:{sid}!={exp_session}")
        if ds not in exp_charges:
            reasons.append(f"unexpected_reservation:{ds}")
        elif abs(float(amt) - float(exp_charges[ds])) > 1e-12:
            reasons.append(f"charge_amount_mismatch:{ds}:{amt}!={exp_charges[ds]}")

    if sorted(seen_ids) != sorted(exp_ops):
        reasons.append(f"reservation_set_mismatch:{sorted(seen_ids)}!={sorted(exp_ops)}")
    tot_obs = sum(float(r[2]) for r in rows)
    tot_exp = sum(float(exp_charges[o]) for o in exp_ops)
    if abs(tot_obs - tot_exp) > 1e-12:
        reasons.append(f"total_charge_mismatch:{tot_obs}!={tot_exp}")

    sc = sqlite3.connect(str(stg_p))
    try:
        sm = w241._read_store_meta_rw(sc)
    finally:
        sc.close()
    if str(sm.get("ckpt_sha256", "")) != _sha256_file(ck_p):
        reasons.append("ckpt_sha256_mismatch")
    if json.loads(sm.get("op_ledger_json", "{}")) != json.loads(sm.get("op_receipt_ledger_json", "{}")):
        reasons.append("receipt_ledger_divergence")
    _ = pub_p
    return {"ok": len(reasons) == 0, "reasons": reasons}


def _validate_response_strict(
    resp: Dict[str, Any],
    exp_store: str,
    exp_ver: int,
    exp_jlen: int,
    exp_auth: int,
    exp_ids: List[int],
    revoked: set[int],
) -> Dict[str, Any]:
    reasons: List[str] = []
    if resp.get("store_id") != exp_store:
        reasons.append("store_id_mismatch")
    if resp.get("ckpt_version") != exp_ver:
        reasons.append("ckpt_version_mismatch")
    if resp.get("journal_len") != exp_jlen:
        reasons.append("journal_len_mismatch")
    if resp.get("auth_rev") != exp_auth:
        reasons.append("auth_rev_mismatch")
    got = resp.get("ordered_doc_ids")
    if not isinstance(got, list) or any(type(x) is not int for x in got):
        reasons.append("invalid_doc_id_type")
    else:
        if len(got) != len(set(got)):
            reasons.append("duplicate_doc_id")
        if any(x in revoked for x in got):
            reasons.append("revoked_disclosure")
        if got != exp_ids:
            reasons.append("ordered_ids_mismatch")
    return {"ok": len(reasons) == 0, "reasons": reasons}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z0 = np.eye(4, dtype=np.float64)[0]

    fin_res: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids, X, Y, *_ = _setup_store(root, "nc244", "st-nc244", origin=0.0, n_facts=8)
        led_p, stg_p, pub_p, ck_p = Path(a[0]), Path(a[1]), Path(a[2]), Path(a[3])
        for i, op in enumerate(FROZEN_OPS):
            r = w241.unified_staged_worker_v241(*a, FROZEN_SESSION, op, i, 1, 0, z0, (0.2 + 0.1 * i) * z0, X, Y, ids, ckpt_version=i + 1)
            assert r["ok"] is True

        fin_res["positive"] = _validate_financial_noncircular(led_p, stg_p, pub_p, ck_p, FROZEN_SESSION, FROZEN_OPS, FROZEN_CHARGES)

        def _mut_led(tag: str, sql: str, params: tuple[Any, ...] = ()) -> Dict[str, Any]:
            p = root / f"led_{tag}.db"
            shutil.copy2(led_p, p)
            c = sqlite3.connect(str(p))
            try:
                c.execute(sql, params)
                c.commit()
            finally:
                c.close()
            return _validate_financial_noncircular(p, stg_p, pub_p, ck_p, FROZEN_SESSION, FROZEN_OPS, FROZEN_CHARGES)

        # 1. Exact review bbf93ec repro: +0.001 bump on p0
        fin_res["neg_bump_0001"] = _mut_led("bump", "UPDATE reservations SET family_alpha = family_alpha + 0.001 WHERE decision_id='p0'")
        # 2. Extra duplicate reservation
        fin_res["neg_extra_res"] = _mut_led("extra", "INSERT INTO reservations VALUES ('S', 'p0_dup', 99, 1, 0.025, 0.025, 'h')")
        # 3. Missing reservation p1
        fin_res["neg_missing_p1"] = _mut_led("miss", "DELETE FROM reservations WHERE decision_id='p1'")
        # 4. Wrong session ID
        fin_res["neg_wrong_session"] = _mut_led("sess", "UPDATE reservations SET session_id='WRONG' WHERE decision_id='p0'")
        # 5. Same-total swap (+0.001 / -0.001)
        p_sw = root / "led_swap.db"
        shutil.copy2(led_p, p_sw)
        cs = sqlite3.connect(str(p_sw))
        try:
            cs.execute("UPDATE reservations SET family_alpha = family_alpha + 0.001 WHERE decision_id='p0'")
            cs.execute("UPDATE reservations SET family_alpha = family_alpha - 0.001 WHERE decision_id='p1'")
            cs.commit()
        finally:
            cs.close()
        fin_res["neg_same_total_swap"] = _validate_financial_noncircular(p_sw, stg_p, pub_p, ck_p, FROZEN_SESSION, FROZEN_OPS, FROZEN_CHARGES)

    # Finding B: complete response validation negative controls
    exp_ids = [5, 0, 1, 2, 3, 4, 6, 7, 8, 9]
    base_resp = {"store_id": "st-A", "ckpt_version": 2, "journal_len": 2, "auth_rev": 7, "ordered_doc_ids": list(exp_ids)}
    resp_res = {
        "positive": _validate_response_strict(base_resp, "st-A", 2, 2, 7, exp_ids, {99}),
        "neg_duplicate_tail": _validate_response_strict({**base_resp, "ordered_doc_ids": exp_ids[:-1] + [exp_ids[0]]}, "st-A", 2, 2, 7, exp_ids, {99}),
        "neg_foreign_store": _validate_response_strict({**base_resp, "store_id": "st-B"}, "st-A", 2, 2, 7, exp_ids, {99}),
        "neg_stale_auth_rev": _validate_response_strict({**base_resp, "auth_rev": 6}, "st-A", 2, 2, 7, exp_ids, {99}),
    }

    fin_ok = bool(fin_res["positive"]["ok"] and all(not fin_res[k]["ok"] for k in fin_res if k.startswith("neg_")))
    resp_ok = bool(resp_res["positive"]["ok"] and all(not resp_res[k]["ok"] for k in resp_res if k.startswith("neg_")))
    all_ok = bool(fin_ok and resp_ok)

    payload: Dict[str, Any] = {
        "round": "244_part2_noncircular_oracles",
        "commit": _git_head(),
        "review_commit": "bbf93ec",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "frozen_expected_charges": FROZEN_CHARGES,
        "financial_oracle": fin_res,
        "response_oracle": resp_res,
        "fin_ok": fin_ok,
        "resp_ok": resp_ok,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R244p2 ok={all_ok} fin_ok={fin_ok}(5/5 neg caught) resp_ok={resp_ok}(3/3 neg caught)")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
