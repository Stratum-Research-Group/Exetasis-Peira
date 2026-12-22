#!/usr/bin/env python3
"""
exetasis_cli.py — Stage 3 thin CLI instrument for Exetasis-Peira.

Given any generator matrix (via --builtin or --matrix .npy/.npz/.csv) and
either a single --dt or a --dt-sweep / --dt-logspace, runs the Stage 2 probe
battery, prints the invariant header + gate/boundary table, and optionally
writes JSON output or appends strict schema-v1 rows to an invariant-keyed
ledger CSV.

Write-path guarantees:
  - Commit captured via `git -C <REPO_ROOT> rev-parse HEAD` (independent of cwd).
  - Every appended row carries `artifact`, `artifact_sha256`, and `threshold`.
  - Row identity `(invariant_key_sha256, gate, control, seed_set, commit, threshold)`
    is deduplicated idempotently on append; different commits/thresholds sharing
    `(invariant_key_sha256, gate, control, seed_set)` supersede prior rows via
    `is_current=false` and `supersedes_artifact_sha256`.
  - Refuses to modify `runs_v3/ledger.csv` OR `runs_v3/ledger_invariants.csv`.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

import generator_probe as gp
from build_invariant_ledger import OUT_LEDGER, REPO_ROOT, SCHEMA_FIELDS, SRC_LEDGER, _numpy_blas_stamp


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:  # noqa: BLE001
        return ""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_matrix(path_str: str) -> np.ndarray:
    p = Path(path_str)
    if not p.is_file():
        raise FileNotFoundError(f"Matrix file not found: {p}")
    suf = p.suffix.lower()
    if suf == ".npy":
        return np.load(p)
    if suf == ".npz":
        z = np.load(p)
        if "omega" in z.files:
            return z["omega"]
        return z[z.files[0]]
    if suf in (".csv", ".txt"):
        return np.loadtxt(p, delimiter="," if suf == ".csv" else None)
    raise ValueError(f"Unsupported matrix format '{suf}'; use .npy, .npz, .csv, or .txt")


load_matrix = _load_matrix  # public alias for exetasis_view


def _parse_dt_list(args: argparse.Namespace) -> List[float]:
    if args.dt_sweep:
        return [float(x.strip()) for x in args.dt_sweep.split(",") if x.strip()]
    if args.dt_logspace:
        lo_s, hi_s, n_s = [x.strip() for x in args.dt_logspace.split(",")]
        return [float(x) for x in np.logspace(np.log10(float(lo_s)), np.log10(float(hi_s)), int(n_s))]
    return [float(args.dt)]


def _row_identity(r: Dict[str, str]) -> tuple:
    return (
        r.get("invariant_key_sha256", ""),
        r.get("gate", ""),
        r.get("control", ""),
        r.get("seed_set", ""),
        r.get("commit", ""),
        r.get("threshold", ""),
    )


def _row_group(r: Dict[str, str]) -> tuple:
    return (
        r.get("invariant_key_sha256", ""),
        r.get("gate", ""),
        r.get("control", ""),
        r.get("seed_set", ""),
    )


def _append_ledger(
    csv_path: Path,
    new_rows: List[Dict[str, str]],
    commit: str,
    artifact: str = "",
    artifact_sha256: str = "",
) -> int:
    resolved = csv_path.resolve()
    if resolved == SRC_LEDGER.resolve():
        raise ValueError(f"Refusing to modify historical v3 notebook: {SRC_LEDGER}")
    if resolved == OUT_LEDGER.resolve():
        raise ValueError(f"Refusing to append directly into generated sidecar: {OUT_LEDGER}")

    existing: List[Dict[str, str]] = []
    if csv_path.is_file() and csv_path.stat().st_size > 0:
        with open(csv_path, "r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                padded = {k: row.get(k, "") for k in SCHEMA_FIELDS}
                existing.append(padded)

    seen_ids = {_row_identity(r) for r in existing if r.get("invariant_key_sha256")}
    latest_by_group: Dict[tuple, int] = {}
    for i, r in enumerate(existing):
        if r.get("invariant_key_sha256"):
            latest_by_group[_row_group(r)] = i

    added = 0
    for r in new_rows:
        out = {k: r.get(k, "") for k in SCHEMA_FIELDS}
        out["commit"] = commit
        if artifact:
            out["artifact"] = artifact
        if artifact_sha256:
            out["artifact_sha256"] = artifact_sha256
        out["is_current"] = "true"
        out["supersedes_artifact_sha256"] = ""

        if out["invariant_key_sha256"]:
            ident = _row_identity(out)
            if ident in seen_ids:
                # Idempotent: exact same identity already recorded
                continue
            grp = _row_group(out)
            if grp in latest_by_group:
                prev_i = latest_by_group[grp]
                existing[prev_i]["is_current"] = "false"
                out["supersedes_artifact_sha256"] = existing[prev_i]["artifact_sha256"]
            latest_by_group[grp] = len(existing)
            seen_ids.add(ident)

        existing.append(out)
        added += 1

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=SCHEMA_FIELDS)
        w.writeheader()
        w.writerows(existing)
    return added


def _print_table(results: List[Dict[str, Any]]) -> None:
    r0 = results[0]
    inv0 = r0["invariants"]
    print(f"generator_id   : {r0['generator_id']}")
    print(f"dim / complex  : {inv0['dim']} / {inv0['is_complex']}")
    print(f"symmetry_class : {inv0['symmetry_class']}")
    print(f"spectrum_class : {inv0['spectrum_class']}")
    print(f"cond_omega     : {inv0['cond_omega']:.3e} | cond_eigvecs={inv0['cond_eigvecs']:.3e} | defective={inv0['is_defective']}")
    print(f"key(first dt)  : {r0['invariant_key_sha256'][:16]}... (basis-dependent)")
    print()
    gate_names = ["G_def", "G_sym", "G_orth", "G_symp", "G_pole_guard", "G_cond_guard", "G_neg_flipped_dt", "G_cuda_parity"]
    header = f"{'dt':>10} {'cond_lhs':>10} {'d(-1)':>10} | " + " ".join(f"{g[:7]:>7}" for g in gate_names)
    print(header)
    print("-" * len(header))
    for r in results:
        inv = r["invariants"]
        cells = []
        for g in gate_names:
            oc = r["gates"][g]["outcome"]
            short = {"NOT_APPLICABLE": "N/A", "SKIPPED": "SKIP"}.get(oc, oc)
            cells.append(f"{short:>7}")
        print(f"{r['dt']:>10.4g} {inv['cond_lhs']:>10.3e} {inv['min_dist_to_minus_one']:>10.3e} | " + " ".join(cells))


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Exetasis-Peira arbitrary-generator Cayley instrument.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--builtin", choices=sorted(gp.BUILTIN_GENERATORS.keys()), help="Built-in generator name.")
    src.add_argument("--matrix", help="Path to square matrix (.npy, .npz, .csv, .txt).")
    parser.add_argument("--generator-id", default=None, help="Human-readable label (default: builtin name or file stem).")
    parser.add_argument("--dim", type=int, default=12, help="Dimension for --builtin generators (default: 12).")
    dt_grp = parser.add_mutually_exclusive_group()
    dt_grp.add_argument("--dt", type=float, default=0.01, help="Single step size (default: 0.01).")
    dt_grp.add_argument("--dt-sweep", help="Comma-separated dt values, e.g. 1e-3,1e-2,1e-1.")
    dt_grp.add_argument("--dt-logspace", help="Log-spaced dt sweep: lo,hi,count (e.g. 1e-3,1.0,6).")
    parser.add_argument("--steps", type=int, default=100, help="Nominal step count recorded in ledger rows.")
    parser.add_argument("--cond-warn", type=float, default=1e12, help="cond_lhs usability warning threshold (default: 1e12).")
    parser.add_argument("--no-cuda", action="store_true", help="Disable CUDA parity check (CPU numpy only).")
    parser.add_argument("--json-out", help="Write full structured JSON report to this path.")
    parser.add_argument("--append-ledger", help="Append schema-v1 rows to this CSV (refuses runs_v3/ledger.csv and ledger_invariants.csv).")
    args = parser.parse_args(argv)

    if args.builtin:
        omega = gp.BUILTIN_GENERATORS[args.builtin](args.dim)
        gen_id = args.generator_id or args.builtin
    else:
        omega = _load_matrix(args.matrix)
        gen_id = args.generator_id or Path(args.matrix).stem

    dts = _parse_dt_list(args)
    commit = _git_head()
    results = [
        gp.probe_generator(
            omega, dt=d, generator_id=gen_id, steps_N=args.steps,
            use_cuda=(not args.no_cuda), cond_warn_threshold=args.cond_warn,
        )
        for d in dts
    ]

    _print_table(results)

    payload = {
        "generator_id": gen_id,
        "commit": commit,
        "n_points": len(results),
        "points": [{k: v for k, v in r.items() if k != "ledger_rows"} for r in results],
    }
    payload_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    payload_sha = _sha256_bytes(payload_bytes)

    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    cmd_str = " ".join(["exetasis_cli.py", *raw_argv])
    script_sha = _sha256_bytes(Path(__file__).resolve().read_bytes())
    prov_path = REPO_ROOT / "clutch" / "PROVENANCE.json"
    prov_sha = _sha256_bytes(prov_path.read_bytes()) if prov_path.is_file() else ""
    settings_obj = {
        "generator_id": gen_id,
        "dt_list": dts,
        "steps": args.steps,
        "cond_warn": args.cond_warn,
        "no_cuda": args.no_cuda,
        "dim": args.dim if args.builtin else int(omega.shape[0]),
    }
    settings_sha = _sha256_bytes(json.dumps(settings_obj, sort_keys=True, separators=(",", ":")).encode("utf-8"))

    artifact_label = ""
    if args.json_out:
        out_p = Path(args.json_out).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(payload_bytes)
        artifact_label = str(out_p)
        print(f"\nWrote JSON report: {out_p} (sha256={payload_sha[:16]}...)")
    elif args.append_ledger:
        # Always persist a real on-disk artifact beside the ledger so artifact & sha256 resolve
        art_dir = Path(args.append_ledger).resolve().parent / "artifacts"
        art_dir.mkdir(parents=True, exist_ok=True)
        out_p = art_dir / f"{gen_id}_{payload_sha[:12]}.json"
        if not out_p.exists():
            out_p.write_bytes(payload_bytes)
        artifact_label = str(out_p)

    if args.append_ledger:
        blas_stamp = _numpy_blas_stamp()
        all_rows = []
        for r in results:
            for row in r["ledger_rows"]:
                enriched = dict(row)
                enriched["script_sha256"] = script_sha
                enriched["provenance_sha256"] = prov_sha
                enriched["command"] = cmd_str
                enriched["settings_sha256"] = settings_sha
                enriched["numpy_blas"] = blas_stamp
                all_rows.append(enriched)
        added = _append_ledger(
            Path(args.append_ledger),
            all_rows,
            commit=commit,
            artifact=artifact_label,
            artifact_sha256=payload_sha,
        )
        print(f"Appended {added}/{len(all_rows)} new schema-v1 rows to: {args.append_ledger}")

    has_fail = any(
        g["outcome"] == "FAIL"
        for r in results
        for g in r["gates"].values()
    )
    return 1 if has_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
