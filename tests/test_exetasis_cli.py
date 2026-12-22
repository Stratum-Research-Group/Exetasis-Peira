"""Torch-free tests for Stage 3 CLI instrument (exetasis_cli.py)."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

import exetasis_cli as cli
import generator_probe as gp
from build_invariant_ledger import OUT_LEDGER, SCHEMA_FIELDS, SRC_LEDGER


class TestExetasisCLI(unittest.TestCase):
    def test_builtin_dt_sweep_and_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            jpath = Path(td) / "report.json"
            lpath = Path(td) / "out_ledger.csv"
            rc = cli.main([
                "--builtin", "indefinite_hamiltonian_d12",
                "--dt-sweep", "1e-3,1e-2,1e-1",
                "--no-cuda",
                "--json-out", str(jpath),
                "--append-ledger", str(lpath),
            ])
            self.assertEqual(rc, 0)
            rep = json.loads(jpath.read_text())
            self.assertEqual(rep["n_points"], 3)
            self.assertEqual(rep["points"][0]["invariants"]["symmetry_class"], "indefinite_hamiltonian")

            with open(lpath, "r", newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 3 * 8)
            self.assertEqual(list(rows[0].keys()), SCHEMA_FIELDS)

    def test_matrix_npy_input(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "custom_defective.npy"
            np.save(mpath, gp.make_defective_jordan(12))
            rc = cli.main(["--matrix", str(mpath), "--dt", "0.01", "--no-cuda"])
            self.assertEqual(rc, 0)

    def test_append_deduplicates_identical_runs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lpath = Path(td) / "dedupe.csv"
            argv = ["--builtin", "J_so12", "--dt", "0.01", "--no-cuda", "--append-ledger", str(lpath)]
            self.assertEqual(cli.main(argv), 0)
            self.assertEqual(cli.main(argv), 0)
            with open(lpath, "r", newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 8)  # 8 unique rows, NOT 16

    def test_append_supersedes_on_new_threshold_or_commit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lpath = Path(td) / "supersede.csv"
            self.assertEqual(cli.main(["--builtin", "J_so12", "--dt", "0.01", "--cond-warn", "1e12", "--no-cuda", "--append-ledger", str(lpath)]), 0)
            self.assertEqual(cli.main(["--builtin", "J_so12", "--dt", "0.01", "--cond-warn", "0.5", "--no-cuda", "--append-ledger", str(lpath)]), 0)
            with open(lpath, "r", newline="", encoding="utf-8") as fh:
                rows = [r for r in csv.DictReader(fh) if r["gate"] == "G_cond_guard"]
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["is_current"], "false")
            self.assertEqual(rows[1]["is_current"], "true")
            self.assertEqual(rows[1]["supersedes_artifact_sha256"], rows[0]["artifact_sha256"])
            self.assertNotEqual(rows[0]["threshold"], rows[1]["threshold"])

    def test_commit_captured_from_non_git_cwd(self) -> None:
        old_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as td:
            try:
                os.chdir(td)
                lpath = Path(td) / "cwd_test.csv"
                self.assertEqual(cli.main(["--builtin", "J_so12", "--dt", "0.01", "--no-cuda", "--append-ledger", str(lpath)]), 0)
            finally:
                os.chdir(old_cwd)
            with open(lpath, "r", newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            r0 = rows[0]
            self.assertEqual(len(r0["commit"]), 40)
            art_p = Path(r0["artifact"])
            self.assertTrue(art_p.is_file(), f"artifact missing on disk: {art_p}")
            self.assertEqual(hashlib.sha256(art_p.read_bytes()).hexdigest(), r0["artifact_sha256"])
            self.assertEqual(len(r0["script_sha256"]), 64)
            self.assertEqual(len(r0["provenance_sha256"]), 64)
            self.assertEqual(len(r0["settings_sha256"]), 64)
            self.assertIn("exetasis_cli.py", r0["command"])

    def test_pole_distance_printed_in_scientific_notation(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["--builtin", "J_so12", "--dt", "4e4", "--no-cuda"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertNotIn("0.0000", out)
        self.assertIn("1.000e-04", out)
        self.assertIn("WARN", out)

    def test_refuses_historical_ledger_and_sidecar_overwrite(self) -> None:
        with self.assertRaises(ValueError):
            cli._append_ledger(SRC_LEDGER, [], commit="deadbeef")
        with self.assertRaises(ValueError):
            cli._append_ledger(OUT_LEDGER, [], commit="deadbeef")


if __name__ == "__main__":
    unittest.main()
