"""Torch-free tests for Stage 3 CLI instrument (exetasis_cli.py)."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import exetasis_cli as cli
import generator_probe as gp
from build_invariant_ledger import SCHEMA_FIELDS, SRC_LEDGER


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

    def test_refuses_historical_ledger_overwrite(self) -> None:
        with self.assertRaises(ValueError):
            cli._append_ledger(SRC_LEDGER, [], commit="deadbeef")


if __name__ == "__main__":
    unittest.main()
