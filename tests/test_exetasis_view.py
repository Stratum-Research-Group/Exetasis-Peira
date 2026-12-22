"""Torch-free tests for exetasis_view.py (spec §9.1-§9.8 + v2 decisions)."""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

import exetasis_view as ev


class TestExetasisView(unittest.TestCase):
    def test_01_demo_retained_distances(self) -> None:
        cloud = ev._load_demo(seed=0)
        _, s3, _ = ev.render_view(cloud, "3d", scale_mode="auto")
        _, s4, _ = ev.render_view(cloud, "4d", scale_mode="auto")
        _, s6, _ = ev.render_view(cloud, "6d", scale_mode="auto")
        r3, r4, r6 = s3["retained_distance"]["r"], s4["retained_distance"]["r"], s6["retained_distance"]["r"]
        self.assertAlmostEqual(r6, 1.0, places=12)
        self.assertAlmostEqual(r3, 0.835068, places=5)
        self.assertAlmostEqual(r4, 0.894955, places=5)
        self.assertLess(r3, r4)
        self.assertLess(r4, r6)

    def test_02_boundary_retained_distances(self) -> None:
        cloud = ev._load_boundary()
        self.assertEqual(cloud.n_read, 100)
        self.assertEqual(len(cloud.axis_names), 6)
        _, s3, _ = ev.render_view(cloud, "3d")
        _, s4, _ = ev.render_view(cloud, "4d")
        _, s6, _ = ev.render_view(cloud, "6d")
        self.assertEqual(len(s6["axes_constant"]), 1)
        self.assertAlmostEqual(s3["retained_distance"]["r"], 0.884760, places=5)
        self.assertAlmostEqual(s4["retained_distance"]["r"], 0.986074, places=5)
        self.assertAlmostEqual(s6["retained_distance"]["r"], 1.0, places=12)

    def test_03_constant_sixth_channel_reported_not_drawn(self) -> None:
        cloud = ev._load_boundary()
        svg6, s6, cap6 = ev.render_view(cloud, "6d")
        self.assertIn("min_dist_to_minus_one", s6["axes_constant"])
        self.assertIsNone(s6["encoding"]["opacity"])
        self.assertIn("sixth channel: constant at 1.99998", svg6)
        self.assertIn("sixth channel: constant at 1.99998", cap6)
        # Ensure SVG is valid XML with exactly 100 circles inside <g id="points">
        root = ET.fromstring(svg6)
        ns = {"s": "http://www.w3.org/2000/svg"}
        pts = root.find(".//s:g[@id='points']", ns)
        self.assertIsNotNone(pts)
        self.assertEqual(len(pts.findall("s:circle", ns)), 100)

    def test_04_monotone_rank_channel(self) -> None:
        rng = np.random.default_rng(7)
        x = rng.normal(size=50)
        u = ev._rank_u(x)
        order = np.argsort(x)
        self.assertTrue(np.all(np.diff(u[order]) >= 0.0))
        self.assertAlmostEqual(float(u[order[0]]), 0.0, places=12)
        self.assertAlmostEqual(float(u[order[-1]]), 1.0, places=12)

    def test_05_determinism_and_no_date(self) -> None:
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            self.assertEqual(ev.main(["--source", "boundary", "--view", "4d", "--out-dir", d1]), 0)
            self.assertEqual(ev.main(["--source", "boundary", "--view", "4d", "--out-dir", d2]), 0)
            b1 = (Path(d1) / "view_boundary_4d.svg").read_bytes()
            b2 = (Path(d2) / "view_boundary_4d.svg").read_bytes()
            self.assertEqual(b1, b2)
            self.assertNotIn(b"2026-", b1)

    def test_06_sidecar_hashes_and_commit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(ev.main(["--source", "pole", "--view", "6d", "--out-dir", td]), 0)
            svg_p = Path(td) / "view_pole_6d.svg"
            json_p = Path(td) / "view_pole_6d.json"
            sc = json.loads(json_p.read_text())
            self.assertEqual(sc["svg_sha256"], hashlib.sha256(svg_p.read_bytes()).hexdigest())
            self.assertEqual(sc["source_sha256"], hashlib.sha256(Path("runs_v3/A5_pole_sweep/pole_sweep.csv").read_bytes()).hexdigest())
            head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
            self.assertEqual(sc["commit"], head)

    def test_07_missing_axis_row_dropped_and_counted(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            csv_p = Path(td) / "miss.csv"
            csv_p.write_text("a,b,c,d\n1,2,3,4\n2,3,,5\n3,4,5,6\n4,5,6,7\n", encoding="utf-8")
            cloud = ev._load_matrix_cloud(str(csv_p), None)
            self.assertEqual(cloud.n_read, 4)
            self.assertEqual(cloud.n_dropped, 1)
            self.assertEqual(cloud.values.shape[0], 3)
            svg, sc, _ = ev.render_view(cloud, "4d")
            self.assertEqual(sc["n_read"], 4)
            self.assertEqual(sc["n_dropped"], 1)
            root = ET.fromstring(svg)
            ns = {"s": "http://www.w3.org/2000/svg"}
            self.assertEqual(len(root.findall(".//s:g[@id='points']/s:circle", ns)), 3)

    def test_08_malformed_and_log_scale_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # k < 3
            small = Path(td) / "small.csv"
            small.write_text("a,b,c\n1,2,3\n4,5,6\n", encoding="utf-8")
            self.assertEqual(ev.main(["--matrix", str(small), "--view", "3d", "--no-write"]), 1)
            # non-numeric column
            bad = Path(td) / "bad.csv"
            bad.write_text("a,b,c\n1,2,foo\n2,3,4\n3,4,5\n", encoding="utf-8")
            self.assertEqual(ev.main(["--matrix", str(bad), "--view", "3d", "--no-write"]), 1)
            # --scale log refuses negative values
            self.assertEqual(ev.main(["--source", "demo", "--view", "3d", "--scale", "log", "--no-write"]), 1)

    def test_09_title_uses_css_class_not_presentation_override(self) -> None:
        cloud = ev._load_boundary()
        svg, _, _ = ev.render_view(cloud, "3d")
        self.assertIn('.title-lg { font-size: 44px; font-weight: 700; }', svg)
        self.assertIn('class="title-lg"', svg)
        self.assertNotIn('font-size="44"', svg)

    def test_10_scale_rule_and_constant_positional_exit1(self) -> None:
        # Signed matrix renders linear under auto
        demo_svg, _, _ = ev.render_view(ev._load_demo(0), "3d", scale_mode="auto")
        self.assertIn("scale: linear", demo_svg)
        # Strictly positive matrix renders log10 under auto; --scale linear overrides it
        pos_svg_auto, _, _ = ev.render_view(ev._load_pole(), "3d", scale_mode="auto")
        pos_svg_lin, _, _ = ev.render_view(ev._load_pole(), "3d", scale_mode="linear")
        self.assertIn("scale: log10", pos_svg_auto)
        self.assertIn("scale: linear", pos_svg_lin)
        # Constant axis requested as positional exits 1
        rc = ev.main(["--source", "boundary", "--axes", "min_dist_to_minus_one,gap,cond_K", "--view", "3d", "--no-write"])
        self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
