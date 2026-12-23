"""Independently recompute the numbers at the top of the README."""

import json
import statistics
import unittest
from pathlib import Path
from xml.etree import ElementTree

from lens.report import card, viewer
from lens.serve import load_reference
from lens.verify import PROMPTS, summarize

ROOT = Path(__file__).resolve().parents[1] / "results"


class EvidenceTests(unittest.TestCase):
    def test_data_matches_cover(self):
        data = load_reference(ROOT / "cpu.json")
        self.assertEqual(data["backend"], "cpu")
        self.assertEqual({row["id"]: row["prompt"] for row in data["cases"]}, PROMPTS)
        self.assertEqual(
            summarize([r["checks"]["hf_to_target"] for r in data["cases"]], "cpu"),
            data["summary"]["hf_to_target"],
        )
        c = data["cache"]
        self.assertEqual(c["rounds"] * c["steps"], len(c["full_ms"]))
        self.assertEqual(c["full_median_ms"], statistics.median(c["full_ms"]))
        self.assertEqual(c["cached_median_ms"], statistics.median(c["cached_ms"]))
        self.assertEqual(c["median_ratio"], c["full_median_ms"] / c["cached_median_ms"])
        svg = card(data)
        ElementTree.fromstring(svg)
        self.assertEqual(svg, (ROOT / "cpu.svg").read_text(encoding="utf-8"))
        self.assertIn(
            f"{c['median_ratio']:.2f}×",
            (ROOT.parent / "README.md").read_text(encoding="utf-8"),
        )

    def test_offline_viewer_escapes_text_and_suppresses_failed_speedup(self):
        data = json.loads((ROOT / "cpu.json").read_text(encoding="utf-8"))
        data["cases"][0]["prompt"] = "<script>untrusted()</script>"
        data["passed"] = False
        html = viewer(data)
        self.assertIn("&lt;script&gt;untrusted()", html)
        self.assertIn("FAIL", html)
        self.assertNotIn(f"{data['cache']['median_ratio']:.2f}×", html)
