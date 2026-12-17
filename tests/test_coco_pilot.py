"""Check the published COCO pilot without downloading models or images."""
import json
from pathlib import Path
import unittest


RESULTS = Path(__file__).resolve().parents[1] / "results"


class CocoPilotTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((RESULTS / "coco-cpu-pilot.json").read_text(encoding="utf-8"))
        self.baseline = self.data["baseline"]
        self.runs = self.data["experiments"]
        self.reports = [self.baseline] + [run["test_report"] for run in self.runs]

    def test_same_held_out_data(self):
        manifest = self.baseline["dataset_manifest_sha256"]
        self.assertRegex(manifest, r"^[0-9a-f]{64}$")
        for index, report in enumerate(self.reports):
            with self.subTest(index=index):
                self.assertEqual(report["split"], "test")
                self.assertEqual(report["samples"], self.data["split"]["test"])
                self.assertEqual(report["dataset_manifest_sha256"], manifest)

    def test_checkpoint_identity(self):
        self.assertTrue(self.runs)
        self.assertIs(self.baseline["custom_checkpoint"], False)
        for report in self.reports[1:]:
            self.assertIs(report["custom_checkpoint"], True)
            self.assertRegex(report["checkpoint_sha256"], r"^[0-9a-f]{64}$")

    def test_published_scores(self):
        readme = (RESULTS / "README.md").read_text(encoding="utf-8")
        rows = [line.split("|") for line in readme.splitlines()
                if line.startswith("|") and "%" in line]
        self.assertEqual(len(rows), len(self.reports))
        # Identify experiments by their workflow links, independent of row order.
        links = ["coco-cpu-pilot.json"] + [run["workflow_url"] for run in self.runs]
        for report, link in zip(self.reports, links):
            with self.subTest(link=link):
                matches = [row for row in rows if f"({link})" in row[4]]
                self.assertEqual(len(matches), 1)
                for column, key in enumerate(("bbox_map", "mask_map"), start=2):
                    value = report["metrics"][key]
                    self.assertTrue(0 <= value <= 1)
                    self.assertEqual(matches[0][column].strip(), f"{value:.2%}")
