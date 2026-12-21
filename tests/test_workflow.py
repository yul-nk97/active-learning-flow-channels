import base64
import csv
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from pal_fluid.geometry import rasterize
from pal_fluid.oracle import synthetic_label
from pal_fluid.report import write_report
from pal_fluid.workflow import run


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with ThreadPoolExecutor(max_workers=2) as pool:
            cls.trace = run(pool)

    def test_candidates_and_labels_stay_aligned(self):
        size = self.trace["initial_size"]
        seen = set()
        for iteration, batch in enumerate(self.trace["rounds"]):
            self.assertEqual(size, batch["train_before"])
            self.assertEqual(iteration, batch["model_version"])
            for c in batch["candidates"]:
                self.assertNotIn(c["id"], seen)
                seen.add(c["id"])
                mask = rasterize(c["parameters"], self.trace["shape"])
                self.assertEqual(np.packbits(mask).tobytes(), base64.b64decode(c["mask"]))
                np.testing.assert_allclose(np.mean(c["predictions"], axis=0), c["mean"])
                if c["reason"] == "screened":
                    self.assertIsNone(c["label"])
                else:
                    self.assertIn(c["reason"], ("uncertain", "high_ra"))
                    np.testing.assert_allclose(c["label"], synthetic_label(mask))
                    size += 1
            self.assertEqual(size, batch["train_after"])

    def test_reproducibility(self):
        with ThreadPoolExecutor(max_workers=1) as pool:
            self.assertEqual(run(pool), self.trace)
            self.assertNotEqual(run(pool, seed=3), self.trace)

    def test_html_json_csv_and_overwrite_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "demo"
            write_report(self.trace, out)
            raw = (out / "run.json").read_text(encoding="utf-8").strip()
            self.assertEqual(json.loads(raw), self.trace)
            html = (out / "index.html").read_text(encoding="utf-8")
            self.assertIn(raw, html)
            self.assertNotIn("__PAL_DATA__", html)
            with (out / "decisions.csv").open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), sum(len(b["candidates"]) for b in self.trace["rounds"]))
            for row in rows:
                self.assertEqual(bool(row["synthetic_cf"]), row["reason"] != "screened")
            with self.assertRaises(FileExistsError):
                write_report(self.trace, out)

    def test_no_blocked_channels(self):
        with self.assertRaises(ValueError):
            synthetic_label(np.ones((4, 5)))
