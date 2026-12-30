"""Test files shipped in a GitHub ZIP, independent of any local training library."""
import csv
from hashlib import sha256
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from download_training_noise import prepare


class DistributionTests(unittest.TestCase):
    def test_manifest_files(self):
        seen, sources = set(), set()
        for subset, count in (("noise_train", 164), ("noise_review", 153)):
            with (ROOT / "data" / subset / "manifest.csv").open(encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), count)
            if subset == "noise_review":
                self.assertEqual(sum(r["source"] != "local" for r in rows), 106)
            for row in rows:
                path = (ROOT / row["path"]).resolve()
                self.assertTrue(path.is_relative_to((ROOT / "data").resolve()))
                self.assertEqual(sha256(path.read_bytes()).hexdigest(), row["sha256"], row["path"])
                self.assertNotIn(row["sha256"], seen)
                self.assertNotIn(row["source_id"], sources)
                seen.add(row["sha256"])
                sources.add(row["source_id"])
        prepare(verify=True)

    def test_ready_to_run(self):
        dist = ROOT / "frontend/dist"
        markup = (dist / "index.html").read_text(encoding="utf-8")
        assets = re.findall(r'(?:src|href)="(/assets/[^"]+)"', markup)
        self.assertTrue(any(a.endswith(".js") for a in assets))
        self.assertTrue(any(a.endswith(".css") for a in assets))
        for asset in assets:
            self.assertTrue((dist / asset[1:]).is_file(), asset)
        for name in ("final_model.joblib", "final_model_logmel.joblib",
                     "final_demo_fold10.wav", "noise_report.json"):
            self.assertTrue((ROOT / "outputs" / name).is_file(), name)
