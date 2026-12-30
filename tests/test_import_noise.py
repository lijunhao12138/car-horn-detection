from __future__ import annotations

import csv
import hashlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from import_noise import import_pack  # noqa: E402


def table(rows):
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().encode("utf-8-sig")


class NoiseImportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        base = self.root / "data" / "urbansound8k_selected"
        self.metadata = base / "metadata" / "UrbanSound8K.csv"
        self.metadata.parent.mkdir(parents=True)
        self.metadata.write_text(
            "slice_file_name,fsID,fold,class\n"
            "101-8-0-0.wav,101,2,siren\n"
            "202-4-0-0.wav,202,1,drilling\n"
            "404-5-0-0.wav,404,10,engine_idling\n",
            encoding="utf-8",
        )
        self.local = base / "audio/fold2/101-8-0-0.wav"
        self.local.parent.mkdir(parents=True)
        self.local.write_bytes(b"101")
        self.target = self.root / "data/noise_review"
        self.archive = self.root / "test.zip"
        self.export = self.root / "horn-review.csv"
        self.rows = []
        for source, folder, name, sid, fold, category in [
            ("原录音库", "UrbanSound8K_local", "101-8-0-0.wav", "101", "2", "siren"),
            ("新增施工声", "UrbanSound8K_new", "202-4-0-0.wav", "202", "1", "drilling"),
            ("ESC-50", "ESC50", "3-303-A-10.wav", "303", "3", "rain"),
        ]:
            self.rows.append({
                "序号": str(len(self.rows) + 1), "来源": source, "文件名": name,
                "Freesound ID": sid, "官方分组": fold, "原类别": category, "类别": category,
                "人工结论": "待复核", "音频相对路径": f"wav/{folder}/{category}/{name}",
                "原始文件 SHA256": hashlib.sha256(sid.encode()).hexdigest(),
                "来源及署名": "test",
            })
        self.create_pack()

    def create_pack(self):
        with ZipFile(self.archive, "w") as pack:
            pack.writestr("review.csv", table(self.rows))
            for r in self.rows:
                pack.writestr(r["音频相对路径"], r["Freesound ID"])
            pack.writestr("README.txt", "info")
            pack.writestr("ESC-50-LICENSE.txt", "attribution")

    def make_export(self):
        return [
            {**r, "Fold": r["官方分组"], "人工结论": conclusion}
            for r, conclusion in zip(self.rows, ["有汽车鸣笛", "无汽车鸣笛", "不确定"])
        ]

    def test_existing_files_referenced_and_labels_survive_repeat_import(self):
        items = import_pack(self.archive, root=self.root)
        self.assertEqual([x["review"] for x in items], ["pending"] * 3)
        self.assertEqual(self.root / items[0]["path"], self.local)
        self.assertEqual(len(list(self.target.rglob("*.wav"))), 2)
        self.export.write_bytes(table(self.make_export()[::-1]))
        items = import_pack(self.archive, self.export, root=self.root)
        self.assertEqual([x["review"] for x in items], ["positive", "negative", "unsure"])
        self.assertEqual(import_pack(self.archive, root=self.root), items)
        self.assertEqual((self.target / "ESC-50-LICENSE.txt").read_bytes(), b"attribution")

    def test_invalid_or_incomplete_export_does_not_change_labels(self):
        import_pack(self.archive, root=self.root)
        manifest = self.target / "manifest.csv"
        original = manifest.read_bytes()
        labels = self.make_export()
        for invalid in (labels[:-1], labels + [labels[0]],
                        [{**labels[0], "Freesound ID": "555"}, *labels[1:]],
                        [{**labels[0], "人工结论": "unknown"}, *labels[1:]]):
            self.export.write_bytes(table(invalid))
            with self.assertRaises(ValueError):
                import_pack(self.archive, self.export, root=self.root)
            self.assertEqual(original, manifest.read_bytes())

    def test_bad_hash_and_held_out_source_fail_before_copying(self):
        for replacement in ({"原始文件 SHA256": "bad"}, {"官方分组": "10"},
                            {"Freesound ID": "404"}, {"Freesound ID": "101"},
                            {"音频相对路径": "../bad.wav"}):
            original = self.rows[-1]
            self.rows[-1] = {**original, **replacement}
            self.create_pack()
            with self.assertRaises(ValueError):
                import_pack(self.archive, root=self.root)
            self.assertFalse(self.target.exists())
            self.rows[-1] = original

    def test_changed_local_copy_is_never_overwritten(self):
        self.local.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            import_pack(self.archive, root=self.root)
        self.assertEqual(self.local.read_bytes(), b"changed")
        self.assertFalse(self.target.exists())
