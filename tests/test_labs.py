"""Fast regression tests. No network, downloaded weights or private data."""
import csv
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from experiment1 import detect
from experiment2 import library as lib
from experiment2 import organize as org
from lab import encoders as enc
from main import parser

ROOT = Path(__file__).resolve().parents[1]


class NoiseTests(unittest.TestCase):
    def test_result_integrity(self):
        results = ROOT / "experiment1/results"
        with (results / "noisy_labels.csv").open(encoding="utf-8") as stream:
            records = list(csv.DictReader(stream))
        with (results / "ranking.csv").open(encoding="utf-8") as stream:
            ranking = list(csv.DictReader(stream))
        self.assertEqual(len(ranking), 441)
        self.assertEqual(len(set(r["filename"] for r in ranking)), 441)
        self.assertEqual(len(set(r["annotation_cls"] for r in ranking)), 97)
        self.assertEqual(len(records), 50)
        self.assertEqual({r["filename"]: r["true_label"] for r in records},
                         {r["filename"]: r["proposed_cls"] for r in ranking[:50]})
        self.assertTrue(all(r["proposed_cls"] != r["annotation_cls"] for r in ranking))
        self.assertEqual([float(r["margin"]) for r in ranking],
                         sorted([float(r["margin"]) for r in ranking], reverse=True))

    def test_both_metadata_formats(self):
        data = [{"filename": "a.jpg", "annotation_cls": "dog"},
                {"image_name": "b.jpg", "label": "cat"}]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "labels.json"
            path.write_text(json.dumps(data))
            self.assertEqual(detect.read_annotations(path), [("a.jpg", "dog"), ("b.jpg", "cat")])
            path.write_text(json.dumps(data * 2))
            with self.assertRaises(ValueError):
                detect.read_annotations(path)

    def test_archive_ignores_apple_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.zip"
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("photos/one.jpg", b"ok")
                z.writestr("__MACOSX/photos/one.jpg", b"unwanted")
            with detect.reader(path) as read:
                self.assertEqual(read("one.jpg"), b"ok")

    def test_leave_one_out_and_singleton(self):
        image = np.array([[1, 0], [1, 0], [0, 1], [0, 1], [1, 0]], dtype=np.float32)
        text = np.array([[1, 0], [0, 1], [-1, 0]], dtype=np.float32)
        _, combined, best, gaps = detect.score(image, text, np.array([0, 0, 1, 1, 2]))
        self.assertTrue(np.isfinite(combined).all())
        self.assertEqual(int(gaps.argmax()), 4)
        self.assertEqual(int(best[4]), 0)


class LibraryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.db = lib.connect(self.root / "test.sqlite3")
        self.addCleanup(self.db.close)

    def paper(self, name, body=b"source data"):
        path = self.root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(body)
        return path

    def test_empty_library_and_cli(self):
        self.assertEqual(lib.search(self.db, "paper", "query"), [])
        with self.assertRaises(ValueError):
            lib.search(self.db, "image", "", 0)
        for cmd in ("index_papers", "index_images", "search_image", "search_paper"):
            self.assertEqual(parser().parse_args([cmd, "中文"]).action, cmd)
        for cmd in ("organize_papers", "add_paper"):
            args = parser().parse_args([cmd, "中文", "--topics", "CV,RL", "--dry-run"])
            self.assertTrue(args.dry_run)

    def test_topic_validation(self):
        self.assertEqual(org.parse_topics("CV， NLP, 强化学习"), ["CV", "NLP", "强化学习"])
        for value in ("NLP,,RL", "CV,cv", "..", "a/b", "NUL", "C:\\test", "a."):
            with self.subTest(value=value), self.assertRaises(ValueError):
                org.parse_topics(value)

    def test_incremental_images_and_isolated_failure(self):
        one = self.root / "one.JPG"
        Image.new("RGB", (9, 9), "red").save(one)
        bad = self.root / "bad.png"
        bad.write_bytes(b"bad image")
        with patch.object(enc, "image_vectors", return_value=np.array([[1.0, 0.0]])) as call:
            stats = lib.index(self.db, self.root, "image")
            self.assertEqual((stats["indexed"], stats["failed"]), (1, 1))
            bad.unlink()
            self.assertEqual(lib.index(self.db, self.root, "image")["unchanged"], 1)
            self.assertEqual(call.call_count, 1)
            one.unlink()
            self.assertEqual(lib.index(self.db, self.root, "image")["removed"], 1)
            self.assertEqual(self.db.execute("SELECT count(*) FROM chunks").fetchone()[0], 0)

    def test_best_page_per_file_and_stale_result(self):
        a, b = self.paper("a.pdf"), self.paper("b.pdf")
        for path, scores in [(a, [0.5, 0.9]), (b, [0.6])]:
            lib.store(self.db, path, "paper", lib.fingerprint(path),
                      [(i, "body " * 50, np.array([s, 0])) for i, s in enumerate(scores, 1)])
        with patch.object(enc, "sentences", return_value=np.array([[1.0, 0]])):
            result = lib.search(self.db, "paper", "query")
            self.assertEqual([(r["path"], r["page"]) for r in result],
                             [(str(a), 2), (str(b), 1)])
            a.write_bytes(b"new file")
            self.assertEqual(len(lib.search(self.db, "paper", "query")), 1)

    def test_corrupt_pdf_does_not_move(self):
        bad = self.paper("bad.pdf")
        self.assertEqual(org.organize(self.db, self.root, ["CV"]), ([], 1))
        self.assertEqual(bad.read_bytes(), b"source data")

    def test_preview_collisions_and_repeat(self):
        a = self.paper("inbox/a.pdf")
        b = self.paper("other/a.pdf")
        old = self.paper("CV/a.pdf", b"protected")
        with (patch.object(org, "abstract", return_value="computer vision"),
              patch.object(enc, "sentences", return_value=np.array([[1.0, 0]])),
              patch.object(lib, "paper_rows", return_value=[(1, "pixels", np.array([1, 0]))])):
            planned, _ = org.organize(self.db, self.root, ["CV"], dry_run=True)
            self.assertEqual(len({row["destination"] for row in planned}), 2)
            self.assertTrue(a.exists() and b.exists())
            moved, failed = org.organize(self.db, self.root, ["CV"])
            self.assertEqual((len(moved), failed), (2, 0))
            self.assertEqual(old.read_bytes(), b"protected")
            self.assertEqual(len(list(old.parent.glob("*.pdf"))), 3)
            self.assertFalse(a.exists() or b.exists())
            self.assertEqual(org.organize(self.db, self.root, ["CV"]), ([], 0))

    def test_integrity_failure_keeps_source(self):
        source = self.paper("a.pdf")
        dest = self.root / "NLP/a.pdf"
        with (patch.object(lib, "paper_rows", return_value=[]),
              patch.object(enc, "checksum", side_effect=["changed", "initial"]),
              self.assertRaises(OSError)):
            org.file_paper(self.db, source, dest, lib.fingerprint(source))
        self.assertEqual(source.read_bytes(), b"source data")

    def test_cached_pdf_moves_without_reencoding(self):
        path = self.paper("paper.pdf")
        dest = self.root / "NLP/paper.pdf"
        stamp = lib.fingerprint(path)
        with self.db:
            lib.store(self.db, path, "paper", stamp, [(1, "text", np.array([0, 1]))])
        with patch.object(lib, "paper_rows", side_effect=AssertionError("unneeded inference")):
            org.file_paper(self.db, path, dest, stamp)
        self.assertTrue(lib.current(self.db, dest, "paper"))
        self.assertEqual(self.db.execute("SELECT count(*) FROM chunks").fetchone()[0], 1)

    def test_preexisting_target_is_never_overwritten(self):
        source = self.paper("x.pdf")
        dest = self.paper("CV/x.pdf", b"protected")
        with patch.object(lib, "paper_rows", return_value=[]), self.assertRaises(FileExistsError):
            org.file_paper(self.db, source, dest, lib.fingerprint(source))
        self.assertEqual(dest.read_bytes(), b"protected")
        self.assertTrue(source.exists())


if __name__ == "__main__":
    unittest.main()
