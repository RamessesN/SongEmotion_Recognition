# This code was made with the help of Generative AI.
"""
R2: Unit tests of the pipeline checksum helpers
Author: Yuwei ZHAO

@brief Guard the md5sum-format reading, writing and verification of
       scripts/run_pipeline.py. No dataset is needed.

@par Usage
    python -m unittest discover -s scripts/tests -p "test_*.py"
"""
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.run_pipeline import STEPS, TRACKED, md5_of, read_checksums, verify, write_checksums


class PipelineChecksumTests(unittest.TestCase):
    """@brief Tests of the checksum helpers on temporary files."""

    def setUp(self):
        """@brief Create a temporary root with two small files and a checksum file."""
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)
        (self.root / "a.txt").write_text("alpha")
        (self.root / "b.txt").write_text("beta")
        self.sums = self.root / "sums.md5"
        write_checksums(["a.txt", "b.txt"], root=self.root, path=self.sums)

    def tearDown(self):
        """@brief Remove the temporary directory."""
        self.dir.cleanup()

    def test_md5_matches_hashlib(self):
        """@brief md5_of agrees with hashlib on the file content."""
        self.assertEqual(md5_of(self.root / "a.txt"), hashlib.md5(b"alpha").hexdigest())

    def test_round_trip_and_verify_pass(self):
        """@brief A freshly written checksum file verifies cleanly."""
        self.assertEqual(set(read_checksums(self.sums)), {"a.txt", "b.txt"})
        self.assertEqual(verify(self.root, self.sums), [])

    def test_changed_and_missing_files_are_reported(self):
        """@brief Editing one file and deleting another are both detected."""
        (self.root / "a.txt").write_text("changed")
        (self.root / "b.txt").unlink()
        self.assertEqual(sorted(verify(self.root, self.sums)), ["a.txt", "b.txt"])

    def test_step_and_tracked_lists_are_consistent(self):
        """@brief Step names are unique and every tracked path lies in the repository layout."""
        names = [s[0] for s in STEPS]
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue(all(not p.startswith("/") for p in TRACKED))


if __name__ == "__main__":
    unittest.main()
