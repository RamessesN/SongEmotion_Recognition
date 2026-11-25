# This code was made with the help of Generative AI.
"""Tests of scripts/neural/nn_readme_figure.py on a tiny synthetic result table.

Run from the repository root:
    python -m unittest discover -s scripts/tests -p "test_nn_readme_figure.py"
"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402

from scripts.neural import nn_readme_figure as fig  # noqa: E402

SELECTION = [("m/a", "fs", "A"), ("m/b", "fs", "B")]


def table(path: Path) -> Path:
    """@brief Write a minimal model_results.csv with two models, three seeds and a validation row."""
    rows = [dict(model=m, feature_set="fs", split="test", seed=s, macro_f1=0.5 + 0.1 * i + 0.01 * s)
            for i, m in enumerate(["m/a", "m/b"]) for s in range(3)]
    rows.append(dict(model="m/a", feature_set="fs", split="validation", seed=0, macro_f1=0.9))
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


class ReadmeFigureTest(unittest.TestCase):
    def test_only_test_rows_are_used(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = fig.load_rows(table(Path(tmp) / "r.csv"), SELECTION)
        self.assertEqual([r[0] for r in rows], ["A", "B"])
        self.assertEqual([len(r[1]) for r in rows], [3, 3])
        self.assertTrue(all(v < 0.9 for v in rows[0][1]))

    def test_missing_model_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                fig.load_rows(table(Path(tmp) / "r.csv"), [("m/missing", "fs", "X")])

    def test_figure_is_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = fig.load_rows(table(Path(tmp) / "r.csv"), SELECTION)
            out = fig.draw(rows, Path(tmp) / "out" / "f.png")
            self.assertGreater(out.stat().st_size, 1000)

    def test_default_selection_matches_committed_results(self):
        rows = fig.load_rows(fig.DEFAULT_INPUT)
        self.assertEqual(len(rows), len(fig.SELECTION))
        self.assertTrue(all(len(values) in (1, 3) for _, values in rows))


if __name__ == "__main__":
    unittest.main()
