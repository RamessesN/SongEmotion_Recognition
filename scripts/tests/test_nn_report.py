# This code was made with the help of Generative AI.
"""
R4: Unit tests of the summary generator
Author: Yuwei ZHAO

@brief Run the CNN and ablation stages and the evaluation on a tiny synthetic repository and check that
       scripts/neural/nn_report.py writes complete summaries from the saved results: header table, numbered sections,
       numbers taken from the files and no placeholder text.

@par Usage
    python -m unittest discover -s scripts/tests -p "test_*.py"
"""
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from scripts.neural import nn_cnn
from scripts.neural import nn_cnn_ablation as abl
from scripts.neural import nn_evaluation as ne
from scripts.neural import nn_report as report
from scripts.neural import nn_test_evaluation as nte
from test_nn_test_evaluation import configs, fake_loader, make_repo

SCRIPTS = HERE.parent


class ReportTests(unittest.TestCase):
    """@brief Reports on synthetic stage outputs."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name) / "repo"
        cls.root.mkdir()
        make_repo(cls.root)
        (cls.root / "scripts/configs/nn_cnn.yaml").write_text(
            (SCRIPTS / "configs/nn_cnn.yaml").read_text())
        (cls.root / "scripts/configs/nn_cnn_ablation.yaml").write_text(
            (SCRIPTS / "configs/nn_cnn_ablation.yaml").read_text())
        cnn_config = Path(cls.temp.name) / "cnn.yaml"
        tiny = configs()["cnn"]
        tiny.update(frozen=False, selected=None)
        cnn_config.write_text(yaml.safe_dump(tiny))
        results = cls.root / report.R4
        nn_cnn.run(cnn_config, results / "r4_cnn" / "results", cls.root, loader=fake_loader, device_name="cpu")
        abl_config = Path(cls.temp.name) / "abl.yaml"
        tiny = configs()["ablation"]
        tiny.update(frozen=False, selected=None)
        abl_config.write_text(yaml.safe_dump(tiny))
        abl.run(abl_config, results / "r4_cnn_ablation" / "results", cls.root, device_name="cpu",
                loader_fn=fake_loader, max_epochs=1)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def frozen_configs(self) -> dict:
        """@brief The tiny frozen configurations, with the ablation selection that the stage run actually made."""
        chosen = configs()
        comparison = pd.read_csv(self.root / report.R4 / "r4_cnn_ablation/results/class_weight_comparison.csv")
        chosen["ablation"]["selected"] = {"variant": comparison.variant.iloc[0], "class_weights": "weighted"}
        return chosen

    def assertComplete(self, text: str, sections: int):
        """@brief A finished document: header table, numbered sections, no placeholders or NaN."""
        self.assertTrue(text.startswith("# "))
        self.assertIn("| Item | Content |", text)
        self.assertEqual(len(re.findall(r"(?m)^## \d+\. ", text)), sections)
        for bad in ("nan", "TODO", "placeholder", "pending official"):
            self.assertNotIn(bad, text.lower().replace("not decided", ""), bad)

    def test_cnn_summary_quotes_the_saved_numbers(self):
        text = report.cnn_summary(self.root, "12/11/2026")
        self.assertComplete(text, 7)
        selected = pd.read_json(self.root / report.R4 / "r4_cnn/results/selected.json", typ="series")
        winner = selected["grid_winner"]
        self.assertIn(f"{winner['val_macro_f1']:.4f}", text)
        self.assertIn("| Date | 12/11/2026 |", text)
        self.assertIn("Q3 songs are predicted as Q4", text)
        self.assertIn("R3 validation results are not in this checkout", text)
        self.assertIn("moves a lot from one epoch to the next", text)
        self.assertIn("test scores are the unbiased numbers", text)

    def test_ablation_summary_reports_effects_against_a0(self):
        text = report.ablation_summary(self.root, "12/11/2026")
        self.assertComplete(text, 6)
        self.assertIn("| A0 |", text)
        self.assertIn("| A2 |", text)
        self.assertIn("larger than the seed spread", text)
        self.assertIn("inverse-frequency weights", text)

    def test_evaluation_summary_from_validation_and_final_results(self):
        base = self.root / report.R4
        config = yaml.safe_load(ne.CONFIG.read_text())
        config.update(sources=[{"family": "R4", "pattern": f"{report.R4}/r4_*/results/predictions.csv"}],
                      expected_r4_stages=list(nte.STAGES), metadata="missing.csv")
        dry = nte.run(root=self.root, out=Path(self.temp.name) / "dry", split="validation", device_name="cpu",
                      loader=fake_loader, configs=self.frozen_configs())
        for stage in ("r4_metadata_mlp",):
            target = base / stage / "results"
            target.mkdir(parents=True, exist_ok=True)
            for name in ("model_results.csv", "per_class.csv", "confusion_matrix.csv", "predictions.csv",
                         "compute_cost.csv", "training_curves.csv", "training_runs.csv"):
                shutil.copy2(dry["out"] / stage / name, target / name)
        for stage in ("r4_cnn", "r4_cnn_ablation"):                       # the stage runs already wrote theirs
            target = base / stage / "results"
            for name in ("training_curves.csv", "training_runs.csv"):
                self.assertTrue((target / name).is_file(), name)
        (self.root / "documentation/R2-Data_Analysis_and_Exploration/r2_audio_quality/results").mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns=ne.REVIEW_COLUMNS).to_csv(
            self.root / "documentation/R2-Data_Analysis_and_Exploration/r2_audio_quality/results/duplicate_review.csv", index=False)
        ne.run(config, root=self.root)
        final = nte.run(root=self.root, out=base / "r4_evaluation" / "test_predictions", split="test", device_name="cpu",
                        loader=fake_loader, configs=self.frozen_configs())
        ne.run(config, root=self.root, integration=True, test_predictions=[self.root / p for p in final["prediction_files"]])
        text = report.evaluation_summary(self.root, "12/11/2026")
        self.assertComplete(text, 10)
        self.assertIn("H5 stays open", text)
        self.assertIn("Comparison with the MERGE paper", text)
        self.assertIn("Validation Macro-F1 of every model", text)


if __name__ == "__main__":
    unittest.main()
