# This code was made with the help of Generative AI.
"""
R4: Unit tests of the GPU runner
Author: Yuwei ZHAO

@brief Guard the order of the steps, the skipping of finished steps, --only, --from and --force, and the refusal
       of unknown step names of scripts/neural/nn_run_all.py. Nothing is trained: the tests only build the plan.

@par Usage
    python -m unittest discover -s scripts/tests -p "test_*.py"
"""
import argparse
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.neural import nn_run_all as run_all

NAMES = ["check", "cache", "benchmark", "cnn", "ablation", "test", "evaluate", "report", "notebooks", "verify"]


def args(**kwargs) -> argparse.Namespace:
    """@brief Parsed arguments with the defaults of the runner."""
    return argparse.Namespace(only=kwargs.get("only"), start=kwargs.get("start"), force=kwargs.get("force"))


class RunAllTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.steps = run_all.build_steps("cuda", 2)

    def test_steps_come_in_the_documented_order(self):
        self.assertEqual([s.name for s in self.steps], NAMES)

    def test_the_test_evaluation_comes_after_both_trainings_and_before_the_evaluation(self):
        order = [s.name for s in self.steps]
        self.assertLess(order.index("cnn"), order.index("test"))
        self.assertLess(order.index("ablation"), order.index("test"))
        self.assertLess(order.index("test"), order.index("evaluate"))
        self.assertLess(order.index("evaluate"), order.index("report"))

    def test_an_empty_repository_runs_everything(self):
        plan = run_all.plan(self.steps, args(), self.root)
        self.assertEqual([action for _, action in plan], ["run"] * len(NAMES))

    def test_finished_steps_are_skipped_and_force_runs_them_again(self):
        bench = self.root / run_all.R4 / "r4_cnn/results" / "benchmark_cuda.json"
        bench.parent.mkdir(parents=True)
        bench.write_text("{}")
        actions = {s.name: a for s, a in run_all.plan(self.steps, args(), self.root)}
        self.assertEqual(actions["benchmark"], "skip")
        self.assertEqual(actions["cnn"], "run")
        forced = {s.name: a for s, a in run_all.plan(self.steps, args(force=["benchmark"]), self.root)}
        self.assertEqual(forced["benchmark"], "run")

    def test_only_and_from_select_steps(self):
        self.assertEqual([s.name for s, _ in run_all.plan(self.steps, args(only="cnn"), self.root)], ["cnn"])
        self.assertEqual([s.name for s, _ in run_all.plan(self.steps, args(start="test"), self.root)],
                         ["test", "evaluate", "report", "notebooks", "verify"])

    def test_unknown_step_is_refused(self):
        with self.assertRaises(SystemExit):
            run_all.plan(self.steps, args(only="train"), self.root)
        with self.assertRaises(SystemExit):
            run_all.plan(self.steps, args(force=["nothing"]), self.root)

    def test_commands_use_the_chosen_device_and_freeze_the_stages(self):
        by_name = {s.name: s for s in self.steps}
        cnn = by_name["cnn"].commands(args())[0]
        self.assertIn("--freeze", cnn)
        self.assertEqual(cnn[cnn.index("--device") + 1], "cuda")
        self.assertIn("--freeze", by_name["ablation"].commands(args())[0])
        self.assertIn("nn_test_evaluation.py", " ".join(by_name["test"].commands(args())[0]))


if __name__ == "__main__":
    unittest.main()
