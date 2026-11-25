#!/usr/bin/env python3
# This code was made with the help of Generative AI.
"""
R4: Run everything that needs the GPU machine, in order, with one command
Author: Yuwei ZHAO

@brief Check the environment, build the log-Mel cache, time the reference CNN, train the CNN grid and its final
       seeds, train the augmentation ablation, evaluate the frozen configurations once on the test split, run
       the unified evaluation, write the stage summaries and execute the R4 notebooks. A step that has already
       delivered its files is skipped, so an interrupted run continues where it stopped; the one-time test
       evaluation is guarded twice (here and in its own script) and is never repeated.

@par Usage (from the repository root, on the training machine)
    python scripts/neural/nn_run_all.py --device cuda               # everything
    python scripts/neural/nn_run_all.py --device cuda --dry-run     # print the plan, run nothing
    python scripts/neural/nn_run_all.py --device cuda --only cnn    # one step
    python scripts/neural/nn_run_all.py --device cuda --from test   # this step and the ones after it

@par Steps (in order)
    check, cache, benchmark, cnn, ablation, test, evaluate, report, notebooks, verify

@par Logs
    data/processed/logmel_cache/logs/<step>.log (ignored by Git)

@see documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/README.md
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import yaml

ROOT = Path(__file__).resolve().parents[2]
R4 = "documentation/R4-Neural_Network_Training_and_Evaluation_Experiments"
LOGS = "data/processed/logmel_cache/logs"
NOTEBOOKS = ("R4_cnn.ipynb", "R4_cnn_ablation.ipynb", "R4_metadata_mlp.ipynb", "R4_evaluation.ipynb")


@dataclass
class Step:
    """@brief One step of the run: how to execute it and how to see that it is finished."""
    name: str
    title: str
    commands: Callable[[argparse.Namespace], list]
    done: Callable[[Path], bool]


def frozen(root: Path, name: str) -> bool:
    """@brief True when a stage config is frozen."""
    return bool(yaml.safe_load((root / "scripts/configs" / name).read_text())["frozen"])


def py(*args: str) -> list:
    """@brief A command that runs a Python script with the current interpreter."""
    return [sys.executable, *args]


def evaluate_commands(args: argparse.Namespace) -> list:
    """@brief The validation evaluation and the final (integration) evaluation with the delivered test predictions."""
    base = ROOT / R4 / "r4_evaluation" / "test_predictions"
    files = [str((base / folder / "predictions.csv").relative_to(ROOT)) for folder in ("r3", "r4_cnn", "r4_cnn_ablation", "r4_metadata_mlp")
             if (base / folder / "predictions.csv").is_file()]
    return [py("scripts/neural/nn_evaluation.py"), py("scripts/neural/nn_evaluation.py", "--integration-test", "--test-predictions", *files)]


def build_steps(device: str, jobs: int) -> list:
    """@brief The ordered steps.

    @param device  "cuda", "mps" or "cpu" for the training steps.
    @param jobs    Worker processes for the log-Mel cache.
    @return List of Step objects.
    """
    return [
        Step("check", "Environment, data and device", lambda a: [py("scripts/neural/nn_run_all.py", "--check-only", "--device", device)],
             lambda r: False),
        Step("cache", "Float16 log-Mel cache of the train and validation songs",
             lambda a: [py("scripts/neural/nn_common.py", "--build-cache", "--jobs", str(jobs))],
             lambda r: len(list((r / "data/processed/logmel_cache").glob("*.npy"))) >= 3022),
        Step("benchmark", "Timing benchmark of the reference CNN",
             lambda a: [py("scripts/neural/nn_benchmark.py", "--device", device, "--out", f"{R4}/r4_cnn/results/benchmark_{device}.json")],
             lambda r: (r / R4 / "r4_cnn/results" / f"benchmark_{device}.json").is_file()),
        Step("cnn", "CNN: 16-run grid, three final seeds, freeze",
             lambda a: [py("scripts/neural/nn_cnn.py", "--device", device, "--freeze")],
             lambda r: frozen(r, "nn_cnn.yaml") and (r / R4 / "r4_cnn/results/selected.json").is_file()),
        Step("ablation", "CNN ablation: 18 runs, freeze",
             lambda a: [py("scripts/neural/nn_cnn_ablation.py", "--device", device, "--freeze")],
             lambda r: frozen(r, "nn_cnn_ablation.yaml") and (r / R4 / "r4_cnn_ablation/results/ablation_summary.csv").is_file()),
        Step("test", "One-time test evaluation of the frozen configurations",
             lambda a: [py("scripts/neural/nn_test_evaluation.py", "--device", device)],
             lambda r: (r / R4 / "r4_evaluation/test_predictions/refit_check.csv").is_file()),
        Step("evaluate", "Unified evaluation: validation and final (test) tables",
             evaluate_commands,
             lambda r: (r / R4 / "r4_evaluation/results/integration/model_results.csv").is_file()),
        Step("report", "Stage summaries from the saved results",
             lambda a: [py("scripts/neural/nn_report.py", "all")],
             lambda r: "pending official" not in (r / R4 / "r4_cnn/summary.md").read_text(encoding="utf-8")
             and "placeholder" not in (r / R4 / "r4_cnn_ablation/summary.md").read_text(encoding="utf-8")),
        Step("notebooks", "Execute the four R4 notebooks in a kernel",
             lambda a: [py("scripts/neural/nn_run_all.py", "--execute-notebooks")],
             lambda r: False),
        Step("verify", "Unit tests and pipeline checksums",
             lambda a: [py("-m", "unittest", "discover", "-s", "scripts/tests", "-p", "test_*.py"),
                        py("scripts/run_pipeline.py", "--verify")],
             lambda r: False),
    ]


def check_environment(device: str) -> None:
    """@brief Fail early, with a clear message, when the machine is not ready."""
    import torch
    problems = []
    print(f"python {sys.version.split()[0]}, torch {torch.__version__}")
    if device == "cuda":
        if not torch.cuda.is_available():
            problems.append("torch.cuda.is_available() is False: install the CUDA build "
                            "(pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128)")
        else:
            print(f"cuda device: {torch.cuda.get_device_name(0)}")
    elif device == "mps" and not torch.backends.mps.is_available():
        problems.append("the mps device is not available")
    for rel in ("data/processed/index/manifest.csv", "data/processed/logmel/logmel_train_statistics.json",
                "data/processed/metadata_selection/metadata_train.npz", "data/processed/metadata_selection/metadata_test.npz"):
        if not (ROOT / rel).is_file():
            problems.append(f"{rel} is missing: run `python scripts/run_pipeline.py` first")
    if not (ROOT / "data/raw/MERGE_Audio_Complete").is_dir():
        problems.append("data/raw/MERGE_Audio_Complete is missing: the raw audio is needed for the log-Mel cache")
    if problems:
        raise SystemExit("not ready:\n  - " + "\n  - ".join(problems))
    print("environment is ready")


def execute_notebooks() -> None:
    """@brief Execute the R4 notebooks top to bottom in the .venv kernel and save them with their outputs."""
    import nbformat
    from nbclient import NotebookClient
    for name in NOTEBOOKS:
        path = ROOT / "notebooks/R4" / name
        if not path.is_file():
            print("skipped (not delivered):", name)
            continue
        notebook = nbformat.read(path, as_version=4)
        NotebookClient(notebook, timeout=900, kernel_name="python3",
                       resources={"metadata": {"path": str(path.parent)}}).execute()
        nbformat.write(notebook, path)
        print("executed", name)


def run_step(step: Step, args: argparse.Namespace) -> None:
    """@brief Run the commands of one step, tee the output into its log and stop at the first failure."""
    log_dir = ROOT / LOGS
    log_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with (log_dir / f"{step.name}.log").open("w", encoding="utf-8") as log:
        for command in step.commands(args):
            print("$", " ".join(command[1:]) if command[0] == sys.executable else " ".join(command), flush=True)
            process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in process.stdout:
                sys.stdout.write(line)
                log.write(line)
            if process.wait() != 0:
                raise SystemExit(f"step {step.name} failed (exit {process.returncode}); see {LOGS}/{step.name}.log. "
                                 "Fix the cause and run the same command again: finished steps are skipped.")
    print(f"-- {step.name} finished in {(time.time() - started) / 60:.1f} min\n", flush=True)


def plan(steps: list, args: argparse.Namespace, root: Path = ROOT) -> list:
    """@brief Select the steps to run: --only, --from, and skip those whose files are already delivered.

    @param steps  All steps in order.
    @param args   Parsed arguments (only, start, force).
    @param root   Repository root (changed only in tests).
    @return List of (step, "run" | "skip") pairs for the selected steps.
    """
    names = [s.name for s in steps]
    for name in [args.only, args.start] + list(args.force or []):
        if name and name not in names:
            raise SystemExit(f"unknown step {name!r}; steps: {', '.join(names)}")
    selected = steps
    if args.only:
        selected = [s for s in steps if s.name == args.only]
    elif args.start:
        selected = steps[names.index(args.start):]
    result = []
    for step in selected:
        finished = False
        try:
            finished = step.done(root)
        except (OSError, KeyError, ValueError):
            finished = False
        forced = step.name in (args.force or []) or args.only == step.name
        result.append((step, "skip" if finished and not forced else "run"))
    return result


def main() -> None:
    """@brief Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("@par")[0])
    parser.add_argument("--device", default="cuda", choices=("cuda", "mps", "cpu"))
    parser.add_argument("--jobs", type=int, default=4, help="worker processes of the log-Mel cache")
    parser.add_argument("--only", default=None, help="run exactly this step (even if it is finished)")
    parser.add_argument("--from", dest="start", default=None, help="run this step and the ones after it")
    parser.add_argument("--force", nargs="*", default=None, help="run these steps even if they are finished")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and run nothing")
    parser.add_argument("--check-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--execute-notebooks", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.check_only:
        return check_environment(args.device)
    if args.execute_notebooks:
        return execute_notebooks()
    steps = plan(build_steps(args.device, args.jobs), args)
    print("plan:")
    for step, action in steps:
        print(f"  [{action:4s}] {step.name:10s} {step.title}")
    if args.dry_run:
        return
    for step, action in steps:
        if action == "run":
            print(f"\n== {step.name}: {step.title}", flush=True)
            run_step(step, args)
    print("All selected steps are done. Review `git status`, then commit the results (see the README of the R4 folder).")


if __name__ == "__main__":
    main()
