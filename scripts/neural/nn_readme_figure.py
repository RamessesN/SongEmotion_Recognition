# This code was made with the help of Generative AI.
"""Draw the small test-result figure shown in the README (R4 section).

@brief  One dot per seed, a diamond for the mean and a bar for the sample SD of the test Macro-F1 of the
        frozen R4 models, with the best frozen R3 model and the ZeroR baseline as references. The values
        are read from the unified evaluation; nothing is trained or recomputed here.

Usage (from the repository root):
    python scripts/neural/nn_readme_figure.py
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root: `scripts` becomes importable

ROOT = Path(__file__).resolve().parents[2]
R4 = "documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/r4_evaluation/results/integration"
DEFAULT_INPUT = ROOT / R4 / "model_results.csv"
DEFAULT_OUTPUT = ROOT / R4 / "test_macro_f1_summary.png"

## @brief (model name in model_results.csv, feature set, label in the figure), top to bottom.
SELECTION = [
    ("r4_cnn_ablation/CNN [A4;unweighted]", "logmel", "CNN, masks + time shift (A4)"),
    ("r4_cnn/Log-Mel CNN", "logmel", "CNN, grid winner"),
    ("r3_logistic_regression/Logistic Regression (softmax)", "none", "Logistic Regression (best R3)"),
    ("r4_metadata_mlp/Metadata MLP", "M1", "Metadata MLP, M1 (29 columns)"),
    ("r4_metadata_mlp/Metadata MLP", "M0", "Metadata MLP, M0 (4 columns)"),
    ("r4_metadata_mlp/ZeroR", "M1", "ZeroR (majority class)"),
]


def load_rows(path: Path, selection=SELECTION) -> list[tuple[str, list[float]]]:
    """@brief Test Macro-F1 per seed of every selected model.

    @param path       model_results.csv of the unified evaluation.
    @param selection  (model, feature_set, label) triples.
    @return List of (label, per-seed values); raises ValueError when a selected model has no test rows.
    """
    table = pd.read_csv(path)
    table = table[table["split"] == "test"]
    rows = []
    for model, feature_set, label in selection:
        values = table[(table["model"] == model) & (table["feature_set"] == feature_set)]["macro_f1"].tolist()
        if not values:
            raise ValueError(f"No test rows for {model} / {feature_set} in {path}")
        rows.append((label, values))
    return rows


def draw(rows: list[tuple[str, list[float]]], output: Path) -> Path:
    """@brief Write the figure.

    @param rows    Output of load_rows.
    @param output  PNG path.
    @return The written path.
    """
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    for y, (label, values) in enumerate(rows):
        mean = sum(values) / len(values)
        sd = pd.Series(values).std(ddof=1) if len(values) > 1 else 0.0
        ax.scatter(values, [y] * len(values), s=18, color="#0072B2", zorder=3)
        ax.errorbar([mean], [y], xerr=[sd] if sd == sd else None, fmt="D", color="black", capsize=3, zorder=4)
        ax.text(0.99, y, f"{mean:.3f}", va="center", ha="right", fontsize=8, transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Test Macro-F1 (dots: seeds 42-44; diamond and bar: mean and sample SD)", fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def main(argv=None) -> int:
    """@brief Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    path = draw(load_rows(args.input), args.output)
    print(f"written {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
