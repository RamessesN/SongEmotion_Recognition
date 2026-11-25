#!/usr/bin/env python3
# This code was made with the help of Generative AI.
"""
R1/R2/R3/R4: Build the pipeline diagram shown in every notebook

@brief Render the one shared pipeline diagram as SVG (Graphviz `dot`), once per
       notebook, with only that notebook's own node(s) highlighted in yellow.
       GitLab's notebook viewer does not render Mermaid, so the notebooks embed
       these SVG files instead of a Mermaid block. The SVG text is plain
       (no foreignObject), so it renders everywhere an image does.

@par Usage (needs Graphviz: `brew install graphviz`)
    python notebooks/diagrams/build_diagrams.py
    python notebooks/diagrams/build_diagrams.py --embed    # also refresh the diagram cell of each notebook

@par Output
    notebooks/diagrams/pipeline_<notebook>.svg
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOTEBOOKS = HERE.parent

## @brief Notebook file -> ids of the highlighted node(s).
HIGHLIGHT = {
    "R1/R1-task_breakdown.ipynb": ["R1D"],
    "R2/R2_data_split_audit.ipynb": ["IDX"],
    "R2/R2_audio_quality.ipynb": ["QA"],
    "R2/R2_acoustic_features.ipynb": ["FEAT"],
    "R2/R2_logmel_pca.ipynb": ["MEL", "PCA"],
    "R2/R2_metadata_feature_selection.ipynb": ["SEL"],
    "R2/R2_clustering.ipynb": ["CLU"],
    "R3/R3_decision_tree.ipynb": ["DT"],
    "R3/R3_random_forest.ipynb": ["RF"],
    "R3/R3_logistic_regression.ipynb": ["LR"],
    "R3/R3_naive_bayes.ipynb": ["NB"],
    "R3/R3_svm.ipynb": ["SVM"],
    "R3/R3_evaluation.ipynb": ["EVAL"],
    "R4/R4_cnn.ipynb": ["CNN"],
    "R4/R4_cnn_ablation.ipynb": ["ABL"],
    "R4/R4_metadata_mlp.ipynb": ["MLP"],
    "R4/R4_evaluation.ipynb": ["NNEVAL"],
}

## @brief Node id -> (title, detail lines, shape).
NODES = {
    "R1D": ("R1 design docs", ["Problem · Dataset · Audio processing", "Feature design · Evaluation protocol"], "box"),
    "RAW": ("Raw MERGE data", [], "cylinder"),
    "IDX": ("Data indexing and split audit", ["data_index.py · build manifest", "data_genre_split.py"], "box"),
    "MAN": ("manifest.csv", [], "cylinder"),
    "QA": ("Audio standardisation and quality audit", ["audio_loader.py", "audio_quality.py"], "box"),
    "FEAT": ("Handcrafted acoustic features", ["audio_features.py"], "box"),
    "MEL": ("log-Mel spectrograms", ["logmel_spectrogram.py"], "box"),
    "PCA": ("PCA exploration", ["pca_analysis.py"], "box"),
    "CLU": ("Clustering", ["clustering_analysis.py"], "box"),
    "SEL": ("Metadata encoding and feature selection", ["metadata_selection.py"], "box"),
    "DT": ("Decision Tree", ["baseline_decision_tree.py"], "box"),
    "RF": ("Random Forest", ["baseline_random_forest.py"], "box"),
    "LR": ("Logistic Regression", ["baseline_logistic_regression.py"], "box"),
    "NB": ("Gaussian Naive Bayes", ["baseline_naive_bayes.py"], "box"),
    "SVM": ("RBF SVM", ["baseline_svm.py"], "box"),
    "EVAL": ("Unified classical ML evaluation", ["baseline_evaluation.py", "val metrics · confusion · common errors"], "box"),
    "CNN": ("Log-Mel 2D CNN", ["nn_cnn.py · nn_common.py"], "box"),
    "ABL": ("CNN augmentation and class-weight ablation", ["nn_cnn_ablation.py"], "box"),
    "MLP": ("Metadata MLP (M0 and M1)", ["nn_metadata_mlp.py"], "box"),
    "NNEVAL": ("Unified neural network evaluation", ["nn_evaluation.py", "seeds · training curves · errors"], "box"),
    "FINAL": ("Final cross-model evaluation", ["nn_evaluation.py --integration-test", "frozen configurations · one test run · R3 against R4"], "box"),
}
INSIDE_R3 = ["DT", "RF", "LR", "NB", "SVM", "EVAL"]
R3_MODELS = ["DT", "RF", "LR", "NB", "SVM"]
INSIDE_R4 = ["CNN", "ABL", "MLP", "NNEVAL"]
INSIDE_R2 = ["IDX", "MAN", "QA", "FEAT", "MEL", "PCA", "CLU", "SEL"]
EDGES = [("RAW", "IDX"), ("IDX", "MAN"), ("MAN", "QA"), ("QA", "FEAT"), ("QA", "MEL"), ("MAN", "SEL"),
         ("FEAT", "SEL"), ("FEAT", "PCA"), ("FEAT", "CLU")]
EDGES += [("SEL", m) for m in R3_MODELS] + [(m, "EVAL") for m in R3_MODELS]
EDGES += [("MEL", "CNN"), ("MEL", "ABL"), ("SEL", "MLP"), ("CNN", "NNEVAL"), ("ABL", "NNEVAL"), ("MLP", "NNEVAL"), ("EVAL", "FINAL"), ("NNEVAL", "FINAL")]


def esc(text: str) -> str:
    """@brief Escape text for a Graphviz HTML-like label."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def to_dot(highlight: list[str]) -> str:
    """@brief Build the Graphviz source of the diagram.

    @param highlight  Node ids drawn in yellow.
    @return DOT text.
    """
    out = ['digraph pipeline {',
           '  rankdir=LR; compound=true; bgcolor="white"; pad=0.25; nodesep=0.28; ranksep=0.55;',
           '  node [fontname="Helvetica", fontsize=11, style="rounded,filled", fillcolor="#f1f5f9", color="#94a3b8", fontcolor="#0f172a", margin="0.14,0.08"];',
           '  edge [color="#64748b", arrowsize=0.7];']

    def node(nid: str) -> str:
        title, lines, shape = NODES[nid]
        label = f"<B>{esc(title)}</B>" + "".join(f"<BR/>{esc(l)}" for l in lines)
        style = 'style="filled"' if shape == "cylinder" else 'style="rounded,filled"'
        colours = 'fillcolor="#fde68a", color="#b45309", penwidth=1.6' if nid in highlight else ""
        return f'{nid} [label=<{label}>, shape={shape}, {style}{", " + colours if colours else ""}];'

    out.append(node("R1D")); out.append(node("RAW"))
    out.append('  subgraph cluster_r2 { label=<<B>R2 implementation</B>>; labeljust=l; fontname="Helvetica"; fontsize=12; '
               'style="rounded,filled"; fillcolor="#ffffff"; color="#cbd5e1";')
    out += ["    " + node(n) for n in INSIDE_R2]
    out.append("  }")
    out.append('  subgraph cluster_r3 { label=<<B>R3 baselines (75 acoustic features + selected metadata)</B>>; labeljust=l; fontname="Helvetica"; fontsize=12; '
               'style="rounded,filled"; fillcolor="#ffffff"; color="#cbd5e1";')
    out += ["    " + node(n) for n in INSIDE_R3]
    out.append("  }")
    out.append('  subgraph cluster_r4 { label=<<B>R4 neural networks (log-Mel spectrograms + metadata)</B>>; labeljust=l; fontname="Helvetica"; fontsize=12; '
               'style="rounded,filled"; fillcolor="#ffffff"; color="#cbd5e1";')
    out += ["    " + node(n) for n in INSIDE_R4]
    out.append("  }")
    out.append(node("FINAL"))
    out += [f"  {a} -> {b};" for a, b in EDGES]
    out.append('  R1D -> IDX [style=dashed, lhead=cluster_r2, label=<<I>design basis</I>>, fontname="Helvetica", fontsize=10, fontcolor="#475569"];')
    out.append("}")
    return "\n".join(out)


def build(name: str, highlight: list[str]) -> Path:
    """@brief Write the .svg file of one notebook (the DOT source is piped to Graphviz, not kept).

    @param name       Output stem, for example pipeline_R2_audio_quality.
    @param highlight  Node ids drawn in yellow.
    @return Path of the SVG.
    """
    svg = HERE / f"{name}.svg"
    subprocess.run(["dot", "-Tsvg", "-o", str(svg)], input=to_dot(highlight).encode("utf-8"), check=True)
    return svg


def embed(notebook: Path, svg: Path) -> None:
    """@brief Replace the Mermaid block (or an earlier embedded diagram) of a notebook by the SVG attachment.

    The SVG is stored as a markdown cell attachment, so the notebook is self-contained
    and renders in Jupyter, VS Code and GitLab.

    @param notebook  Notebook path.
    @param svg       SVG file to embed.
    """
    nb = json.loads(notebook.read_text(encoding="utf-8"))
    payload = base64.b64encode(svg.read_bytes()).decode("ascii")
    image = f"![Pipeline diagram: this notebook's part is highlighted in yellow](attachment:{svg.name})"
    pattern = re.compile(r"```mermaid\n.*?```|!\[Pipeline diagram[^\n]*\]\(attachment:[^)]*\)|<!-- pipeline diagram:[^>]*-->", re.S)
    for cell in nb["cells"]:
        if cell["cell_type"] != "markdown":
            continue
        text = "".join(cell["source"])
        if pattern.search(text):
            cell["source"] = pattern.sub(lambda m: image, text, count=1).splitlines(keepends=True)
            cell["attachments"] = {svg.name: {"image/svg+xml": payload}}
            break
    else:
        # No placeholder yet: append the diagram to the cell holding section 1 (else the title cell).
        md = [c for c in nb["cells"] if c["cell_type"] == "markdown"]
        for cell in [c for c in md if "## 1." in "".join(c["source"])] + md[:1]:
            text = "".join(cell["source"])
            if True:
                cell["source"] = (text.rstrip("\n") + "\n\n" + image).splitlines(keepends=True)
                cell["attachments"] = {svg.name: {"image/svg+xml": payload}}
                break
        else:
            raise SystemExit(f"no diagram cell found in {notebook}")
    notebook.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    """@brief Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--embed", action="store_true", help="also refresh the diagram cell of every notebook")
    args = parser.parse_args()
    for rel, ids in HIGHLIGHT.items():
        if not (NOTEBOOKS / rel).is_file():
            print("skipped (notebook not delivered yet):", rel)
            continue
        svg = build("pipeline_" + Path(rel).stem, ids)
        print("wrote", svg.relative_to(NOTEBOOKS))
        if args.embed:
            embed(NOTEBOOKS / rel, svg)
            print("  embedded in", rel)


if __name__ == "__main__":
    main()
