# Disclosure of GenAI Use

| Item | Content |
|---|---|
| Date | 19/11/2026 |
| Group | UG-Group-13 |
| Policy | F21DL Coursework Specification Section 8 |
| Scope | Repository code, documentation and report preparation |

---

## 1. Announcement

We used GenAI tools in a limited and responsible manner in accordance with Section 8 of the coursework specification. All technical decisions, experimental designs, analyses and written arguments are the work of ourselves, and every AI-assisted output was reviewed, tested and verified by team members before being accepted into the repository.

## 2. Tools used

- **Claude Code/claude** — assist with the design of the pipeline, coding, reviewing
- **Codex/chatgpt** — similar to claude
- **Antigravity/gemini** — similar to claude, but used mostly as a reviewer helps to check the quality of the deliverables

## 3. Samples (Chinese -> English)

**Sample 1**

* input: "This is our Group 13 coursework repository: `<repository>`; the requirements are in `<Coursework Info>`. Our goal is to predict the emotion of a song from audio features and metadata, and we are currently working on parts R1 and R2. Because the five team members work in parallel, we designed `<task-allocation file>` for the five of them to refer to, but the repository structure now looks very messy. As the main project planner I need to coordinate everyone's work and integrate it; if someone's task was not carried out completely as expected, I need to fill it in and complete it. Now help me tidy up the whole project: following the R1/R2 requirements, integrate the work of the five people into one suitable directory structure instead of leaving it scattered as it is now."
* output: The tool reviewed the repository against the task-allocation file and consolidated the five members' R1/R2 deliverables into one structure (`documentation/`, `scripts/`, `notebooks/`, `data/`), listing what was missing for the project owner to complete.

**Sample 2**

* input: "These flowcharts are not consistent now. Make them uniform, and for each notebook highlight its own part in yellow."
* output: The tool replaced the separate diagrams with one shared pipeline flowchart in all R1 and R2 notebooks, with only the notebook's own stage highlighted in yellow (later exported as an SVG and embedded, see Sample 4).

**Sample 3**

* input: "`configs/` currently has 3 yaml files and 1 json file. Change the json into yaml so that they are uniform, then improve the comments of these four files in one Doxygen-style standard, and add one line at the top of each file saying who is responsible for it."
* output: The tool converted the JSON configuration to YAML, rewrote the comments of the four files in one Doxygen-style format and added a header with the stage and the person responsible; the files were later renamed consistently.

**Sample 4**

* input: "There is a small bug: because of the Jupyter notebook version on GitLab the Mermaid flowchart cannot be previewed (Markdown displays it fine), so I suggest replacing the Mermaid part of the notebooks with an exported SVG."
* output: The tool wrote `notebooks/diagrams/build_diagrams.py`, which renders the pipeline diagram with Graphviz and embeds it as an SVG attachment in every notebook, so that the diagram displays in GitLab's notebook viewer.

**Sample 5**

* input: "Please remove kNN, it is no longer needed."
* output: The tool removed the kNN stage folder (design document and results) and its rows and references in the unified baseline evaluation, then regenerated the evaluation tables and figures, so that the five remaining models are compared together.

**Sample 6**

* input: "The notebooks contain many input and output directory addresses; change them all into the kind that can be clicked to jump to the target."
* output: The tool turned the Code, Config, Input and Output fields in the header tables of the R3 notebooks into clickable relative links; after a follow-up (use the real address as the link text) the links show the plain path.

**Sample 7**

* input: "Change the epoch to 100 and the patience to 10."
* output: The tool changed the upper limit of the training epochs to 100 and the early-stopping patience to 10 in the shared settings file `scripts/configs/nn_common.yaml` (recorded as set on 12/11/2026, before any training run).

**Sample 8**

* input: "I changed the directory structure of the `scripts/` code. Check whether it affects the other parts of R4 and whether they have been updated accordingly."
* output: The tool checked the R4 scripts, configurations, tests and notebooks for old paths, confirmed the imports and the plan printed by `nn_run_all.py --dry-run`, and corrected four old paths in the R4 documents.

**Sample 9**

* input: "I made some minor adjustments to the repository documentation — please review the changes and check whether there are any remaining issues."
* output: The tool reviewed the `git diff`, ran checks confirming zero broken Markdown links and that the R1–R4 overview paragraphs in `README.md` stayed within the 100-word limit, and flagged two minor issues in the R4 run book (a comma splice and an outdated header date).
