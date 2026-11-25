# Disclosure of GenAI Use

| Item | Content |
|---|---|
| Date | 22/11/2026 |
| Group | UG-Group-13 |
| Policy | F21DL Coursework Specification |
| Scope | Repository code, documentation and report preparation |

---

## 1. Announcement

GenAI only helped with our coding, and some interim documentation for group members to read and understand but not the final deliverables.

Other like technical decisions, experimental designs, analyses, summarised README and final report are made by ourselves, and every AI-assisted output was reviewed, tested and verified by us before merging into the repository.

## 2. Tools used

- **Claude Code/claude**: claude-opus-5-5, claude-sonnet-5-5 — assist with the code implementation
- **Chatgpt**: chatgpt-6.2-astra, chatgpt-6.1-sol — similar to claude
- **Antigravity/gemini**: gemini-4-neon — similar to the above two, but used mostly as a repository quality examiner.

## 3. Samples (Chinese -> English)

**Sample 1**

* input: "There is a small bug: because of the Jupyter notebook version on GitLab the Mermaid flowchart cannot be previewed (Markdown displays it fine). Write a Python script to render one shared pipeline diagram as an exported SVG with each notebook's own stage highlighted in yellow and embed it into each notebook."
* output: The tool wrote `notebooks/diagrams/build_diagrams.py`, which renders the shared pipeline diagram with Graphviz and embeds it as a plain SVG attachment in every notebook. Team members reviewed the script, ran it locally, and verified the rendered diagrams in GitLab's notebook viewer.

**Sample 2**

* input: "`configs/` currently has 3 yaml files and 1 json file. Change the json into yaml so that they are uniform, then format the existing comments of these four files in one Doxygen-style standard, and add one line at the top of each file saying who is responsible for it."
* output: The tool converted the JSON configuration to YAML and formatted the existing comments and ownership headers consistently in `scripts/configs/`. Team members inspected the YAML diffs and ran the unit tests (`scripts/tests/`) to verify that all parsed parameter values were unchanged.

**Sample 3**

* input: "Write Matplotlib plotting scripts that read only our frozen R2/R3/R4 CSV outputs and export compact, colourblind-safe figures (the README summary chart and publication-sized vector PDF figures for the 11pt two-column IEEEtran report)."
* output: The tool generated `scripts/neural/nn_readme_figure.py` and the standalone figure-plotting scripts for the report. Team members ran the scripts locally, checked every plotted value against the frozen CSV outputs, and inspected the rendered figures for legibility.

**Sample 4**

* input: "Where is the updated pipeline diagram? I want a visual, illustrated style with thumbnails rather than plain text." (following a request for an editable PowerPoint layout of Fig. 2 for the report)
* output: The tool generated a `python-pptx` helper script to assemble an editable 18 × 5.6 cm slide combining cropped repository thumbnails with the frozen CNN test confusion proportions. Team members reviewed the script, edited the layout manually in PowerPoint, and exported the final PDF figure.

**Sample 5**

* input: "The notebooks contain many input and output directory addresses; change them all into clickable relative Markdown links using the real address as the link text."
* output: The tool formatted the Code, Config, Input and Output fields in the header tables of the R3 notebooks (`notebooks/R3/`) as clickable relative links displaying each plain path. Team members verified the link targets and rendering on GitLab.

**Sample 6**

* input: "Proofread our English draft of the Introduction and Dataset Description sections of the final report for grammar, spelling, subject–verb agreement, tense consistency, and punctuation. Do not change any numerical values, citations, or technical claims."
* output: The tool suggested targeted grammar, article, and punctuation corrections while leaving all author-written arguments, citations, and statistics unchanged. Team members manually reviewed each suggestion before accepting or rejecting it.

**Sample 7**

* input: "Polish the wording of our drafted Experimental Setup, Results, and Discussion paragraphs to improve academic clarity and conciseness so the main body stays within the 6-page limit, without adding new arguments or changing any reported numbers."
* output: The tool proposed tighter phrasing and smoother transitions on our English draft. Team members checked every edit against the frozen result tables in `documentation/` to ensure the original meaning and reported metrics remained intact.

**Sample 8**

* input: "Adjust column widths, `booktabs` spacing, and minor LaTeX formatting issues in our drafted report tables and section headers so they compile cleanly under `IEEEtran` without overfull boxes."
* output: The tool adjusted LaTeX table spacing and column layout macros (`\tabcolsep`, `\arraystretch`, column alignments). Team members compiled the PDF locally and checked margins, 11pt typography, cross-references, and the 6-page body limit.
