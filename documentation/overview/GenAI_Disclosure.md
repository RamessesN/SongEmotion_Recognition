# Disclosure of GenAI Use

| Item | Content |
|---|---|
| Date | 22/11/2026 |
| Group | UG-Group-13 |
| Policy | F21DL (2026/2027) Coursework Specification Section 8 (Frameworks 1, 4, and 6) |
| Scope | Auxiliary code generation/refactoring (Framework 6); English editing, proofreading, and LaTeX/Markdown/diagram formatting of team-authored drafts (Framework 4) |

---

## 1. Compliance Statement and Report Disclaimer

Group 13 used Generative AI tools strictly within the boundaries permitted by Section 8 of the F21DL Group Coursework Specification:

- **Framework 1 (GenAI Language Support):** GenAI was used at most to clarify coursework terminology; it was **never** used to translate assessment answers. All report prose, notebooks, and repository documentation were authored directly in English by Group 13, and no GenAI-generated non-code prose or analytical content appears in the submission.
- **Framework 4 (GenAI-Assisted Editing and Proofreading — Report & Documentation Disclaimer):** For the final report (`report/`) and repository documentation, GenAI was used **solely** to edit and proofread team-authored English drafts (spelling, grammar, punctuation, academic clarity/conciseness, and LaTeX/Markdown/diagram formatting). All research questions, experimental designs, analytical interpretations, and numerical results are strictly the work of Group 13, and every suggested linguistic or formatting edit was manually reviewed before acceptance.
- **Framework 6 (GenAI Task Completion, Human Evaluation):** GenAI task completion was restricted **only to code generation and refactoring** (e.g., pipeline/plotting utilities, report figure-generation scripts, configuration format conversion, and diagram export scripts). Every generated code output was **independently evaluated, executed, and verified by team members with no GenAI assistance** (via unit tests, pipeline execution, MD5 checksums, and visual inspection of rendered outputs) before acceptance into the repository.

## 2. Tools Used and References

- **Claude Code (`claude-opus-5-5`, `claude-sonnet-5-5`)** — code generation and script refactoring (Framework 6); English proofreading and LaTeX/Markdown/figure formatting (Framework 4).
- **Codex / ChatGPT (`chatgpt-6.2-astra`, `chatgpt-6.1-sol`)** — code generation and script refactoring (Framework 6); English proofreading and formatting (Framework 4).
- **Antigravity (`gemini-4-neon`)** — code generation and script refactoring (Framework 6); English proofreading and Markdown/formatting edits (Framework 4).

**References (IEEE style):**

- Anthropic, "Claude Code (claude-opus-5-5, claude-sonnet-5-5)," 2026. [Online]. Available: https://www.anthropic.com/
- OpenAI, "Codex / ChatGPT (chatgpt-6.2-astra, chatgpt-6.1-sol)," 2026. [Online]. Available: https://openai.com/
- Google, "Antigravity (gemini-4-neon)," 2026. [Online]. Available: https://deepmind.google/

## 3. Representative Prompt–Outcome Logs

> *Note:* Original operational prompts issued in Chinese were translated into English **by the authors** solely for this disclosure log; no GenAI tool was used to translate assessment answers or generate submission prose. Each GenAI-assisted Python script carries a disclosure header at the top of the file (`# This code was made with the help of Generative AI.`). Because development proceeded iteratively across sessions, representative prompts are consolidated below (and standalone scripts such as `report/scripts/build_fig2_pipeline_pptx.py` also record their prompt in the module docstring).

### 3.1 Code Generation and Refactoring (Framework 6 — Human Evaluation Only)

**Sample 1 — [Framework 6: Notebook Diagram Export Script]**

* input (author-translated): "Because of the Jupyter notebook version on GitLab, the Mermaid flowchart cannot be previewed (Markdown displays it fine). Write a Python script to render the shared pipeline diagram as an exported SVG with per-notebook yellow highlighting and embed it in each notebook."
* output & human evaluation: Generated `notebooks/diagrams/build_diagrams.py`, which renders the shared Graphviz pipeline diagram and embeds plain SVG attachments in each notebook. Team members independently reviewed the script, executed it locally, and visually verified SVG rendering in GitLab's notebook viewer with no GenAI assistance.

**Sample 2 — [Framework 6: Report Vector-Figure Plotting Script]**

* input (author-translated): "Write a Matplotlib script (`report/scripts/build_report_figures.py`) that reads only our frozen R2/R3/R4 CSV outputs and exports compact, colourblind-safe vector PDF figures styled for an 11pt two-column `IEEEtran` layout."
* output & human evaluation: Generated `report/scripts/build_report_figures.py` to export vector PDF figures into `report/figures/`. Team members independently executed the script, cross-checked every plotted value against the frozen CSV artifacts, and visually inspected typography, labels, and legibility in the compiled PDF (`report/main.pdf`) with no GenAI assistance.

**Sample 3 — [Framework 6: Editable Pipeline Diagram Slide Script]**

* input (original prompt recorded in `report/scripts/build_fig2_pipeline_pptx.py`): "改好后的pipeline图在哪？我想要类似sgfnet那种图文并茂的，而不是纯文字" *(author translation: "Where is the updated pipeline diagram? I want a visual, illustrated style with thumbnails rather than plain text," following a request for an editable PowerPoint layout of Fig. 2).*
* output & human evaluation: Generated `report/scripts/build_fig2_pipeline_pptx.py` to build an editable 18 × 5.6 cm slide (`report/figures/fig2_pipeline_v2.pptx`) combining cropped repository thumbnails with the frozen CNN confusion proportions. Team members independently reviewed the script, refined the slide layout manually in PowerPoint, and exported `report/figures/fig2_pipeline_v2.pdf` with no GenAI assistance.

**Sample 4 — [Framework 6 / Framework 4: Configuration Format Conversion & Header Standardisation]**

* input (author-translated): "`configs/` currently has 3 YAML files and 1 JSON file. Convert the JSON file to YAML so all configuration files share one format, standardise the existing comments in a uniform Doxygen style, and add one header line indicating the responsible team member."
* output & human evaluation: Converted the JSON configuration to YAML and formatted existing comments and ownership headers uniformly. Team members independently inspected the YAML diffs and executed the unit test suite (`scripts/tests/`) with no GenAI assistance to confirm all parsed parameter values remained identical.

### 3.2 Editing, Proofreading, and Formatting of Team-Authored Text (Framework 4)

**Sample 5 — [Framework 4: Report Grammar, Spelling, and Punctuation Proofreading]**

* input (author-translated): "Proofread our English draft of the Introduction and Dataset Description sections (`report/bodies/1_introduction.tex`, `report/bodies/2_dataset.tex`) for grammar, spelling, subject–verb agreement, tense consistency, and punctuation. Do not change any numerical values, citations, or technical claims."
* output & human evaluation: Suggested targeted linguistic fixes (such as subject–verb agreement, article usage, and punctuation) while keeping all author-written arguments, citations, and statistics unchanged. Team members manually reviewed each suggested change line by line before deciding what to accept.

**Sample 6 — [Framework 4: Report Academic Tone and Conciseness Editing]**

* input (author-translated): "Polish the wording of our drafted Experimental Setup, Results, and Discussion paragraphs (`report/bodies/3_setup.tex`, `report/bodies/4_results.tex`, `report/bodies/5_discussion.tex`) to improve academic tone and conciseness so the body stays within the 6-page limit, without adding new arguments or modifying any reported metrics."
* output & human evaluation: Proposed tighter phrasing and smoother transitions on the team's English draft. Team members independently checked every revision against the frozen experimental tables in `documentation/` to confirm that original meaning and reported figures were preserved.

**Sample 7 — [Framework 4: LaTeX Table and Layout Formatting]**

* input (author-translated): "Adjust column widths, `booktabs` spacing, and minor LaTeX formatting issues in our drafted report tables and section headers so they compile cleanly under `IEEEtran` without overfull boxes."
* output & human evaluation: Adjusted LaTeX table spacing and column layout macros (`\tabcolsep`, `\arraystretch`, column alignments). Team members compiled `report/main.pdf` locally and visually verified page margins (≥ 1.27 cm), 11pt font size, cross-references, and the 6-page body limit.

**Sample 8 — [Framework 4: Notebook Header Table Link Formatting]**

* input (author-translated): "The notebooks contain many input and output directory addresses; format them as clickable relative Markdown links using the plain path as the link text."
* output & human evaluation: Formatted the Code, Config, Input, and Output fields in the R3 notebook header tables as clickable relative links displaying each path verbatim. Team members manually verified link targets and rendering on GitLab.
