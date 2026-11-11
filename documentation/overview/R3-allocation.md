# R3: Detailed Task Allocation and Working Rules

| Item | Content |
|---|---|
| Proj | Song emotion recognition from audio spectrograms and metadata |
| Refs | [Master_Plan-v1.2.md](./Master_Plan-v1.2.md); [R1_R2-allocation.md](./R1_R2-allocation.md); [evaluation_protocol.md](../R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md) |
| Date | 07/11/2026 |
| Members | Yuwei, Liangkun, Kaiyuan, Guandu, Yiheng |

## 1. Principles and Requirements for the Allocation

R3 is the baseline training and evaluation requirement of the Coursework:

- **R3:** Train at least three machine learning models from Decision Trees, Naive Bayes, Linear Models, Perceptron, k-Nearest Neighbours and ensemble combinations of these; evaluate and compare them with appropriate metrics and justify the choice; for Decision Trees, discuss their practical applications for the chosen topic.
- **Inputs:** the 75 handcrafted acoustic features, a tabular dataset derived from the audio (classic models are not run on spectrograms). The teacher supports using one dataset with several modalities.
- **Models (unchanged from the master plan):** Decision Tree, Gaussian Naive Bayes, Logistic Regression and RBF SVM are required; kNN and Random Forest are optional. Decision Tree, Naive Bayes and Logistic Regression are on the teacher's list, so the minimum of three is met; RBF SVM is an extra reference to the original MERGE paper.

The five tasks are independent and run **in parallel**; nobody needs another member's result to finish their own. Every member trains their model(s) on the train split, selects settings on the validation split from a grid that is declared in advance (this document), and hands over a frozen configuration and validation results. **After all five tasks are done, Yuwei integrates them**, runs the test evaluation once, and writes the combined results (section 11), in the same way as for R1 and R2.

## 2. Allocation Overview

| Member | R3 task | Models | Stage folder | Status |
|---|---|---|---|---|
| Guandu | Tree-based models | Decision Tree (required); Random Forest (optional) | `r3_decision_tree/`, `r3_random_forest/` | Done, merged |
| Kaiyuan | Linear model | Logistic Regression, with the feature-selection variants | `r3_logistic_regression/` | Done, merged |
| Liangkun | Probabilistic and instance-based models | Gaussian Naive Bayes (required); kNN (optional) | `r3_naive_bayes/`, `r3_knn/` | GNB done, merged; kNN completed by Yuwei at integration |
| Yuwei | Kernel model; prerequisites before kick-off; integration after all tasks | RBF SVM, and the comparison with the MERGE paper | `r3_svm/`, `r3_*/`, README, plan | Done (11/11/2026) |
| Yiheng | Evaluation and cross-model analysis tooling | none (consumes the others' predictions) | `r3_evaluation/` | Done, merged; bootstrap intervals, paired tests and the test interface added at integration |

Paths below are relative to `documentation/` unless they start with `scripts/`, `notebooks/` or `data/`. R3 documents and results are in `R3-Baseline_Training_and_Evaluation_Experiments/`; every stage keeps hand-written `design.md` / `summary.md` documents next to a generated `results/` folder, as in R2.

Yuwei's prerequisites (finished before the five tasks start):

- [x] `scripts/baseline_common.py` and its tests (`scripts/tests/test_baseline_common.py`): the shared interface of section 8.
- [x] `.gitignore` exceptions for the R3 result figures (the current rule only lets R2 figures through).
- [x] The empty stage folders and `notebooks/R3/`, so that nobody creates folders by hand.
- [x] The result templates in `r1_evaluation/templates/` updated to the final R3 model list and to the identifying columns `model, feature_set, split, seed`.

## 3. Guandu: Tree-Based Models

### R3: Decision Tree

- [x] Train a Decision Tree on the `none` and `low_variance` feature sets and select the settings by validation Macro-F1 from this grid: `criterion` ∈ {gini, entropy}; `max_depth` ∈ {3, 5, 8, 12, None}; `min_samples_leaf` ∈ {1, 5, 20}; `ccp_alpha` ∈ {0, 0.001, 0.005, 0.01}. Seeds 42, 43, 44 (tie-breaking in splits).
- [x] Study overfitting as in the lectures: train and validation Macro-F1 against `max_depth`, and against the share of the training set used (30%, 60%, 100%), always scored on validation.
- [x] Interpret the tree: plot a shallow tree (depth at most 4), list the most used features, and describe how Q3 and Q4 are separated.
- [x] Write the practical applications of decision trees for song emotion recognition (the Coursework requires this discussion), including their limits (instability, high variance).

### R3: Random Forest (optional)

- [x] Train a Random Forest with `n_estimators` ∈ {200, 500}, `max_features` ∈ {sqrt, 0.3}, `min_samples_leaf` ∈ {1, 3}, `max_depth` = None; seeds 42, 43, 44.
- [x] Report the variable importance (impurity and permutation importance scored on validation) and compare the forest with the single tree (variance reduction by bagging).

### Deliverables

- `scripts/baseline_decision_tree.py`, `scripts/baseline_random_forest.py`; `scripts/configs/baseline_decision_tree.yaml`, `baseline_random_forest.yaml`; tests `scripts/tests/test_baseline_decision_tree.py`, `test_baseline_random_forest.py`
- `r3_decision_tree/design.md`, `summary.md`, `results/`; `r3_random_forest/design.md`, `summary.md`, `results/`
- `notebooks/R3/R3_decision_tree.ipynb`, `R3_random_forest.ipynb`

### Acceptance Criteria

- [x] The grid and the feature sets are written in `design.md` before the first run and are not changed afterwards.
- [x] Only train and validation data are read; the frozen configuration is delivered.
- [x] Results are written by the shared `ResultWriter` in the template format.
- [x] The overfitting analysis and the practical-applications discussion are in `summary.md`.

## 4. Kaiyuan: Linear Model

### R3: Logistic Regression

- [x] Train a Logistic Regression on the three feature sets `none`, `low_variance` and `mutual_information` (this settles the open question of R2 whether filtering helps a classifier) with `C` ∈ {0.01, 0.1, 1, 10, 100}, L2 penalty, `lbfgs` solver, `max_iter` = 10000, `class_weight` ∈ {None, balanced}; every fit must converge.
- [x] Compare the multinomial (softmax) model with one-vs-rest, as taught in the multi-class lecture.
- [x] Interpret the coefficients per quadrant: the ten features with the largest absolute weight for each class, and what they say about arousal against valence.
- [x] Compare the validation Macro-F1 with the fixed Logistic Regression of R2 (0.627 in train cross-validation) and explain the differences in setup.

### Deliverables

- `scripts/baseline_logistic_regression.py`; `scripts/configs/baseline_logistic_regression.yaml`; `scripts/tests/test_baseline_logistic_regression.py`
- `r3_logistic_regression/design.md`, `summary.md`, `results/`
- `notebooks/R3/R3_logistic_regression.ipynb`

### Acceptance Criteria

- [x] Grid and feature sets are declared before the first run.
- [x] Convergence of every fit is reported; the selected setting and its validation scores are in the frozen configuration.
- [x] The comparison of the three feature sets and of softmax against one-vs-rest is in `summary.md`.
- [x] Only train and validation data are read.

## 5. Liangkun: Probabilistic and Instance-Based Models

### R3: Gaussian Naive Bayes

- [x] Train a Gaussian Naive Bayes on the `none`, `low_variance` and `mutual_information` feature sets with `var_smoothing` ∈ {1e-9, 1e-8, …, 1e-1} (nine values) and priors ∈ {empirical, uniform}.
- [x] Check the assumptions with the R2 analysis: per-class skewness of the features and the correlation structure (spectral shape and MFCC redundancy), and explain how they affect a model that assumes independent Gaussian features.
- [x] Optional: run it on the R2 PCA components fitted on train, to show the effect of decorrelation.

### R3: kNN (optional)

> Completed by Yuwei at integration (11/11/2026), because the kNN stage was not delivered: `scripts/baseline_knn.py`, `r3_knn/` and `notebooks/R3/R3_knn.ipynb` follow the grid below.

- [x] Train kNN with `k` ∈ {3, 5, 11, 21, 41}, `weights` ∈ {uniform, distance}, Euclidean distance, on the three feature sets (the arrays are standardised, which kNN needs).
- [x] Discuss distance behaviour in 75 dimensions and compare 75, 67 and 30 features.

### Deliverables

- `scripts/baseline_naive_bayes.py`, `scripts/baseline_knn.py`; `scripts/configs/baseline_naive_bayes.yaml`, `baseline_knn.yaml`; tests `scripts/tests/test_baseline_naive_bayes.py`, `test_baseline_knn.py`
- `r3_naive_bayes/design.md`, `summary.md`, `results/`; `r3_knn/design.md`, `summary.md`, `results/`
- `notebooks/R3/R3_naive_bayes.ipynb`, `R3_knn.ipynb`

### Acceptance Criteria

- [x] Grids and feature sets are declared before the first run.
- [x] The assumption check is quantitative (numbers or figures), not only a statement.
- [x] Results are written by the shared `ResultWriter`; frozen configurations are delivered.
- [x] Only train and validation data are read.

## 6. Yuwei: Kernel Model

### R3: RBF SVM

- [x] Train an RBF SVM (`SVC`) on the `none` and `low_variance` feature sets with `C` ∈ {0.1, 1, 10, 100} and `gamma` ∈ {scale, 0.001, 0.01, 0.1}.
- [x] Report the number of support vectors, and the training and prediction time (the SVM is the most expensive R3 model).
- [x] Compare with the original paper (handcrafted features with an RBF SVM, F1 70.12% on MERGE Audio Complete) as context only; state the differences (about 1,700 specialised features and ReliefF in the paper, 75 features here) and do not claim a reproduction.
- [x] State clearly that the RBF SVM is an extra reference outside the teacher's list.

### Deliverables

- `scripts/baseline_svm.py`; `scripts/configs/baseline_svm.yaml`; `scripts/tests/test_baseline_svm.py`
- `r3_svm/design.md`, `summary.md`, `results/`
- `notebooks/R3/R3_svm.ipynb`

### Acceptance Criteria

- [x] Grid and feature sets are declared before the first run.
- [x] Compute cost is recorded in the template format.
- [x] The paper comparison lists the differences in setup.
- [x] Only train and validation data are read; the frozen configuration is delivered.

## 7. Yiheng: Evaluation and Cross-Model Analysis Tooling

### R3: Evaluation Tooling

- [x] Implement `scripts/baseline_evaluation.py`, which reads the `results/predictions.csv` files of all `r3_*` stages and writes the combined tables of the evaluation protocol: overall metrics, per-class metrics, confusion matrices (raw and row-normalised), and the compute-cost table.
- [x] Q3 and Q4 analysis: counts and proportions of the Q3-to-Q4 and Q4-to-Q3 errors for every model.
- [x] Error overlap: using Song-ID aligned predictions, show whether different models fail on the same songs.
- [x] The two duplicate sensitivity checks: validation metrics without the 4 validation songs that have a copy in another split, and (at integration) test metrics without the 2 test songs whose copy is in validation; the Song IDs come from `duplicate_review.csv` (`cross_split = True`).
- [x] Artist-overlap check: metrics for songs whose artist also appears in train against the others (Artist is used for analysis only, never as a model input).
- [x] Figures: the validation Macro-F1 of all models with the spread over seeds, and the confusion-matrix heatmaps.
- [x] Develop and test everything on synthetic predictions that follow `predictions_template.csv`; the real predictions arrive when the other members merge.

### Deliverables

- `scripts/baseline_evaluation.py`; `scripts/configs/baseline_evaluation.yaml`; `scripts/tests/test_baseline_evaluation.py`
- `r3_evaluation/design.md`, `summary.md`, `results/`
- `notebooks/R3/R3_evaluation.ipynb`

### Acceptance Criteria

- [x] The metrics follow `evaluation_protocol.md` exactly (class order Q1–Q4, `zero_division=0`, Macro-F1 primary, Balanced Accuracy as the mean of class recalls).
- [x] A test with hand-computed values checks every metric.
- [x] The script runs without the test split and takes test predictions only when Yuwei passes them at integration.
- [x] The sensitivity checks record the excluded Song IDs and the revised sample counts.

## 8. Shared Interfaces and Dependencies

| Shared artefact | Provider | Users | Convention | Location |
|---|---|---|---|---|
| Manifest | R2 | all | Song ID, labels, file paths, official split | `data/processed/index/manifest.csv` |
| Feature arrays | R2 | all models | Train-fitted `none` / `low_variance` / `mutual_information` variants, classes Q1–Q4 = 0–3, aligned by `song_id` | `data/processed/metadata_selection/acoustic_<method>_{train,validation}.npz` |
| Recording-grouped folds | R2 | all models | Any cross-validation inside train uses these folds, so duplicate recordings stay together | `r2_metadata_selection/results/cv_folds.csv` |
| Shared module | Yuwei | all models, evaluation | `load_split(feature_set, split, scaled=True)` (train and validation only; `scaled=False` gives original units), `grouped_cv_splits(song_id)`, `evaluate(y_true, y_pred)`, `ResultWriter(out_dir).add_run(...)` / `.save()` for the five result files, `timer()`; constants `CLASSES`, `FEATURE_SETS`, `SEEDS` | `scripts/baseline_common.py` |
| Result templates | R1 | all models, evaluation | Five CSV formats of the protocol | `r1_evaluation/templates/` |
| Predictions | each member | evaluation | `song_id, split, y_true, y_pred, model, seed, config_id` for validation | `r3_<stage>/results/predictions.csv` |
| Frozen configuration | each member | Yuwei | Selected settings, feature set, seeds, `frozen: true` once delivered | `scripts/configs/baseline_<model>.yaml` |

Class order is Q1, Q2, Q3, Q4 everywhere. The arrays are restored on a fresh clone by `python scripts/run_pipeline.py` (step `metadata_cache`); the module does not load the `*_test.npz` files.

## 9. Working Rules for Every Member

These rules keep the repository in the structure agreed in R1 and R2. If a rule does not fit your case, ask Yuwei before you break it.

### 9.1 Branches and commits

- **Nobody commits or pushes directly to `main`.** Create your own branch from the latest `main` (`feat/r3-<stage>`, for example `feat/r3-decision-tree`), commit and push only to that branch, and bring your work into `main` only through a merge request. Never force-push and never rewrite a branch someone else uses.
- Commits follow Conventional Commits: `type(scope): subject`, imperative, lower case, no final full stop, at most 72 characters; `feat`, `fix`, `docs`, `refactor`, `test` or `chore`; explain *why* in the body when it is not obvious. One logical change per commit, for example `feat(r3): add decision tree baseline` and `docs(r3): document the decision tree design`.
- Before opening the merge request run `git fetch origin && git rebase origin/main`, then check section 9.9. Open the merge request from your branch into `main`, set Yuwei as the **reviewer**, and tick the checklist in its description. **Yuwei reviews and merges every merge request**; you do not approve or merge your own, and you do not merge anyone else's. If the owner asks for changes, add commits to the same branch and push again.

### 9.2 What you may change

- You may create or edit **only** the files of your own task: `scripts/baseline_<model>.py`, `scripts/configs/baseline_<model>.yaml`, `scripts/tests/test_baseline_<model>.py`, `notebooks/R3/R3_<model>.ipynb` and `R3-.../r3_<model>/`.
- You may **not** edit: anything in `data/`; the R1 and R2 scripts, configs, tests and documents; `scripts/baseline_common.py` and `scripts/run_pipeline.py`; `requirements.txt`; `README.md`; `documentation/overview/`; `.gitignore`; `data/checksums.md5`; the result templates. If one of them has to change, tell Yuwei, who changes it in a separate commit.
- Do not move, rename or delete files that already exist, and do not create new top-level folders.

### 9.3 Names and layout

- Scripts are flat in `scripts/` and named `baseline_<model>.py`; configs `baseline_<model>.yaml`; tests `test_baseline_<model>.py`; notebooks `R3_<model>.ipynb`; stage folders `r3_<model>/`, each with `design.md`, `summary.md` and a generated `results/` folder. Names are lower case with underscores.
- Generated files go only to your own `results/` folder; nothing is written to `data/`, to the repository root or outside the repository.

### 9.4 Documents

- English. The header is a table with `Owner`, `Date`, `Code`, `Config`, `Refs`; then `---`; then numbered sections (`## 1.`, `### 1.1`). Dates are `DD/MM/YYYY`. Links are relative and must resolve.
- `design.md` states the method, the feature sets and the **grid declared before the first run**. `summary.md` states the validation results, the interpretation and the limitations, with every number taken from `results/`.
- No temporary member letters (A–E) and no personal notes in the documents.

### 9.5 Scripts, configs and tests

- Every script starts with a docstring (`@brief`, `@par Usage`, `@par Outputs`) and an `Author:` line, and is run from the repository root. Functions have docstrings.
- Every parameter lives in the YAML config, which has a `version` key; do not hard-code settings or paths. Find the repository root with `Path(__file__).resolve().parents[1]`; never write an absolute path.
- Results must be reproducible: fixed seeds, no dependence on the machine or the time of the run, floats rounded to 6 decimals in saved files.
- Use the shared `evaluate` and `ResultWriter`; do not re-implement the metrics.
- Tests use small synthetic data and need no dataset. `python -m unittest discover -s scripts/tests -p "test_*.py"` must pass.

### 9.6 Notebooks

- One notebook per stage in the 8-section format of the R2 notebooks (goal and position, method, how to reproduce, environment setup, results, conclusions, limitations, deliverables) and the `Item | Content` header table.
- A notebook only reads and displays results saved by the script; it does not train. Leave the pipeline diagram to Yuwei, who adds it at integration with `notebooks/diagrams/build_diagrams.py`.
- Run it top to bottom in a Jupyter kernel with the `.venv` interpreter and commit it **with its outputs**, without errors, warnings or absolute paths (print `ROOT.name`, not `ROOT`). Keep figures small (PNG, dpi 130).

### 9.7 Data, size and dependencies

- Never commit `data/raw`, `.venv`, `review_evidence/`, model binaries (`.joblib`, `.pkl`) or any file larger than 1 MB; one push must stay under 5 MB (the GitLab limit), so push early and in small commits.
- Do not install or add packages. The environment is `requirements.txt` as it is; if something is missing, ask Yuwei, who pins the version.
- Do not commit generated files outside your `results/` folder, and do not rerun or edit another stage's results.

### 9.8 Test split and frozen configurations

- **Nobody except Yuwei uses the test split.** The shared module does not return test data, and test labels must not be read, plotted or used for any decision.
- Select settings only on validation Macro-F1, from the grid declared in your `design.md`. Any change to the grid after seeing results needs Yuwei's approval and a note in `design.md`.
- When you are done, set `frozen: true` in your config. After that Yuwei evaluates the frozen configuration on test exactly once; do not tune again.

### 9.9 Checks before a merge request

- [ ] `python -m unittest discover -s scripts/tests -p "test_*.py"` passes.
- [ ] Your script runs from the repository root and reproduces your `results/`.
- [ ] `python scripts/run_pipeline.py --verify` still reports all checksums matching (your work must not change R2 outputs).
- [ ] The notebook runs without errors and has no absolute paths.
- [ ] Links in your documents resolve; dates are `DD/MM/YYYY`; no files outside your own paths changed (`git diff --stat origin/main` shows only your files).
- [ ] No test data was used, the commit messages follow Conventional Commits, and nothing was committed to `main` directly.

### 9.10 When something goes wrong

- If a push is rejected, do `git fetch origin && git rebase origin/main` and push again; do not use `--force`.
- If you find a bug in a shared file or in an R1/R2 result, do not fix it yourself: report it to Yuwei with the file, the command and the output.
- If a decision is not covered by the protocol, ask first and write the answer into your `design.md`.

## 10. Implementation Order

Planned order (Week 9, w/c 09/11/2026):

1. **By 08/11/2026:** Yuwei finishes the prerequisites of section 2 and tells everyone that the five tasks can start.
2. **09/11/2026:** each member creates their branch, writes `design.md` with the grid and the feature sets, and commits it before the first run.
3. **09–12/11/2026:** all five tasks run in parallel: scripts, tests, validation results, interpretation, notebook. Yiheng builds the evaluation tooling on synthetic predictions; the others use the shared module.
4. **By 12/11/2026:** each member sets `frozen: true` and opens a merge request with Yuwei as reviewer.
5. **13/11/2026:** Yuwei integrates (section 11).

Each member should clearly document the inputs, outputs, parameters, how to run and the limitations of their own stage.

## 11. Integration by Yuwei

After all five merge requests are ready, Yuwei:

- [x] Reviews and merges the merge requests one by one (stages first, evaluation tooling last), rebasing and checking `git diff --stat` for stray files.
- [x] Verifies the frozen configurations, runs the test evaluation **once** for all of them, and adds the test predictions to the evaluation tooling.
- [x] Produces the combined tables, confusion matrices and the two sensitivity checks in `r3_evaluation/`, and writes the cross-model summary.
- [x] Adds the pipeline diagram to the R3 notebooks, runs them in a kernel and checks the outputs.
- [x] Updates `README.md` (R3 section, milestones, pipeline table if a step was added), `Master_Plan-v1.2.md` and this document with the final state of each task.
- [x] Runs the unit tests and `python scripts/run_pipeline.py --verify`, refreshes `data/checksums.md5` only if a pipeline output changed on purpose, and pushes. (Done locally on 11/11/2026; the checksums needed no refresh; the push to the remote is pending.)

## 12. R3 Completion Checklist

- [x] At least three models from the teacher's list are trained and evaluated (Decision Tree, Gaussian Naive Bayes, Logistic Regression; plus RBF SVM, and kNN and Random Forest if done).
- [x] Every model has a declared grid, a frozen configuration and validation results in the template format.
- [x] The test split was evaluated once, by Yuwei, after freezing.
- [x] Overall and per-class metrics, confusion matrices and compute cost are reported for all models.
- [x] Q3/Q4 confusion, error overlap between models, artist overlap and the two duplicate sensitivity checks are analysed.
- [x] The practical applications of decision trees are discussed.
- [x] The results are compared with the MERGE paper reference, with the differences in setup stated.
- [x] All code is tested and reproducible, and the documents and notebooks follow the repository format.

## 13. Reference Documents

- [Master plan v1.2](./Master_Plan-v1.2.md), section 7 (R3) and section 10 (evaluation design)
- [Evaluation protocol](../R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md) and the [result templates](../R1-Project_Topic_and_Direction/r1_evaluation/templates/)
- [Feature dictionary](../R2-Data_Analysis_and_Exploration/r2_acoustic_features/feature_dictionary.md) and [feature selection results](../R2-Data_Analysis_and_Exploration/r2_metadata_selection/summary.md)
- [R1_R2-allocation.md](./R1_R2-allocation.md), the allocation of the earlier stages
- F20DL-2026-2027 Group Coursework (PDF, not stored in this repository): p.4 R3.
