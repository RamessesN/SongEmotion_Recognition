# Metadata MLP: Design

| Item | Content |
|---|---|
| Owner | Kaiyuan ZHANG |
| Date | 08/11/2026 |
| Code | [nn_metadata_mlp.py](../../../scripts/neural/nn_metadata_mlp.py); [nn_common.py](../../../scripts/neural/nn_common.py) |
| Config | [nn_metadata_mlp.yaml](../../../scripts/configs/nn_metadata_mlp.yaml); [shared settings](../../../scripts/configs/nn_common.yaml) |
| Refs | [R4 allocation](../../overview/R4-allocation.md); [evaluation protocol](../../R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md); [metadata results](../../R2-Data_Analysis_and_Exploration/r2_metadata_selection/summary.md) |

---

## 1. Purpose and position

Test whether a small neural network helps on the same safe metadata as linear and
majority-class references. This is an auxiliary modality experiment, independent of
the acoustic CNN. It does not establish that metadata is more objective than audio.
Only 2,490 train and 532 validation songs are used; Yuwei alone evaluates test after
freezing. No test metadata NPZ is loaded, and no train-plus-validation refit occurs.

## 2. Inputs

M0 is exactly Duration_z, ActualYear_z, Duration_missing and ActualYear_missing (4
columns). M1 contains those columns plus the 25 train-vocabulary genre indicators
(29 columns). Styles, Themes, Artist, Title, moods and emotion labels are excluded
from model inputs. `nn_common.load_metadata` selects the columns; the stage also
checks IDs/labels against the train/validation manifest and refuses schema drift.
The stage-local R2 cache is prepared by the Logistic Regression stage, using R2's
existing train-only encoder/selection functions and committed array content hashes.
No shared script, R2 result or committed data file is modified.

## 3. Grid declared before the first run

The shared builder implements Dense(hidden), ReLU, normalisation, Dropout,
Dense(hidden), ReLU, Dense(4 logits). AdamW minimises unweighted cross-entropy.

| Setting | Values |
|---|---|
| Input | M0, M1 |
| Hidden width | 32, 64, 128 |
| Dropout | 0.1, 0.3, 0.5 |
| Normalisation | BatchNorm, LayerNorm |
| Learning rate | 0.001, 0.003 |
| Seeds for every setting | 42, 43, 44 |
| Fixed | weight_decay=0.0001, batch_size=64, max_epochs=200, patience=20 |

There are 36 settings per input, 108 fits per input and **216 neural fits** total.
All use the shared seed, loader, model builder and training loop. Stop on validation
Macro-F1 patience; checkpoint ties retain the earlier epoch. Select a setting
separately for M0 and M1 using the mean best-checkpoint validation Macro-F1 over all
three seeds, rounded to six decimals. Ties prefer fewer trainable parameters, lower
sample SD over seeds, then declared grid order. Never select an individual seed.
Report each seed, the mean and sample SD, and paired M1-minus-M0 differences.

The local runtime budget is two hours, excluding dependency installation. Check the
budget between fits; an interrupted grid is marked incomplete, never frozen, and can
resume only with identical code, input hashes, grid, shared settings and environment.
The detected Windows GPU is used for all neural fits and recorded by its actual name.
The planned RTX 5070 Ti is not assumed to be present. Exact CPU repeatability is
tested synthetically; cross-device numerical identity is not claimed.

## 4. Same-input references

For each input train a multinomial Logistic Regression with C in {0.1, 1, 10},
L2/lbfgs, max_iter=10000, tol=0.0001 and class_weight=None. Select by validation
Macro-F1 rounded to six decimals, breaking ties with smaller C. Every fit must
converge. Use seeds 42, 43, 44 for the delivered reference rows; lbfgs is deterministic,
so their identical scores do not provide independent uncertainty estimates.
ZeroR predicts the training majority class with sklearn DummyClassifier, using the
same inputs and seeds. It never chooses a majority from validation. No additional
scaler is fitted: references and the MLP receive exactly the same R2 encoding.

## 5. Evidence and interpretation

Save the 216-run grid, seed aggregation, all six selected neural runs and matching
references via the shared ResultWriter. Save the selected training curves and run
tables via `nn_common.write_training_tables`. Checkpoints and per-trial recovery
files are ignored local files; notebooks depend only on committed CSV/JSON/PNG.
All tabular metrics are rounded to six decimals. Record train scores at the restored
best checkpoint to describe the train-validation gap. Report Q3/Q4 confusion and
per-class performance without claiming an error's cause from a confusion matrix.

Compare M0 against M1 to quantify the genre-associated gain, and each MLP against
its same-input LR and ZeroR. Duration is full-song length, not the excerpt length;
year and duration may offer weak signals. Genre is a same-source proxy, with known
distribution shifts; the validation result does not establish future test accuracy.
Multiple hyperparameter and epoch choices make selected validation performance
optimistic. There are only three seeds; their SD is descriptive, not a confidence
interval. Compare the available acoustic R3 results as context with an explicit
modality difference, not as an architecture-only experiment.

## 6. Reproduction

From the project root, using the existing pinned requirements and CUDA build:

```text
.venv/Scripts/python.exe scripts/baselines/baseline_logistic_regression.py --prepare-inputs
.venv/Scripts/python.exe scripts/neural/nn_metadata_mlp.py --freeze
.venv/Scripts/python.exe -m unittest discover -s scripts/tests -p "test_*.py"
.venv/Scripts/python.exe scripts/run_pipeline.py --verify
```

The design and immutable definition hashes are saved before the first neural fit.
This local extracted ZIP has no Git history: the snapshot is not a design commit.
Submit on `feat/r4-metadata-mlp` with Yuwei as reviewer; do not directly merge main.
