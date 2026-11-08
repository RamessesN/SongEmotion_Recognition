# Metadata MLP: Validation Results

| Item | Content |
|---|---|
| Owner | Kaiyuan ZHANG |
| Date | 08/11/2026 |
| Code | [nn_metadata_mlp.py](../../../scripts/nn_metadata_mlp.py) |
| Config | [frozen configuration](../../../scripts/configs/nn_metadata_mlp.yaml) |
| Refs | [design.md](./design.md); [selected.json](./results/selected.json); [model_comparison.csv](./results/model_comparison.csv); [integration_notes.md](./integration_notes.md) |

---

## 1. Completed experiment and frozen configurations

All **216 declared neural fits** completed on the NVIDIA GeForce RTX 4060 Laptop GPU,
using 2,490 train songs and 532 validation songs. Both input variants have 36 settings
with seeds 42, 43 and 44. No test NPZ was read or generated. No shared or R2 file was
modified. The configurations are frozen using the mean validation Macro-F1 over all
three seeds; no single seed is selected as the result.

| Input | Columns | Hidden width | Dropout | Norm | Learning rate | Parameters | Best epochs (42/43/44) |
|---|---:|---:|---:|---|---:|---:|---|
| M0 | 4 | 32 | 0.1 | LayerNorm | 0.003 | 1,412 | 9 / 43 / 16 |
| M1 | 29 | 128 | 0.3 | LayerNorm | 0.003 | 21,124 | 18 / 7 / 13 |

Both use AdamW, weight decay 0.0001, batch size 64 and the shared validation-Macro-F1
early stopping rule (maximum 200 epochs, patience 20). Frozen metadata LR settings
are C=10 for M0 and C=1 for M1, with L2/lbfgs and no class weighting.

## 2. Same-input comparison

These are arithmetic means and sample SDs across the three delivered seed rows,
from [model_comparison.csv](./results/model_comparison.csv).

| Input | Model | Validation Macro-F1 mean | Sample SD |
|---|---|---:|---:|
| M0 | Metadata MLP | **0.341851** | 0.008841 |
| M0 | Metadata Logistic Regression | 0.208528 | 0.000000 |
| M0 | ZeroR | 0.103577 | 0.000000 |
| M1 | Metadata MLP | **0.575763** | 0.009504 |
| M1 | Metadata Logistic Regression | 0.534872 | 0.000000 |
| M1 | ZeroR | 0.103577 | 0.000000 |

![Same-input model comparison](results/model_comparison.png)

The MLP improves on its same-input LR reference by **0.133323** for M0 and **0.040891**
for M1 under these declared search budgets. ZeroR uses the training majority, Q4;
its validation accuracy is 139/532, but its Macro-F1 is only 0.103577 because it never
predicts Q1-Q3. The LR and ZeroR scores repeat exactly over seeds because those
algorithms are deterministic here; their zero SD is not evidence of certainty.

The frozen M1 SD computed before rounding individual seed scores is **0.009503** in
selected.json. Recomputing SD from the six-decimal protocol rows yields **0.009504**
in model_comparison.csv. This one-unit final-decimal difference is rounding, not
a different run; both are 0.0095 at four decimals.

## 3. Genre-associated contribution

| Seed | M0 Macro-F1 | M1 Macro-F1 | M1 minus M0 |
|---|---:|---:|---:|
| 42 | 0.336502 | 0.583736 | +0.247234 |
| 43 | 0.352056 | 0.578306 | +0.226250 |
| 44 | 0.336995 | 0.565246 | +0.228251 |

Adding the genre flags is associated with a mean increase of **0.233912** for the
selected models. The gain is positive for every paired seed. The metadata LR also
benefits strongly, so the genre signal is not unique to neural modelling. M0 still
beats ZeroR and is not completely uninformative: duration, year and their missing
flags have some predictive association, but much less than M1. Full-song duration
must not be mistaken for the standardised clip length.

This comparison uses the same grid with separate selection for each input; selected
architectures differ. It estimates a genre-associated predictive gain under that
protocol, not an isolated causal effect of genre. R2 already documents associations
between genre and quadrant and a shift in genre distributions. These same-source
proxies do not make metadata more objective than audio, and no claim about future
test performance is made. Styles, Themes, Artist, Title and emotion descriptors are
not model inputs.

## 4. Training behaviour and class errors

![Selected M0 validation curves](results/training_M0.png)
![Selected M1 validation curves](results/training_M1.png)

At the restored best checkpoints, mean train/validation Macro-F1 is
**0.343763/0.341851** for M0 and **0.681051/0.575763** for M1. The M1 gap of 0.105288
is compatible with greater capacity and overfitting; validation-driven checkpoint
selection limits it but does not remove selection optimism. The six selected runs
stop after 29/63/36 epochs for M0 and 38/27/33 for M1. The full epoch tables include
train loss, validation loss and validation Macro-F1.

For M1, the arithmetic mean of per-seed class scores is:

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Q1 | 0.579759 | 0.451128 | 0.506590 |
| Q2 | 0.608310 | 0.761557 | 0.675961 |
| Q3 | 0.581961 | 0.428184 | 0.487722 |
| Q4 | 0.583557 | 0.693046 | 0.632778 |

![MLP confusion matrices pooled over seeds](results/confusion_mlp.png)

The figure pools three predictions per validation song; it is not a larger independent
sample. The protocol CSV retains each seed separately. Q3 remains the least well
recognised class by mean F1. The Q3/Q4 error counts below use the same respective
class supports, 123 and 139, in every seed:

| Input | Seed | Q3 to Q4 (of 123) | Q4 to Q3 (of 139) |
|---|---:|---:|---:|
| M0 | 42 | 26 | 20 |
| M0 | 43 | 23 | 26 |
| M0 | 44 | 15 | 39 |
| M1 | 42 | 21 | 17 |
| M1 | 43 | 27 | 16 |
| M1 | 44 | 32 | 10 |

The higher total M1 score does not improve every error direction: Q4-to-Q3 falls in
all seeds, but Q3-to-Q4 rises in two. Neither these errors nor the genre comparison
establish the cause of a particular prediction.

## 5. Acoustic baseline context and limitations

The available R3 acoustic LR scores **0.619136**, and the existing RBF SVM stage
scores **0.642576**, on the same validation split. Both exceed the metadata MLP mean
of **0.575763**. Those are different modalities and different tuning budgets; the
comparison cannot isolate neural versus non-neural architecture. The other members'
models and the CNN belong in Yuwei's final integrated comparison.

The MLP search has 36 settings per input with three seeds and epoch selection,
whereas the same-input LR searches only three C values. The observed MLP advantage
over LR therefore is not an equal-budget or unbiased significance result. The
three-seed SD is descriptive, not a confidence interval. Known duplicate recordings,
artist overlap and genre shifts remain evaluation limitations. Their unified
sensitivity analyses and the one-time test evaluation remain with Yuwei.

## 6. Acceptance and compute cost

- The 216 fits cover **9,322 epochs**; the longest run uses **143 epochs**. Summed
  shared-loop training time is **1,901.136044 seconds**, approximately 31.7 minutes,
  within the declared two-hour budget. This excludes environment installation and
  is not a cross-hardware speed comparison.
- Seven synthetic metadata-stage tests pass, including safe column selection,
  output shape/parameter count, exact CPU repeatability and training-majority ZeroR.
- Independent acceptance checks all **18** selected/reference protocol runs and
  restores all **six** selected neural checkpoints to reproduce their predictions;
  [acceptance_results.json](./results/acceptance_results.json).
- An additional check recomputes every one of the **216** trial scores from its saved
  predictions, checks finite epoch losses, earliest-best checkpoints and the patience
  rule; [grid_history_acceptance.json](./results/grid_history_acceptance.json).
- No training warnings were recorded. The public notebook reads results only and
  ships with its executed outputs. Local checkpoints and recovery files are excluded.
- All original pipeline checksums match. The repository-wide unit suite still has
  the documented existing R2 Windows path-separator failure; see
  [integration_notes.md](./integration_notes.md). This is not called a passing global
  test suite. Final integration and human review are separate from these local checks.
