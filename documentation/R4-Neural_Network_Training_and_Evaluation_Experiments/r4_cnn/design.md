# Log-Mel CNN: Design

| Item | Content |
|---|---|
| Owner | Guandu ZHAO |
| Date | 09/11/2026 |
| Code | `scripts/neural/nn_cnn.py`, `scripts/neural/nn_common.py` |
| Config | `scripts/configs/nn_cnn.yaml` |
| Refs | [summary.md](./summary.md); [R4-allocation.md](../../overview/R4-allocation.md); [evaluation_protocol.md](../../R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md); [logmel_design.md](../../R2-Data_Analysis_and_Exploration/r2_logmel_pca/logmel_design.md) |

---

## 1. Purpose and position

This stage is the main R4 model: a 2D CNN trained from scratch on log-Mel spectrograms. It is one of the three independent routes of the project (handcrafted features, log-Mel CNN, safe metadata) and is compared with the R3 baselines on the same official split, with the same Macro-F1 protocol and without fusion.

The CNN is the image-like route: R2's log-Mel representation is a 128 x 938 matrix per 30-second clip, and the CNN learns its own filters instead of using the 75 handcrafted features. The stage does not use the handcrafted table, the metadata encoder or any test data.

## 2. Input and data rules

- **Input:** the standardised log-Mel matrix from `scripts/features/logmel_spectrogram.py`, shape **128 x 938**, float32.
- **Statistics:** the one global mean and population standard deviation fitted on the official train split only; validation is transformed with the same statistics.
- **Padding:** the valid-frame mask marks frames fully inside real audio; padded frames are not used for the training statistics. The matrix is used as-is; no per-clip renormalisation is added in this stage.
- **Cache:** the float16 train and validation cache built by `python scripts/neural/nn_common.py --build-cache --jobs 4`; it is not committed. The cache is a speed-up, not a different preprocessing.
- **Rows:** 2,490 train and 532 validation songs from the official MERGE Audio Complete 70/15/15 split. The test split is never returned by the shared loader and is never cached.
- **No augmentation** in the reference configuration (`augmentation: none`); augmentation belongs to the separate ablation stage.

## 3. Model

`scripts/neural/nn_common.build_cnn` provides the reference network of master plan section 8.2:

```text
Conv2D 3x3 + BatchNorm + ReLU + MaxPool 2x2
... repeated `blocks` times, channels doubling at every block ...
Global Average Pooling -> Dropout -> Dense(4 logits)
```

- Loss: cross-entropy, no class weights in the reference configuration.
- Optimiser: AdamW with the configured learning rate and weight decay.
- The model is trained from scratch; no pretrained weights, no transfer learning.
- The output is four logits in the fixed class order Q1, Q2, Q3, Q4.

## 4. Declared grid and selection rule

The grid follows [R4-allocation.md](../../overview/R4-allocation.md) section 3 and is declared before the first run.

| Setting | Values |
|---|---|
| Conv blocks | 3, 4 |
| First-block channels | 16, 32 (doubled at every block) |
| Dropout | 0.3, 0.5 |
| Learning rate | 1e-3, 3e-4 |
| Weight decay | 1e-4 (fixed) |
| Batch size | 32 (fixed) |
| Augmentation | none (reference) |
| Class weights | none (reference) |
| Grid seed | 42 |
| Final seeds | 42, 43, 44 |

3 x 2 x 2 x 2 = **16 grid runs** at seed 42. The selected configuration is trained again with seeds 42, 43 and 44 for the reported mean and standard deviation.

**Selection rule:** highest validation Macro-F1 at seed 42, rounded to 6 decimals. Ties go to fewer trainable parameters, then to the declared grid order (blocks, channels, dropout, learning rate). The grid is not changed after the first result.

## 5. Early stopping and checkpoints

- **Criterion:** validation Macro-F1, never training loss and never test.
- **Maximum epochs:** 100 and **patience:** 10, from `nn_common.yaml` and repeated in `nn_cnn.yaml`. Yuwei set them on 12/11/2026, before any run, replacing the provisional 40 and 8 of the allocation that were chosen for the laptop budget: the limit is generous on purpose because early stopping decides the real length, and a patience of 10 tolerates the epoch-to-epoch noise of the Macro-F1 on 532 validation songs. They are not changed after the first result.
- The grid may be reduced, never enlarged, if the measured cost (`results/benchmark_cuda.json`) turns out to be too high, with Yuwei's approval and a note here.
- The best checkpoint (highest validation Macro-F1, earlier epoch on a tie) is kept for validation predictions. Checkpoints are written to `data/processed/logmel_cache/checkpoints/`, which is ignored by Git and never committed.
- The final training run does not stop early on a test score; test is evaluated once by Yuwei after freezing.

## 6. Results to report

For every grid run and every final seed, the stage records:

- validation Macro-F1 (primary), accuracy, balanced accuracy, macro precision and recall;
- per-class precision, recall, F1 and support;
- raw and row-normalised confusion matrices in Q1-Q4 order;
- trainable parameters, device, batch size, epochs run, best epoch and training time;
- train/validation loss and Macro-F1 per epoch.

The final summary reports the mean ± standard deviation over the three final seeds, distinguishes the grid search (one seed) from the final runs (three seeds), and analyses Q3/Q4 confusion. It also states that the CNN uses a different modality from the R3 models, so the comparison is between modalities as well as model families.

## 7. Outputs

All result files go to `documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/r4_cnn/results/`.

| File | Content |
|---|---|
| `grid_results.csv` | One row per grid run: configuration, seed, validation Macro-F1, accuracy, parameters, timings |
| `selected.json` | Grid winner and the three final-seed results |
| `model_results.csv` | Overall metrics of the final runs (one row per seed) |
| `per_class.csv` | Per-class metrics of the final runs |
| `confusion_matrix.csv` | Raw and row-normalised confusion matrices |
| `predictions.csv` | Validation predictions aligned by Song ID |
| `compute_cost.csv` | Device, parameters, batch size and timings |
| `training_curves.csv` | One row per epoch and run |
| `training_runs.csv` | Epochs run, best epoch, device and parameters per run |
| `training_curves.png` | Loss and validation Macro-F1 per epoch, one panel per final seed |
| `confusion_matrix.png` | Row-normalised confusion matrix of the selected final run |
| `selected_config.yaml` | Frozen copy of the winning configuration (also written into `nn_cnn.yaml`) |

The five protocol files are written through `ResultWriter`; the training tables are written through `nn_common.write_training_tables`.

## 8. Compute cost

Training is expected on the Windows NVIDIA RTX 5070 Ti with a CUDA 12.8+ PyTorch build. The laptop is for development, unit tests and short smoke runs only. The stage records seconds per epoch and total training time, so the cost of the 16-run grid and the three final seeds can be compared with the R3 models. Results on `cuda`, `mps` and `cpu` can differ slightly; all reported runs use the same device, and the device is recorded in every compute-cost row.

## 9. Status and limitations

- **Status:** design, code and tests are ready. The official grid and the final runs are produced on the Windows GPU machine by `python scripts/neural/nn_run_all.py --device cuda` (see the [run book](../README.md)), which also writes the timing benchmark (`results/benchmark_cuda.json`), freezes the winner in `nn_cnn.yaml` and generates `summary.md`. No validation result is claimed in this document.
- **Single validation split.** Selection on one 532-song split is optimistic; no outer cross-validation or confidence interval is reported.
- **Grid scope.** The 16-run grid is deliberately small; it is not a full architecture search.
- **Modality comparison.** The CNN uses log-Mel and the R3 models use handcrafted features, so a difference cannot be attributed to the model family alone.
- **Q3/Q4.** The low-arousal pair is expected to remain the hardest boundary; the summary must report it rather than hide it.
- **No paper reproduction.** The deep baseline of the published paper (Louro et al., IEEE TAFFC 2026) is a frozen wav2vec2 embedding with dense layers; this CNN is an independent coursework implementation trained from scratch on log-Mel spectrograms (the master plan notes that the 2024 arXiv v1 used Mel spectrograms and 2D convolutions). The paper's numbers are compared with ours in [r4_evaluation/summary.md](../r4_evaluation/summary.md), section 9, as context only.
- **No test result here.** Yuwei evaluates the frozen configuration on test once.
