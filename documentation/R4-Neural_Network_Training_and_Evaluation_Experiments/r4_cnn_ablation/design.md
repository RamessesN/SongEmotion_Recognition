# CNN Augmentation and Class-Weight Ablation: Design

| Item | Content |
|---|---|
| Owner | Liangkun CHEN |
| Date | 08/11/2026 |
| Code | `scripts/neural/nn_cnn_ablation.py`, `scripts/neural/nn_common.py` |
| Config | `scripts/configs/nn_cnn_ablation.yaml` |
| Refs | [summary.md](./summary.md); [R4-allocation.md](../../overview/R4-allocation.md); [evaluation_protocol.md](../../R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md); [logmel_design.md](../../R2-Data_Analysis_and_Exploration/r2_logmel_pca/logmel_design.md) |

---

## 1. Purpose and position

This stage measures what two training-strategy choices change on the reference CNN: data augmentation and inverse-frequency class weights. It does not search the architecture. Guandu's task searches the architecture while keeping the reference training strategy fixed; this stage keeps the reference architecture fixed, so the two tasks do not depend on each other (R4 allocation, sections 3, 4 and 9).

The stage is an ablation: one factor is changed at a time against the reference CNN, and every effect is reported as the mean and the spread over three seeds, not as a single run. The comparison stays inside the log-Mel modality; the comparison with the R3 acoustic baselines belongs to the evaluation stage.

## 2. Method

- **Model:** the reference CNN of `nn_common.build_cnn` with the settings fixed in `scripts/configs/nn_common.yaml`: four Conv2D + BatchNorm + ReLU + MaxPool blocks, 32 channels in the first block doubling at every block, dropout 0.3 before the final Dense(4), AdamW with learning rate 1e-3 and weight decay 1e-4, batch size 32, at most 100 epochs and patience 10. This stage does not change these settings.
- **Input:** the standardised 128 x 938 log-Mel matrix from `nn_common.make_logmel_loader`, with the train-only statistics of R2. The test split is never read.
- **Augmentation:** functions of this stage in `scripts/neural/nn_cnn_ablation.py`. Each receives a (1, 128, 938) tensor and a `torch.Generator` and returns a tensor of the same shape. Random augmentation is requested only by the training dataset (`LogMelDataset(train=True)`); the validation loader is built without an augmentation function.
- **Masking:** a time mask sets a contiguous block of frames, for all 128 frequency bins, to 0; a frequency mask sets a contiguous block of bins, for all 938 frames, to 0; a time shift moves the matrix by some frames and fills the exposed edge with 0. The value 0 is the train mean after standardisation, so a mask removes the evidence of that region instead of adding an artificial level.
- **Class weights:** `nn_common.class_weights`, the inverse frequencies of the train labels with mean weight 1, computed from the train labels only.

## 3. Declared variants and mask parameters

The table below is fixed before the first run and is not changed afterwards.

| Variant | Time mask | Frequency mask | Time shift |
|---|---|---|---|
| A0 | none | none | none |
| A1 | one mask, width 94 frames | none | none |
| A2 | none | one mask, width 13 bins | none |
| A3 | one mask, width 94 frames | one mask, width 13 bins | none |
| A4 | as A3 | as A3 | uniform shift in [-47, +47] frames, fill 0 |

- A width of 94 frames is 10% of the 938 frames, about 3 s; 13 bins are 10% of the 128 Mel bins.
- The start of each mask is drawn uniformly from the positions where the full width fits, and the shift is drawn uniformly over its range.
- One mask per axis per sample keeps the step from A1 and A2 to A3 clean.
- The randomness comes from the generator of `LogMelDataset`, seeded from the run seed, the epoch and the sample index, so a fixed seed repeats exactly.
- The values are declared, not tuned. Changing them after the first run requires Yuwei's approval and a note in this section.

## 4. Training, seeds and stopping rule

- Every variant runs with seeds 42, 43 and 44 (`SEEDS` of the shared module): 15 runs for A0 to A4.
- The class-weight comparison repeats the selected variant with inverse-frequency weights under the same three seeds: 3 additional runs, 18 in total.
- Every run trains on the train split only. Early stopping and checkpoint selection use validation Macro-F1 (patience 10, at most 100 epochs), and the model of the best epoch produces the validation predictions.
- `nn_common.set_seed` seeds `torch`, `numpy` and `random`, and the deterministic setting of the shared config is kept. Exact repeatability of a fixed seed on `cpu` is checked by the tests, not only asserted.

## 5. Evaluation and selection rule

- The primary metric is Macro-F1 on the validation split, computed by the shared `evaluate` (class order Q1-Q4, `zero_division=0`).
- Each variant is summarised by the mean and the standard deviation of Macro-F1 over its three seeds; the seed is recorded in every result row.
- **Selection:** the variant with the highest mean validation Macro-F1. A tie goes to the smaller standard deviation, then to the declared order A0 to A4. The mean difference between variants is reported next to the seed spread; a difference within the spread is not called an effect.
- The class-weight comparison is reported for the selected variant and does not take part in the variant selection.
- The train/validation gap (train Macro-F1 minus validation Macro-F1 at the best epoch, with the train Macro-F1 measured on the unaugmented training spectrograms) and the per-class recall, in particular of Q3, the smallest train class, are reported for every variant, because the two factors are expected to act on them.
- The validation split is used for early stopping and for the selection, so its scores are optimistic; the test split is evaluated once by Yuwei on the frozen configuration.

## 6. Outputs

All files are written by `scripts/neural/nn_cnn_ablation.py` to `documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/r4_cnn_ablation/results/`; nothing is written outside this folder.

| File | Content |
|---|---|
| `model_results.csv`, `per_class.csv`, `confusion_matrix.csv`, `compute_cost.csv` | The protocol files, written by the shared `ResultWriter` and `nn_common.add_neural_run`, with one row per run (18 runs) and the seed, device, batch size and trainable parameters |
| `predictions.csv` | The protocol predictions, one row per song and run (validation only), with the columns of section 9 of the allocation |
| `training_curves.csv`, `training_runs.csv` | One row per epoch and one row per run, written by `nn_common.write_training_tables` |
| `ablation_summary.csv` | One row per variant: mean and standard deviation of validation Macro-F1 over seeds, epochs run, best epoch, train/validation gap |
| `class_weight_comparison.csv` | Weighted against unweighted loss on the selected variant, mean and standard deviation over seeds |
| `variant_comparison.png` | Validation Macro-F1 of A0 to A4, mean with the seed spread |
| `training_curves.png` | Validation Macro-F1 per epoch, one line per variant and seed |
| `per_class_recall.png` | Per-class recall of every variant, mean over seeds |

`predictions.csv` holds validation rows only, 18 runs of 532 songs. `config_id` names the variant and the weighting, for example `A3;unweighted` or `A3;weighted`.

## 7. Compute budget

18 runs of at most 100 epochs each, with patience 10. The reference cost is the timing benchmark of the reference CNN that Yuwei measures on the Windows GPU machine (R4 allocation section 1.1); a first measurement on the laptop gave about 35 to 40 seconds per epoch on `mps`; early stopping ends most runs long before the limit, so the cost is the epochs actually run. The laptop is used for developing and smoke-testing only: the reported runs are queued on the Windows GPU and are not started in parallel. Logs and checkpoints stay outside the repository. The measured seconds per epoch are recorded in `training_curves.csv` and the training time of every run in `training_runs.csv`. A run that does not finish is reported as such and is not used as a final result.

## 8. Limitations

- **Declared augmentation.** The mask widths and the shift range are fixed in advance and not tuned; a different width could change the result, and this stage does not answer where the optimum lies.
- **Reference architecture only.** The conclusions concern the reference CNN; they do not transfer automatically to Guandu's selected architecture or to CNNs in general.
- **Three seeds.** The spread over three seeds is a coarse estimate; differences smaller than that spread are not interpreted.
- **Neutral mask value.** Masking with the standardised mean removes information rather than simulating a realistic corruption, and the time shift creates a zero band at one edge.
- **Optimistic validation.** Early stopping and the selection use the validation split, so the reported scores are optimistic; the test split is the unbiased estimate and is evaluated once by Yuwei.
