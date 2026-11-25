# Log-Mel CNN: Summary

| Item | Content |
|---|---|
| Owner | Guandu ZHAO |
| Date | 13/11/2026 |
| Code | `scripts/neural/nn_cnn.py`, `scripts/neural/nn_common.py` |
| Config | `scripts/configs/nn_cnn.yaml` |
| Refs | [design.md](./design.md); [selected.json](./results/selected.json); [R4-allocation.md](../../overview/R4-allocation.md); [evaluation_protocol.md](../../R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md) |

---

## 1. Grid and frozen configuration

All **16 grid runs** (seed 42) and the **3 final runs** (one per seed) were run on `cuda` with 2,490 train and 532 validation songs; no test data was read. The winner by validation Macro-F1 is **4 blocks, 32 first-block channels, dropout 0.3, lr 0.0003** (389,828 trainable parameters, validation Macro-F1 0.7080), frozen in [nn_cnn.yaml](../../../scripts/configs/nn_cnn.yaml) (`frozen: true`).

| blocks | channels | dropout | lr | parameters | val Macro-F1 | best epoch | epochs run |
|---|---|---|---|---:|---:|---:|---:|
| 4 | 32 | 0.3 | 0.0003 | 389,828 | 0.7080 | 32 | 42 |
| 4 | 32 | 0.3 | 0.001 | 389,828 | 0.6864 | 35 | 45 |
| 4 | 16 | 0.3 | 0.0003 | 98,148 | 0.6624 | 11 | 21 |
| 4 | 32 | 0.5 | 0.0003 | 389,828 | 0.6573 | 6 | 16 |
| 3 | 32 | 0.5 | 0.0003 | 93,636 | 0.6566 | 27 | 37 |
| 4 | 16 | 0.3 | 0.001 | 98,148 | 0.6489 | 11 | 21 |

The best 6 of the 16 grid runs; the full table is [grid_results.csv](./results/grid_results.csv). The spread of the grid (best 0.7080, worst 0.5660) comes from one seed, so small differences between neighbouring settings are not interpreted.

## 2. Final runs

| seed | val Macro-F1 | val accuracy | best epoch | epochs run | training seconds |
|---|---:|---:|---:|---:|---:|
| 42 | 0.7080 | 0.7124 | 32 | 42 | 919 |
| 43 | 0.6245 | 0.6372 | 2 | 12 | 262 |
| 44 | 0.7002 | 0.7049 | 30 | 40 | 879 |

Validation Macro-F1 over the 3 seeds: **0.6776 ± 0.0461** (mean ± sample SD); accuracy 0.6848 ± 0.0414. The seed SD is the spread caused by initialisation and batch order only.

Seed 43 was stopped at epoch 12 with its best epoch at 2, while the other seeds peaked at epochs 32, 30: the patience ran out before the run could improve again. Its validation Macro-F1 (0.6245) is the lowest of the seeds and lowers the mean and raises the SD. The validation Macro-F1 of a run moves a lot from one epoch to the next (lowest and highest value per run: seed 42: 0.3707 to 0.7080; seed 43: 0.4266 to 0.6245; seed 44: 0.2604 to 0.7002), because the validation split is small and the learning rate is constant. The best epoch is the maximum of such a noisy curve, so the validation scores are optimistic and the seed means are a coarse estimate; the test scores are the unbiased numbers.

## 3. Per-class results and the Q3/Q4 confusion

| class | precision | recall | f1 | support |
|---|---:|---:|---:|---:|
| Q1 | 0.6626 | 0.8045 | 0.7249 | 133 |
| Q2 | 0.8939 | 0.7543 | 0.8180 | 137 |
| Q3 | 0.5913 | 0.4553 | 0.5129 | 123 |
| Q4 | 0.6173 | 0.7050 | 0.6543 | 139 |

Mean over the final seeds. The weakest class is Q3 (F1 0.5129). 39.8% of the Q3 songs are predicted as Q4 and 18.7% of the Q4 songs as Q3, from [confusion_matrix.csv](./results/confusion_matrix.csv).

![Training curves of the final seeds](results/training_curves.png)

![Row-normalised confusion matrix of the first final seed](results/confusion_matrix.png)

## 4. Compute cost

Device `cuda`, 389,828 trainable parameters, batch size 32. One epoch takes 21.9 s on average (training and the validation pass); the 3 final runs took 34.3 min and the grid 142.0 min in total.

## 5. Comparison with the R3 baselines

On the same validation split the best R3 setting is RBF SVM on `low_variance` (mean Macro-F1 0.6426). The CNN is 0.0350 above it (0.6776 against 0.6426). The CNN reads log-Mel spectrograms and the R3 models read the 75 handcrafted features, so the comparison is between modalities as well as model families. The unified comparison with test results is in [r4_evaluation/summary.md](../r4_evaluation/summary.md).

## 6. Limitations

- **Single validation split.** Early stopping and the selection use the validation split, so the validation scores are optimistic; the unbiased estimate is the test evaluation, done once by Yuwei on the frozen configuration.
- **Coarse grid.** 16 runs at one seed are not an architecture search.
- **Modality comparison.** A difference to the R3 models cannot be attributed to the model family alone.
- **No paper reproduction.** The deep baseline of the published paper (IEEE TAFFC 2026) is a frozen wav2vec2 embedding with dense layers; the CNN here is an independent coursework implementation trained from scratch on log-Mel spectrograms (the master plan notes that the 2024 arXiv v1 used Mel spectrograms and 2D convolutions). The comparison is in [r4_evaluation/summary.md](../r4_evaluation/summary.md), section 9.
- **Devices.** Results on `cuda`, `mps` and `cpu` differ slightly; all runs of this stage used the device above.

## 7. Reproduction

```bash
python scripts/neural/nn_common.py --build-cache --jobs 4
python scripts/neural/nn_cnn.py --device cuda --freeze
```
