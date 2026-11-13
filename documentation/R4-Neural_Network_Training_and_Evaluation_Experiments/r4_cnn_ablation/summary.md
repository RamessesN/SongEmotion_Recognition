# CNN Augmentation and Class-Weight Ablation: Summary

| Item | Content |
|---|---|
| Owner | Liangkun CHEN |
| Date | 13/11/2026 |
| Code | `scripts/neural/nn_cnn_ablation.py`, `scripts/neural/nn_common.py` |
| Config | `scripts/configs/nn_cnn_ablation.yaml` |
| Refs | [design.md](./design.md); [ablation_summary.csv](./results/ablation_summary.csv); [R4-allocation.md](../../overview/R4-allocation.md); [evaluation_protocol.md](../../R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md) |

---

## 1. Setup

The reference CNN of [nn_common.yaml](../../../scripts/configs/nn_common.yaml) was trained with seeds 42, 43, 44 for each declared variant, on `cuda`, with the train split only; validation drives early stopping and the comparison, and no test data was read.

| variant | time mask (frames) | frequency mask (bins) | time shift (± frames) |
|---|---|---|---|
| A0 | 0 | 0 | 0 |
| A1 | 94 | 0 | 0 |
| A2 | 0 | 13 | 0 |
| A3 | 94 | 13 | 0 |
| A4 | 94 | 13 | 47 |

## 2. Effect of the augmentation

| variant | val Macro-F1 (mean ± SD) | difference to A0 | larger than the seed spread | train Macro-F1 | gap (train − val) | best epoch |
|---|---:|---:|---|---:|---:|---:|
| A0 | 0.6600 ± 0.0350 | 0 | — | 0.7087 | 0.0487 | 19.7 |
| A1 | 0.6464 ± 0.0131 | -0.0136 | no | 0.6734 | 0.0270 | 13.7 |
| A2 | 0.6409 ± 0.0248 | -0.0192 | no | 0.6721 | 0.0312 | 12.3 |
| A3 | 0.6662 ± 0.0383 | +0.0061 | no | 0.6864 | 0.0202 | 18.7 |
| A4 | 0.6726 ± 0.0306 | +0.0126 | no | 0.7014 | 0.0288 | 20.3 |

The standard deviation is the population SD over the 3 seeds. A difference is called an effect only when it is larger than the larger of the two seed spreads. The variant with the highest mean is **A4** (0.6726); it is +0.0126 against A0.

![Validation Macro-F1 of the variants](results/variant_comparison.png)

### Per-class recall

| variant | Q1 | Q2 | Q3 | Q4 |
|---|---:|---:|---:|---:|
| A0 | 0.6617 | 0.7737 | 0.5041 | 0.7002 |
| A1 | 0.7594 | 0.7567 | 0.5203 | 0.5659 |
| A2 | 0.7293 | 0.7421 | 0.4688 | 0.6115 |
| A3 | 0.6892 | 0.7810 | 0.6043 | 0.5923 |
| A4 | 0.6967 | 0.8273 | 0.4878 | 0.6811 |

Mean validation recall over the seeds (unweighted loss). The figure [per_class_recall.png](./results/per_class_recall.png) shows the same.

## 3. Class weights

| loss | variant | val Macro-F1 (mean ± SD) | Q3 recall (mean ± SD) | gap |
|---|---|---:|---:|---:|
| unweighted | A4 | 0.6726 ± 0.0306 | 0.4878 ± 0.0863 | 0.0288 |
| weighted | A4 | 0.6299 ± 0.0499 | 0.5962 ± 0.0299 | 0.0258 |

The inverse-frequency weights (frozen: {'variant': 'A4', 'class_weights': 'unweighted'}) are compared with the unweighted loss on the selected variant; the higher mean validation Macro-F1 belongs to the **unweighted** loss. The classes are only mildly unbalanced (562 to 678 train songs per class), so large effects were not expected.

## 4. Frozen selection

`selected`: `{'variant': 'A4', 'class_weights': 'unweighted'}`, `frozen: true` in [nn_cnn_ablation.yaml](../../../scripts/configs/nn_cnn_ablation.yaml). The selected variant and weighting on the reference CNN are evaluated once on the test split by [nn_test_evaluation.py](../../../scripts/neural/nn_test_evaluation.py), in addition to the grid winner of [r4_cnn](../r4_cnn/summary.md).

## 5. Limitations

- **Declared augmentation.** Mask widths and the shift range were fixed in advance and not tuned; this stage does not say where the optimum lies.
- **Reference architecture only.** The conclusions concern the reference CNN, not Guandu's selected architecture.
- **Three seeds.** The spread over three seeds is a coarse estimate; differences within it are not interpreted.
- **Neutral mask value.** Masking with the standardised mean removes information rather than simulating a realistic corruption, and the time shift leaves a zero band at one edge.
- **Optimistic validation.** Early stopping and the selection use the validation split; the unbiased estimate is the single test evaluation.

## 6. Reproduction

```bash
python scripts/neural/nn_common.py --build-cache --jobs 4
python scripts/neural/nn_cnn_ablation.py --device cuda --freeze
```
