# CNN Augmentation and Class-Weight Ablation: Summary

| Item | Content |
|---|---|
| Owner | Liangkun CHEN |
| Date | 12/11/2026 |
| Code | `scripts/nn_cnn_ablation.py`, `scripts/nn_common.py` |
| Config | `scripts/configs/nn_cnn_ablation.yaml` |
| Refs | [design.md](./design.md); [R4-allocation.md](../../overview/R4-allocation.md); [evaluation_protocol.md](../../R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md) |

---

## Status: pending official training

This file is a **placeholder**, not a results summary. The design, the declared variants A0 to A4, the augmentation functions, the class-weight comparison and the unit tests are merged, but the 18 runs (five variants and the weighted loss, three seeds each) have **not** been run: they need the log-Mel cache and a GPU, and the stage is independent of the architecture search of [r4_cnn](../r4_cnn/design.md), so it can run as soon as the GPU machine is available.

**No validation or test number is claimed here.** The file is completed from the saved result files after

```bash
python scripts/nn_common.py --build-cache --jobs 4
python scripts/nn_cnn_ablation.py --device cuda
```

has written `results/ablation_summary.csv`, `results/class_weight_comparison.csv` and the protocol files. The stage notebook `notebooks/R4/R4_cnn_ablation.ipynb` is added at the same time; it is not delivered yet. The test split is never read by this stage.
