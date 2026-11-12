# Unified R3/R4 Evaluation: Summary

| Item | Content |
|---|---|
| Owner | Yuwei ZHAO and Yiheng WANG |
| Date | 12/11/2026 |
| Code | `scripts/nn_evaluation.py`, `scripts/nn_test_evaluation.py`, `scripts/nn_report.py` |
| Config | `scripts/configs/nn_evaluation.yaml` |
| Refs | [design.md](./design.md); [synthetic_validation.md](./synthetic_validation.md); [R4-allocation.md](../../overview/R4-allocation.md); [run book](../README.md) |

---

## Status: pending the GPU run

This file is a **placeholder**, not a results summary. The evaluation tool is implemented, tested on synthetic predictions ([synthetic_validation.md](./synthetic_validation.md)) and checked on the real R3 and metadata-MLP deliveries, but the CNN and ablation results and the one-time test evaluation do not exist yet.

**No validation or test number of the CNN is claimed here.** After `python scripts/nn_run_all.py --device cuda` has run the trainings, the one-time test evaluation and `nn_evaluation.py` (validation and final), `python scripts/nn_report.py evaluation` replaces this file by the complete summary: validation and test Macro-F1 of every model, the comparison with the best R3 model, the Q3/Q4 confusion, the duplicate-recording sensitivity and the check of the hypothesis H5.
