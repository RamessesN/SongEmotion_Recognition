# Log-Mel CNN: Summary

| Item | Content |
|---|---|
| Owner | Guandu ZHAO |
| Date | 09/11/2026 |
| Code | `scripts/nn_cnn.py`, `scripts/nn_common.py` |
| Config | `scripts/configs/nn_cnn.yaml` |
| Refs | [design.md](./design.md); [R4-allocation.md](../../overview/R4-allocation.md); [evaluation_protocol.md](../../R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md) |

---

## Status: pending official training

This file is a **placeholder**, not a results summary. The CNN code, the declared grid
and the unit tests are ready, but the official grid and the three
final seeds have **not** been run: the current machine has no raw audio / log-Mel cache,
no NVIDIA GPU, and the Windows GPU timing benchmark of the R4 prerequisites is not yet
written down. The notebook `notebooks/R4/R4_cnn.ipynb` is added when the results exist.

**No validation or test number is claimed here.** The file must be completed only after
`python scripts/nn_cnn.py --device cuda` has produced `results/selected.json`,
`results/model_results.csv`, `results/training_curves.csv` and the confusion matrix on
the training machine.

## What will be reported

When the run is available, this summary will contain, using only the saved result files:

1. the grid winner (blocks, channels, dropout, learning rate) and its validation
   Macro-F1 at seed 42;
2. the three final-seed results (42, 43, 44): mean ± standard deviation of validation
   Macro-F1 and accuracy;
3. per-class precision, recall, F1 and support, with the Q3/Q4 confusion;
4. trainable parameters, device, seconds per epoch and total training time;
5. the comparison with the R3 Decision Tree, Random Forest, Gaussian Naive Bayes and
   RBF SVM on the same validation split, with the modality difference stated;
6. limitations: single validation split, the coarse 16-run grid, the fixed reference
   architecture, and no test result in this stage.

## Why it is not filled yet

- `data/raw/` is absent, so the train/validation log-Mel cache cannot be built here.
- `torch` is not part of the default local environment; the shared module is prepared
  for the GPU machine.
- R4 allocation requires Yuwei's timing benchmark and reference settings before the
  grid starts; the checklist is still open.
- Running a reduced or synthetic grid here would not produce a valid validation result,
  so none is reported.

## Reproduction once the environment is ready

```bash
python scripts/nn_common.py --build-cache --jobs 4
python scripts/nn_cnn.py --device cuda
```

The script writes only to `documentation/R4-Neural_Network_Training_and_Evaluation_Experiments/r4_cnn/results/`
and `data/processed/logmel_cache/checkpoints/` (ignored); the test split is never read.
