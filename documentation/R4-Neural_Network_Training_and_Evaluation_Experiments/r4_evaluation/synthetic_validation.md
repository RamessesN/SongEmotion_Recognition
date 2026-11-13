# Unified R3/R4 Evaluation: Synthetic Validation and Hand-over

| Item | Content |
|---|---|
| Owner | Yiheng WANG |
| Date | 08/11/2026 |
| Code | [nn_evaluation.py](../../../scripts/neural/nn_evaluation.py) |
| Config | [nn_evaluation.yaml](../../../scripts/configs/nn_evaluation.yaml) |
| Refs | [design.md](./design.md); [R4 allocation](../../overview/R4-allocation.md); [protocol](../../R1-Project_Topic_and_Direction/r1_evaluation/evaluation_protocol.md); [Notebook](../../../notebooks/R4/R4_evaluation.ipynb) |

---

## 1. Status

The evaluation script, configuration, tests and Notebook are complete for synthetic validation. All results below are synthetic examples; real R4 predictions are pending. The tool reuses R3 helpers and the shared metrics/result writer.

## 2. Seed comparison

Sources: [seed_summary.csv](./results/synthetic/report/seed_summary.csv), [r3_r4_comparison.csv](./results/synthetic/report/r3_r4_comparison.csv), [seed_differences.csv](./results/synthetic/report/seed_differences.csv).

| Synthetic setting | Seeds | Mean Macro-F1 | Sample SD |
|---|---:|---:|---:|
| R3 SVM / none | 1 | 0.616667 | Undefined |
| R3 Decision Tree / none | 1 | 0.100000 | Undefined |
| CNN / logmel | 3 | 0.872222 | 0.125093 |
| CNN A1 / logmel | 3 | 0.616667 | 0.000000 |
| Metadata MLP / M0 | 3 | 0.616667 | 0.000000 |
| Metadata MLP / M1 | 3 | 0.872222 | 0.125093 |
| Metadata Logistic Regression / M1 | 1 | 0.616667 | Undefined |
| ZeroR / M1 | 1 | 0.100000 | Undefined |

The reference is selected using validation mean Macro-F1. In this example it is SVM/none (37/60). CNN scores of 1, 13/15 and 3/4 give mean 157/180 and a mean difference of 23/90 (0.255556), with conditional difference SD 0.125093. The R3 singleton has no estimated spread. Tests also cover paired seeds and unequal seed sets.

![Synthetic Macro-F1 comparison: individual seeds and mean/sample SD.](./results/synthetic/report/macro_f1_comparison.png)

## 3. Metrics and errors

The five protocol tables are in [results/synthetic/report/](./results/synthetic/report/). [run_inventory.csv](./results/synthetic/report/run_inventory.csv) preserves source models, inputs, configurations and seeds.

[q3_q4_errors.csv](./results/synthetic/report/q3_q4_errors.csv) records directional counts and proportions. [error_overlap.csv](./results/synthetic/report/error_overlap.csv) aligns R4 predictions with the selected R3 reference. For CNN seed 44, two errors are shared out of an error union of three (Jaccard 0.666667). [common_error_songs.csv](./results/synthetic/report/common_error_songs.csv) lists the IDs. Jaccard is blank when the error union is empty.

## 4. Sensitivity and Artist groups

[duplicate_sensitivity.csv](./results/synthetic/report/duplicate_sensitivity.csv) and [excluded_songs.csv](./results/synthetic/report/excluded_songs.csv) show that excluding synthetic_v0 and synthetic_v4 reduces each validation run from eight songs to six. Exclusions are derived from the supplied duplicate review. Synthetic integration tests check the separate test-side rule.

[artist_overlap.csv](./results/synthetic/report/artist_overlap.csv) contains two seen-in-train songs, five unseen songs and one unknown identity. Missing Artist metadata is reported separately. Cohort scores are descriptive because their class and genre composition can differ.

## 5. Training curves and cost

[training_curves.csv](./results/synthetic/report/training_curves.csv) and [training_runs.csv](./results/synthetic/report/training_runs.csv) collect the shared neural output format. [compute_cost.csv](./results/synthetic/report/compute_cost.csv) retains device, parameters, batch size and recorded times. The demonstration uses artificial fixture values on synthetic_cpu.

![Synthetic CNN train/validation loss and validation Macro-F1 by seed.](./results/synthetic/report/training_000.png)

## 6. Reproduction

From the repository root:

```bash
python scripts/neural/nn_evaluation.py --demo
python -m unittest discover -s scripts/tests -p "test_nn_evaluation.py"
```

For real deliveries, run `python scripts/neural/nn_evaluation.py`. If indexed metadata is unavailable, add `--metadata path/to/merge_audio_complete_metadata.csv`.

Predictions use the seven shared columns. Companion model_results.csv identifies feature_set and input_type; explicit columns resolve variants that share a configuration ID. Repeated seeds describe the same setting. Costs and training tables are read from sibling files. See [design.md](./design.md) for the comparison rules.

At integration, Yuwei runs:

```bash
python scripts/neural/nn_evaluation.py --integration-test --test-predictions path/to/final_predictions.csv
```

The argument accepts multiple files. Consolidated predictions need source_stage; include it in companion tables when model names collide. Validation determines the reference, while final settings/seeds must match the validation deliveries. Reports use separate validation, integration and synthetic directories.

## 7. Limitations

Real model results remain pending. The local .venv differs from requirements.txt. The full repository environment still needs soundfile, librosa and torch, and the metadata-selection cache-hash test needs a Windows path-separator fix.

## 8. Integration

Merge the R3 evaluation dependency first, then rebase this branch. After the model stages deliver frozen predictions, costs and curves, rerun evaluation and update the summary and Notebook from the real tables. Comparisons cover both models and input modalities. Yuwei supplies final test predictions and adds the shared pipeline diagram.
