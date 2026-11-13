# Unified R3/R4 Evaluation: Summary

| Item | Content |
|---|---|
| Owner | Yuwei ZHAO and Yiheng WANG |
| Date | 13/11/2026 |
| Code | `scripts/neural/nn_evaluation.py`, `scripts/neural/nn_test_evaluation.py` |
| Config | `scripts/configs/nn_evaluation.yaml` |
| Refs | [design.md](./design.md); [validation results](./results/validation/); [test results](./results/integration/); [synthetic hand-over](./synthetic_validation.md); [R4-allocation.md](../../overview/R4-allocation.md) |

---

## 1. Status

Validation predictions of 16 R3 and R4 models and the single test evaluation of the frozen configurations (33 test runs) are combined here with the shared protocol metrics (class order Q1–Q4, Macro-F1 primary). The test split was evaluated once by Yuwei with [nn_test_evaluation.py](../../../scripts/neural/nn_test_evaluation.py); the refit check against the committed validation results is [refit_check.csv](./test_predictions/refit_check.csv).

## 2. Validation Macro-F1 of every model

| model | input | seeds | mean ± SD |
|---|---|---:|---:|
| r4_cnn/Log-Mel CNN | logmel | 3 | 0.6776 ± 0.0461 |
| r4_cnn_ablation/CNN [A4;unweighted] | logmel | 3 | 0.6726 ± 0.0375 |
| r4_cnn_ablation/CNN [A3;unweighted] | logmel | 3 | 0.6662 ± 0.0469 |
| r4_cnn_ablation/CNN [A0;unweighted] | logmel | 3 | 0.6600 ± 0.0429 |
| r4_cnn_ablation/CNN [A1;unweighted] | logmel | 3 | 0.6464 ± 0.0161 |
| r3_svm/RBF SVM | low_variance | 1 | 0.6426 |
| r3_random_forest/Random Forest | low_variance | 3 | 0.6424 ± 0.0054 |
| r4_cnn_ablation/CNN [A2;unweighted] | logmel | 3 | 0.6409 ± 0.0304 |
| r3_random_forest/Random Forest | none | 3 | 0.6398 ± 0.0060 |
| r4_cnn_ablation/CNN [A4;weighted] | logmel | 3 | 0.6299 ± 0.0611 |
| r3_svm/RBF SVM | none | 1 | 0.6281 |
| r3_logistic_regression/Logistic Regression (softmax) | none | 1 | 0.6191 |
| r3_logistic_regression/Logistic Regression (softmax) | low_variance | 1 | 0.6189 |
| r3_logistic_regression/Logistic Regression (ovr) | low_variance | 1 | 0.6106 |
| r3_logistic_regression/Logistic Regression (ovr) | none | 1 | 0.6027 |
| r3_decision_tree/Decision Tree | low_variance | 3 | 0.5916 ± 0.0000 |
| r3_decision_tree/Decision Tree | none | 3 | 0.5916 ± 0.0000 |
| r3_logistic_regression/Logistic Regression (softmax) | mutual_information | 1 | 0.5880 |
| r3_logistic_regression/Logistic Regression (ovr) | mutual_information | 1 | 0.5815 |
| r4_metadata_mlp/Metadata MLP | M1 | 3 | 0.5758 ± 0.0095 |
| r3_naive_bayes/Gaussian Naive Bayes | mutual_information | 1 | 0.5603 |
| r3_naive_bayes/Gaussian Naive Bayes | none | 1 | 0.5569 |
| r3_naive_bayes/Gaussian Naive Bayes | low_variance | 1 | 0.5391 |
| r4_metadata_mlp/Metadata LR | M1 | 3 | 0.5349 ± 0.0000 |
| r4_metadata_mlp/Metadata MLP | M0 | 3 | 0.3419 ± 0.0088 |
| r4_metadata_mlp/Metadata LR | M0 | 3 | 0.2085 ± 0.0000 |
| r4_metadata_mlp/ZeroR | M0 | 3 | 0.1036 ± 0.0000 |
| r4_metadata_mlp/ZeroR | M1 | 3 | 0.1036 ± 0.0000 |

Source: [seed_summary.csv](./results/validation/seed_summary.csv). A single-seed model has no SD; seed SD describes initialisation and batch order only.

## 3. Test Macro-F1 of the frozen configurations

| model | input | runs | test Macro-F1 (mean ± SD) |
|---|---|---:|---:|
| r4_cnn_ablation/CNN [A4;unweighted] | logmel | 3 | 0.6681 ± 0.0273 |
| r4_cnn/Log-Mel CNN | logmel | 3 | 0.6515 ± 0.0403 |
| r3_logistic_regression/Logistic Regression (softmax) | none | 1 | 0.6291 |
| r3_svm/RBF SVM | low_variance | 1 | 0.6055 |
| r3_random_forest/Random Forest | low_variance | 3 | 0.6044 ± 0.0113 |
| r3_decision_tree/Decision Tree | low_variance | 3 | 0.5812 ± 0.0000 |
| r3_naive_bayes/Gaussian Naive Bayes | mutual_information | 1 | 0.5541 |
| r4_metadata_mlp/Metadata MLP | M1 | 3 | 0.5178 ± 0.0122 |
| r4_metadata_mlp/Metadata LR | M1 | 3 | 0.5174 ± 0.0000 |
| r4_metadata_mlp/Metadata MLP | M0 | 3 | 0.3016 ± 0.0110 |
| r4_metadata_mlp/Metadata LR | M0 | 3 | 0.1993 ± 0.0000 |
| r4_metadata_mlp/ZeroR | M0 | 3 | 0.1036 ± 0.0000 |
| r4_metadata_mlp/ZeroR | M1 | 3 | 0.1036 ± 0.0000 |

Source: [model_results.csv](./results/integration/model_results.csv). The test scores come from one evaluation of each frozen configuration; nothing was selected on them.

## 4. R4 against the R3 reference on test

| R4 model | input | R3 reference | R4 mean | R3 mean | difference |
|---|---|---|---:|---:|---:|
| r4_cnn/Log-Mel CNN | logmel | r3_svm/RBF SVM / low_variance | 0.6515 | 0.6055 | +0.0460 |
| r4_cnn_ablation/CNN [A4;unweighted] | logmel | r3_svm/RBF SVM / low_variance | 0.6681 | 0.6055 | +0.0627 |
| r4_metadata_mlp/Metadata LR | M0 | r3_svm/RBF SVM / low_variance | 0.1993 | 0.6055 | -0.4061 |
| r4_metadata_mlp/Metadata LR | M1 | r3_svm/RBF SVM / low_variance | 0.5174 | 0.6055 | -0.0881 |
| r4_metadata_mlp/Metadata MLP | M0 | r3_svm/RBF SVM / low_variance | 0.3016 | 0.6055 | -0.3038 |
| r4_metadata_mlp/Metadata MLP | M1 | r3_svm/RBF SVM / low_variance | 0.5178 | 0.6055 | -0.0877 |
| r4_metadata_mlp/ZeroR | M0 | r3_svm/RBF SVM / low_variance | 0.1036 | 0.6055 | -0.5019 |
| r4_metadata_mlp/ZeroR | M1 | r3_svm/RBF SVM / low_variance | 0.1036 | 0.6055 | -0.5019 |

Source: [r3_r4_comparison.csv](./results/integration/r3_r4_comparison.csv). The R3 reference is the best R3 setting on validation. The bootstrap intervals of R3 are about 0.08 wide ([R3 summary](../../R3-Baseline_Training_and_Evaluation_Experiments/r3_evaluation/summary.md)), so a difference of this size or smaller does not rank two models.

![Validation Macro-F1 of all models](results/validation/macro_f1_comparison.png)

## 5. Q3/Q4 confusion

| model | input | Q3 → Q4 | Q4 → Q3 |
|---|---|---:|---:|
| r3_decision_tree/Decision Tree | low_variance | 48.8% | 19.4% |
| r3_logistic_regression/Logistic Regression (softmax) | none | 47.2% | 30.9% |
| r3_naive_bayes/Gaussian Naive Bayes | mutual_information | 45.5% | 25.9% |
| r3_random_forest/Random Forest | low_variance | 51.8% | 18.5% |
| r3_svm/RBF SVM | low_variance | 34.1% | 31.7% |
| r4_cnn/Log-Mel CNN | logmel | 45.8% | 25.4% |
| r4_cnn_ablation/CNN [A4;unweighted] | logmel | 47.2% | 26.4% |
| r4_metadata_mlp/Metadata LR | M0 | 56.1% | 0.0% |
| r4_metadata_mlp/Metadata LR | M1 | 22.0% | 17.3% |
| r4_metadata_mlp/Metadata MLP | M0 | 26.8% | 13.7% |
| r4_metadata_mlp/Metadata MLP | M1 | 23.0% | 21.3% |
| r4_metadata_mlp/ZeroR | M0 | 100.0% | 0.0% |
| r4_metadata_mlp/ZeroR | M1 | 100.0% | 0.0% |

Share of the true Q3 (Q4) songs predicted as Q4 (Q3) on test, mean over seeds ([q3_q4_errors.csv](./results/integration/q3_q4_errors.csv)).

## 6. Duplicate-recording sensitivity

Test Macro-F1 without the 2 test songs whose confirmed duplicate recording is in validation ([duplicate_sensitivity.csv](./results/integration/duplicate_sensitivity.csv)); the largest change against the table in section 3 is 0.0019.

## 7. Artist overlap

| model | input | artist in train (n) | artist in train F1 | artist not in train (n) | artist not in train F1 | difference |
|---|---|---:|---:|---:|---:|---:|
| r3_decision_tree/Decision Tree | low_variance | 322 | 0.6015 | 210 | 0.5484 | +0.0531 |
| r3_logistic_regression/Logistic Regression (softmax) | none | 322 | 0.6308 | 210 | 0.6248 | +0.0060 |
| r3_naive_bayes/Gaussian Naive Bayes | mutual_information | 322 | 0.5358 | 210 | 0.5729 | -0.0371 |
| r3_random_forest/Random Forest | low_variance | 322 | 0.6281 | 210 | 0.5637 | +0.0644 |
| r3_svm/RBF SVM | low_variance | 322 | 0.6225 | 210 | 0.5746 | +0.0479 |
| r4_cnn/Log-Mel CNN | logmel | 322 | 0.6556 | 210 | 0.6408 | +0.0148 |
| r4_cnn_ablation/CNN [A4;unweighted] | logmel | 322 | 0.6724 | 210 | 0.6590 | +0.0135 |
| r4_metadata_mlp/Metadata LR | M0 | 322 | 0.1877 | 210 | 0.2164 | -0.0287 |
| r4_metadata_mlp/Metadata LR | M1 | 322 | 0.5702 | 210 | 0.4335 | +0.1366 |
| r4_metadata_mlp/Metadata MLP | M0 | 322 | 0.3150 | 210 | 0.2763 | +0.0387 |
| r4_metadata_mlp/Metadata MLP | M1 | 322 | 0.5722 | 210 | 0.4306 | +0.1416 |
| r4_metadata_mlp/ZeroR | M0 | 322 | 0.1005 | 210 | 0.1082 | -0.0077 |
| r4_metadata_mlp/ZeroR | M1 | 322 | 0.1005 | 210 | 0.1082 | -0.0077 |

Test Macro-F1 (mean over seeds) for the songs whose artist also appears in the train split and for the others ([artist_overlap.csv](./results/integration/artist_overlap.csv)); 9 of the 13 settings score higher on the songs whose artist is in train. Artist is used for this analysis only, never as a model input, and the two groups differ in class and genre composition, so the difference is descriptive.

## 8. Hypothesis H5 (CNN against the traditional models)

The best CNN setting (r4_cnn_ablation/CNN [A4;unweighted], 0.6681) against the best R3 model (r3_logistic_regression/Logistic Regression (softmax) on `none`, 0.6291) differs by +0.0390; H5 is **not decided**: the difference is smaller than the width of an R3 bootstrap interval (about 0.08). The CNN reads log-Mel spectrograms and the R3 models the handcrafted features, so the result compares modalities as well as models.

## 9. Comparison with the MERGE paper

| source | model | F1 on the 70-15-15 split |
|---|---|---:|
| Paper | Handcrafted features + SVM (ReliefF, Bayesian search) | 70.12% |
| Paper | Frozen wav2vec2 embeddings + dense network | 68.90% |
| This project | r4_cnn_ablation/CNN [A4;unweighted] (log-Mel CNN) | 66.81% |
| This project | r4_cnn/Log-Mel CNN (log-Mel CNN) | 65.15% |
| This project | r3_logistic_regression/Logistic Regression (softmax) on `none` (best R3 on test) | 62.91% |
| This project | r3_svm/RBF SVM on `low_variance` | 60.55% |

The paper (MERGE Audio Complete, the same dataset and the MERGE 70-15-15 split) reports 70.12% for handcrafted features with an SVM and 68.90% for a deep baseline on frozen wav2vec2 embeddings. Our best CNN is 2.1 points below the paper's deep baseline and 3.3 points below its SVM; our RBF SVM on the 75 compact features is 9.6 points below the paper's SVM.

These are differences of setup, not a reproduction: the paper's F1 averaging is not stated; its deep baseline reads frozen speech-pretrained embeddings while ours is a CNN trained from scratch on log-Mel spectrograms; its classical features are specialised and selected with ReliefF while ours are 75 compact features; its hyperparameters come from a Bayesian search (early stopping on validation accuracy, patience 15) while ours come from small grids declared in advance (Macro-F1, patience 10); and our test split has 532 songs, so a difference of a few points is within the uncertainty (an R3 interval is about 0.08 wide).

The error pattern agrees with the paper's confusion matrix (audio only, deep baseline, MERGE Bimodal Complete): there 37.6% of the Q3 songs are predicted as Q4 and 33.3% of the Q4 songs as Q3 (Q3 and Q4 correct 55.5% and 54.9%); for our best CNN on test the shares are 47.2% and 26.4% (mean over seeds, from section 5). Both find the low-arousal pair Q3/Q4 the hardest boundary.

## 10. Limitations

- **One test split.** About 532 songs per evaluation; the R3 intervals show how wide the uncertainty is.
- **Three seeds.** Seed spread is a coarse estimate, and R3 models other than the Random Forest have one seed.
- **CNN seeds.** Seed 43 was stopped at epoch 12 with its best epoch at 2, while the other seeds peaked at epochs 32, 30: the patience ran out before the run could improve again. Its validation Macro-F1 (0.6245) is the lowest of the seeds and lowers the mean and raises the SD.
- **Different devices.** The metadata MLP was selected on another GPU than the one used for the refit; `refit_check.csv` shows the size of the difference.
- **Same-source metadata.** The metadata scores are not evidence that metadata is more objective than audio.
- **No paper reproduction.** The comparison with the MERGE paper is context only.
