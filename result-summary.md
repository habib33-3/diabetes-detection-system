# Diabetes Model Training Results

## Scope and comparison notes

This report summarizes recorded outputs from [01-preprocessing.ipynb](diadb-training/01-preprocessing.ipynb), [02-logistic-regression.ipynb](diadb-training/02-logistic-regression.ipynb), [03-xg-boost.ipynb](diadb-training/03-xg-boost.ipynb), and [04-ann.ipynb](diadb-training/04-ann.ipynb) through [08-ann-sgd.ipynb](diadb-training/08-ann-sgd.ipynb), plus the existing [result.csv](result.csv). The root [diadb.ipynb](diadb.ipynb) contains the same Logistic Regression outputs as notebook 02, so it is treated as a duplicate, not a separate experiment. No additional classifier training/evaluation metrics were found in [code.ipynb](code.ipynb) or [merged-dataset.ipynb](merged-dataset.ipynb). No experiments were rerun. The positive class is `diabetic = Yes`; precision, recall, and F1 refer to that class. PR-AUC is average precision.

The cleaned data contains 5,261 rows. For the ANN experiments, the recorded split is 3,576 train, 632 validation, and 1,053 test rows; the test set contains 68 positive cases. The ANN notebooks use a 0.50 classification threshold except where a validation-selected threshold is reported. The Logistic Regression and XGBoost notebooks use a stratified 20% outer test split with `random_state=42`. XGBoost's current inner validation split uses 15% of the training pool and seed 42, matching the ANN validation split. The XGBoost results below were recorded before this alignment and remain historical; the experiment has not been rerun. XGBoost is refit on train plus validation, while the ANN optimizer experiments retain validation for model/configuration selection. Therefore, their results are useful context but are not perfectly controlled comparisons.

The XGBoost notebook's final static summary does not match its saved evaluation table or `result.csv` (for example, random-over-sampling F1 is 0.5318 and PR-AUC is 0.5176 in the table, not F1 0.5176 and PR-AUC 0.5164 in the prose). This report uses the evaluation table and matching CSV records.

The nine SGD configurations from notebook 08 have been appended to `result.csv` as test-stage rows containing all six test metrics and as validation-stage rows containing the recorded validation PR-AUC. The existing CSV columns and all prior records are retained.

## Experiment methods and results

### Logistic Regression

[02-logistic-regression.ipynb](diadb-training/02-logistic-regression.ipynb) compares a baseline pipeline with a SMOTE pipeline. Preprocessing is included in the pipeline. Grid search uses stratified five-fold CV, shuffled with seed 42, and F1 scoring; the search varies `C` over 0.01, 0.1, 1, 10, and 100, solver (`liblinear` or `lbfgs`), and `max_iter` (20, 40, 50, 100).

| Sampling | Test threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| None | 0.50 | 0.9354 | 0.5000 | 0.0294 | 0.0556 | 0.8303 | 0.3268 |
| SMOTE | 0.50 | 0.7844 | 0.1954 | 0.7500 | 0.3100 | 0.8300 | 0.3323 |

The selected baseline configuration was recorded as `C=1`, `lbfgs`, `max_iter=20`; SMOTE selected `C=1`, `liblinear`, `max_iter=20`, with `k_neighbors=5`. CSV-reported best CV F1 was 0.1292 for the baseline and 0.2830 for SMOTE; nested outer-CV mean F1 was 0.1290 +/- 0.0240 and 0.2768 +/- 0.0224 respectively. SMOTE greatly improves recall over the baseline, but lowers precision and accuracy.

### XGBoost and sampling strategies

[03-xg-boost.ipynb](diadb-training/03-xg-boost.ipynb) uses an imbalanced-learn pipeline so preprocessing and the sampler are fit within CV folds. Its `XGBClassifier` uses `binary:logistic`, `logloss`, and the histogram tree method. It compares no sampling, random over-sampling, random under-sampling, and SMOTE. `GridSearchCV` uses five-fold CV and F1 scoring. The search covers `n_estimators` 200/400, `max_depth` 3/4/5, `learning_rate` 0.01/0.05/0.1, `subsample` 0.8/1.0, and `colsample_bytree` 0.8/1.0; sampled pipelines also search sampling ratios 0.5/1.0. The best CV F1 values recorded in `result.csv` are 0.3614 (baseline), 0.4403 (over-sampling), 0.4147 (under-sampling), and 0.4117 (SMOTE). The notebook's displayed best-parameter cells are truncated, so per-strategy best parameter values are not reproduced here.

Default-threshold test results:

| Sampling | Test threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| None | 0.50 | 0.9383 | 0.5600 | 0.2059 | 0.3011 | 0.8753 | 0.4572 |
| Random over-sampling | 0.50 | 0.9231 | 0.4381 | 0.6765 | 0.5318 | 0.8868 | 0.5176 |
| Random under-sampling | 0.50 | 0.8965 | 0.3435 | 0.6618 | 0.4523 | 0.8703 | 0.4806 |
| SMOTE | 0.50 | 0.8974 | 0.3333 | 0.5882 | 0.4255 | 0.8486 | 0.4179 |

Thresholds were selected on validation data by requiring precision to remain at least 90% of the default-threshold precision and then preferring higher recall. The test-set threshold-dependent results are:

| Sampling | Validation-selected threshold | Test accuracy | Test precision | Test recall | Test F1 |
|---|---:|---:|---:|---:|---:|
| None | 0.37 | 0.9364 | 0.5116 | 0.3235 | 0.3964 |
| Random over-sampling | 0.49 | 0.9193 | 0.4220 | 0.6765 | 0.5198 |
| Random under-sampling | 0.37 | 0.8651 | 0.2798 | 0.6912 | 0.3983 |
| SMOTE | 0.41 | 0.8756 | 0.2857 | 0.6176 | 0.3907 |

Threshold changes do not change ROC-AUC or PR-AUC for the same probability scores. Random over-sampling gives the strongest recorded F1 and PR-AUC at the default threshold, with materially higher recall than the baseline.

### ANN baseline and class-imbalance experiments

The ANN notebooks use the same compact network: `Linear(input,64) -> ReLU -> Linear(64,32) -> ReLU -> Linear(32,1)`. Inputs are scaled/one-hot encoded using training data only. The common fixed-epoch configuration is Adam, learning rate 0.001, batch size 32, and 100 epochs.

- [04-ann.ipynb](diadb-training/04-ann.ipynb) is a no-resampling, standard `BCEWithLogitsLoss` baseline. Its saved test output is Accuracy 0.9288, Precision 0.4103, Recall 0.2353, F1 0.2991, ROC-AUC 0.8022, PR-AUC 0.3346. It is a separate recorded run; do not merge it with the later baseline, which has slightly different metrics.
- [05-ann-class-imbalance.ipynb](diadb-training/05-ann-class-imbalance.ipynb) compares the baseline, SMOTE, random under-sampling, and random over-sampling with ordinary BCE. At threshold 0.50, its results are included in the consolidated table below. Validation thresholds are selected by F1 and then evaluated on test data.
- [06-ann-oversampling.ipynb](diadb-training/06-ann-oversampling.ipynb) compares the standard-BCE baseline with random over-sampling plus `BCEWithLogitsLoss(pos_weight)`. The weight is 14.3476, calculated from the original training split; the model otherwise uses Adam 0.001, batch size 32, and 100 epochs. The weighted/oversampled run raises recall and F1 over its control, but lowers precision, ROC-AUC, and PR-AUC. Its recorded final train loss (0.1048) versus validation loss (8.1031) also signals a large generalization gap.

For notebook 05, validation-selected thresholds are 0.43 (baseline), 0.66 (SMOTE), 0.86 (under-sampling), and 0.83 (over-sampling). Their test results are listed separately below; ROC-AUC and PR-AUC are unchanged from the corresponding default-threshold results.

### ANN optimizer and SGD experiments

[07-ann-oversampling-optimizer.ipynb](diadb-training/07-ann-oversampling-optimizer.ipynb) holds the architecture, data split, random over-sampling, and weighted BCE fixed, then compares Adam, AdamW, SGD (learning rate 0.01, momentum 0.9), RMSprop, and Adagrad. Batch size is 32; epoch limits are 50/100/200 with validation-loss early stopping (patience 15, minimum delta 0.0001). Checkpoints are selected by validation loss; test metrics use threshold 0.50. SGD has the highest PR-AUC in this optimizer comparison, but its final train/validation losses (0.2671/4.1079) show a substantial gap.

[08-ann-sgd.ipynb](diadb-training/08-ann-sgd.ipynb) uses the same fixed architecture, split, preprocessing, oversampling, `pos_weight=14.3476`, and early-stopping method. It sweeps learning rates 0.001/0.01/0.05 and momentum 0/0.5/0.9, with a common 100-epoch cap. Each row below shows validation PR-AUC for model selection and all six test metrics at threshold 0.50.

## Consolidated test-set comparison

Unless the run label says otherwise, these are test metrics at threshold 0.50. `Val PR-AUC` is included where the notebook recorded it. The ANN 06 standard-BCE control repeats the ANN 05 baseline result.

| Experiment | Sampling / optimizer | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Val PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | None | 0.50 | 0.9354 | 0.5000 | 0.0294 | 0.0556 | 0.8303 | 0.3268 | - |
| Logistic Regression | SMOTE | 0.50 | 0.7844 | 0.1954 | 0.7500 | 0.3100 | 0.8300 | 0.3323 | - |
| XGBoost | None | 0.50 | 0.9383 | 0.5600 | 0.2059 | 0.3011 | 0.8753 | 0.4572 | - |
| XGBoost | Random over-sampling | 0.50 | 0.9231 | 0.4381 | 0.6765 | 0.5318 | 0.8868 | 0.5176 | - |
| XGBoost | Random under-sampling | 0.50 | 0.8965 | 0.3435 | 0.6618 | 0.4523 | 0.8703 | 0.4806 | - |
| XGBoost | SMOTE | 0.50 | 0.8974 | 0.3333 | 0.5882 | 0.4255 | 0.8486 | 0.4179 | - |
| ANN 04 baseline | Adam; standard BCE | 0.50 | 0.9288 | 0.4103 | 0.2353 | 0.2991 | 0.8022 | 0.3346 | - |
| ANN 05 baseline | Adam; standard BCE | 0.50 | 0.9297 | 0.4286 | 0.2647 | 0.3273 | 0.8082 | 0.3367 | - |
| ANN 05 | SMOTE; standard BCE | 0.50 | 0.8851 | 0.2427 | 0.3676 | 0.2924 | 0.7543 | 0.2571 | - |
| ANN 05 | Random under-sampling; standard BCE | 0.50 | 0.7863 | 0.1822 | 0.6618 | 0.2857 | 0.8014 | 0.2346 | - |
| ANN 05 | Random over-sampling; standard BCE | 0.50 | 0.8927 | 0.2772 | 0.4118 | 0.3314 | 0.7670 | 0.3076 | - |
| ANN 06 control | Adam; standard BCE | 0.50 | 0.9297 | 0.4286 | 0.2647 | 0.3273 | 0.8082 | 0.3367 | - |
| ANN 06 | Random over-sampling + weighted BCE; Adam | 0.50 | 0.8746 | 0.2681 | 0.5441 | 0.3592 | 0.7565 | 0.3119 | - |
| ANN 07 | Random over-sampling + weighted BCE; Adam | 0.50 | 0.6068 | 0.1303 | 0.8971 | 0.2276 | 0.8466 | 0.3048 | 0.3108 |
| ANN 07 | Random over-sampling + weighted BCE; AdamW | 0.50 | 0.6030 | 0.1277 | 0.8824 | 0.2230 | 0.8497 | 0.3218 | 0.3101 |
| ANN 07 | Random over-sampling + weighted BCE; SGD 0.01/0.9 | 0.50 | 0.6676 | 0.1439 | 0.8382 | 0.2457 | 0.8491 | 0.3791 | 0.2808 |
| ANN 07 | Random over-sampling + weighted BCE; RMSprop | 0.50 | 0.5897 | 0.1270 | 0.9118 | 0.2230 | 0.8588 | 0.3386 | 0.3006 |
| ANN 07 | Random over-sampling + weighted BCE; Adagrad | 0.50 | 0.5783 | 0.1240 | 0.9118 | 0.2183 | 0.8586 | 0.3454 | 0.3135 |
| ANN 08 | SGD 0.001/0.5 | 0.50 | 0.3989 | 0.0935 | 0.9559 | 0.1704 | 0.8494 | 0.3259 | 0.3422 |
| ANN 08 | SGD 0.05/0 | 0.50 | 0.6097 | 0.1328 | 0.9118 | 0.2318 | 0.8466 | 0.3587 | 0.3309 |
| ANN 08 | SGD 0.01/0.5 | 0.50 | 0.5071 | 0.1092 | 0.9265 | 0.1953 | 0.8395 | 0.3057 | 0.3232 |
| ANN 08 | SGD 0.001/0.9 | 0.50 | 0.6420 | 0.1399 | 0.8824 | 0.2414 | 0.8478 | 0.3357 | 0.3224 |
| ANN 08 | SGD 0.01/0 | 0.50 | 0.6287 | 0.1354 | 0.8824 | 0.2348 | 0.8378 | 0.2897 | 0.3162 |
| ANN 08 | SGD 0.05/0.5 | 0.50 | 0.7028 | 0.1607 | 0.8529 | 0.2704 | 0.8519 | 0.3745 | 0.3067 |
| ANN 08 | SGD 0.05/0.9 | 0.50 | 0.2564 | 0.0779 | 0.9706 | 0.1443 | 0.8291 | 0.2906 | 0.2940 |
| ANN 08 | SGD 0.01/0.9 | 0.50 | 0.6676 | 0.1439 | 0.8382 | 0.2457 | 0.8491 | 0.3791 | 0.2808 |
| ANN 08 | SGD 0.001/0 | 0.50 | 0.0646 | 0.0646 | 1.0000 | 0.1213 | 0.7832 | 0.2303 | 0.2072 |

### Validation-selected threshold test results

| Experiment | Sampling | Threshold | Test accuracy | Test precision | Test recall | Test F1 |
|---|---|---:|---:|---:|---:|---:|
| ANN 05 | None | 0.43 | 0.9269 | 0.4082 | 0.2941 | 0.3419 |
| ANN 05 | SMOTE | 0.66 | 0.8955 | 0.2717 | 0.3676 | 0.3125 |
| ANN 05 | Random under-sampling | 0.86 | 0.8851 | 0.2613 | 0.4265 | 0.3240 |
| ANN 05 | Random over-sampling | 0.83 | 0.9193 | 0.3651 | 0.3382 | 0.3511 |
| XGBoost | None | 0.37 | 0.9364 | 0.5116 | 0.3235 | 0.3964 |
| XGBoost | Random over-sampling | 0.49 | 0.9193 | 0.4220 | 0.6765 | 0.5198 |
| XGBoost | Random under-sampling | 0.37 | 0.8651 | 0.2798 | 0.6912 | 0.3983 |
| XGBoost | SMOTE | 0.41 | 0.8756 | 0.2857 | 0.6176 | 0.3907 |

## Overall comparison and findings

- **Best recorded test F1 and PR-AUC:** XGBoost with random over-sampling at threshold 0.50 (F1 0.5318, PR-AUC 0.5176). It also has precision 0.4381 and recall 0.6765, a stronger balance than the ANN configurations.
- **Highest observed test recall:** ANN 08 with SGD `lr=0.001`, momentum `0` (1.0000), but precision is only 0.0646, F1 0.1213, and PR-AUC 0.2303. This is a test-set maximum across a sweep, not a validation-selected model.
- **Validation-selected SGD configuration:** `lr=0.001`, momentum `0.5`, selected by validation PR-AUC 0.3422. Its test recall is 0.9559, but precision is 0.0935 and F1 is 0.1704. For class imbalance, recall alone is not enough; its many false positives make this a weaker balanced candidate than XGBoost random over-sampling.
- **Sampling:** In the ANN default-threshold study, random over-sampling modestly raises F1/recall over the baseline; under-sampling increases recall but lowers precision and accuracy; SMOTE does not improve the baseline PR-AUC. XGBoost benefits more consistently from random over-sampling in the recorded table.
- **Weighted BCE:** Combining oversampling with `pos_weight` raises ANN recall/F1 versus its standard-BCE control, but lowers precision and probability ranking (ROC-AUC/PR-AUC). It can favor detecting positives at the cost of more false alarms.
- **ANN optimizers:** In notebook 07, SGD 0.01/0.9 has the highest PR-AUC and F1 among the five optimizer runs, while RMSprop and Adagrad have the highest recall. The SGD sweep in notebook 08 shows the highest test PR-AUC at 0.01/0.9, but its highest F1 is at 0.05/0.5. The 0.01/0.9 row exactly matches notebook 07; the validation-selected 08 configuration is different.
- **Threshold tuning:** It changes precision/recall/F1 trade-offs, not ROC-AUC or PR-AUC for fixed probabilities. Validation-selected thresholds improve some test F1 outcomes, but do not consistently improve recall. Threshold choice should follow an explicit false-negative/false-positive cost.
- **Cross-notebook comparison limits:** ANN 04 and 05 baseline results differ slightly and are retained as separate runs. XGBoost refits with train plus validation data, whereas ANN keeps validation out of training. Most ANN experiments use one split and one seed, so small metric differences should not be over-interpreted.

## Conclusions and next steps

The current strongest balanced candidate in the recorded test results is XGBoost with random over-sampling; it leads on F1 and PR-AUC and maintains better precision than the recall-maximizing ANN. ANN resampling and class-weighting improve minority recall in some experiments, but none of the recorded ANN variants matches the XGBoost over-sampling result on both PR-AUC and F1. High-recall ANN settings are available, but at substantial precision cost.

The most useful next experiments are:

1. Compare models under the same outer split and same final training-data size. Tune within training data, refit each selected model consistently, and evaluate the untouched test set once.
2. Run an ANN imbalance ablation: standard BCE, over-sampling only, `pos_weight` only, and the combination. Repeat across several seeds and report mean/variation for PR-AUC, F1, precision, and recall.
3. Tune decision thresholds on validation data to a stated recall or precision requirement; report the resulting false-positive and false-negative counts.
4. Test XGBoost `scale_pos_weight` without a sampler before combining imbalance methods; compare with the current random-over-sampling configuration using the same CV and split.
5. Record the selected XGBoost per-strategy best parameters and reconcile the stale summary prose with the evaluation table before treating the report as a final benchmark.

These are model-evaluation results, not clinical advice or a diagnosis.
