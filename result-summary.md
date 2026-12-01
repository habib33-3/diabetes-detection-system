# Diabetes Model Training Results

## Scope and comparison conventions

This report compares the recorded experiment rows in [result.csv](./result.csv), refreshed from saved outputs in the training notebooks. No model training was run for this update. The `source_notebook` column identifies each record. The root [diadb.ipynb](./diadb.ipynb) duplicates the Logistic Regression experiment and is not counted as a separate run.

The positive class is diabetic (`Yes`). Precision, Recall, and F1-score refer to that class; PR-AUC is average precision. The test split is stratified, 20%, and uses random state 42. The ANN and XGBoost validation splits use 15% of the training pool and random state 42. Logistic Regression uses five-fold shuffled stratified cross-validation with random state 42. Comparisons use the saved test results; validation-stage rows are used for threshold/configuration selection, not as test results.

Balanced Accuracy is populated for XGBoost from the saved test confusion-matrix counts using `(sensitivity + specificity) / 2`. The other notebooks do not record confusion matrices or Balanced Accuracy, so those cells remain blank in the CSV and are shown as `—` here. Other metrics not recorded in the notebooks are not estimated.

## Experiments and cross-validation

- [02-logistic-regression.ipynb](./diadb-training/02-logistic-regression.ipynb): Logistic Regression with no sampling and SMOTE. The saved best CV F1 values are 0.1292 and 0.2830; nested outer-CV F1 is 0.1290 ± 0.0240 and 0.2768 ± 0.0224, respectively.
- [03-xg-boost.ipynb](./diadb-training/03-xg-boost.ipynb): XGBoost with no sampling, random over-sampling, random under-sampling, and SMOTE. Saved best CV F1 is 0.3945, 0.4265, 0.4108, and 0.4403, respectively. The search space is recorded in the CSV; selected per-strategy XGBoost parameter values are not.
- [04-ann.ipynb](./diadb-training/04-ann.ipynb): ANN baseline with standard BCE.
- [05-ann-class-imbalance.ipynb](./diadb-training/05-ann-class-imbalance.ipynb): ANN baseline, SMOTE, random under-sampling, and random over-sampling, with both default and validation-selected thresholds.
- [06-ann-oversampling.ipynb](./diadb-training/06-ann-oversampling.ipynb): Random over-sampling with weighted BCE, alongside its standard-BCE control. The control matches the ANN 05 baseline result.
- [07-ann-oversampling-optimizer.ipynb](./diadb-training/07-ann-oversampling-optimizer.ipynb): Random over-sampling plus weighted BCE, comparing Adam, AdamW, SGD, RMSprop, and Adagrad.
- [08-ann-sgd.ipynb](./diadb-training/08-ann-sgd.ipynb): Random over-sampling plus weighted BCE, sweeping SGD learning rate and momentum.

The ANN runs use the recorded `Linear(input,64) -> ReLU -> Linear(64,32) -> ReLU -> Linear(32,1)` architecture. Their loss, sampling, optimizer, and stopping configurations remain specific to each experiment.

## Test results at the default threshold

All rows below use threshold 0.50. `Bal. Acc.` is shown only where the saved confusion counts support it.

| Source | Experiment | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Bal. Acc. |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 02 | Logistic Regression; no sampling | 0.9354 | 0.5000 | 0.0294 | 0.0556 | 0.8303 | 0.3268 | — |
| 02 | Logistic Regression; SMOTE | 0.7844 | 0.1954 | 0.7500 | 0.3100 | 0.8300 | 0.3323 | — |
| 03 | XGBoost; no sampling | 0.9402 | 0.6316 | 0.1765 | 0.2759 | 0.8866 | 0.4985 | 0.5847 |
| 03 | XGBoost; random over-sampling | 0.9050 | 0.3689 | 0.6618 | 0.4737 | 0.8697 | 0.5048 | 0.7918 |
| 03 | XGBoost; random under-sampling | 0.8965 | 0.3411 | 0.6471 | 0.4467 | 0.8589 | 0.4400 | 0.7804 |
| 03 | XGBoost; SMOTE | 0.9307 | 0.4603 | 0.4265 | 0.4427 | 0.8572 | 0.4322 | 0.6960 |
| 04 | ANN baseline; standard BCE | 0.9335 | 0.4722 | 0.2500 | 0.3269 | 0.7629 | 0.3355 | — |
| 05 | ANN baseline; standard BCE | 0.9326 | 0.4634 | 0.2794 | 0.3486 | 0.8072 | 0.3381 | — |
| 05 | ANN; SMOTE | 0.8813 | 0.2336 | 0.3676 | 0.2857 | 0.7567 | 0.2463 | — |
| 05 | ANN; random under-sampling | 0.7863 | 0.1822 | 0.6618 | 0.2857 | 0.8014 | 0.2346 | — |
| 05 | ANN; random over-sampling | 0.8955 | 0.2941 | 0.4412 | 0.3529 | 0.7738 | 0.2999 | — |
| 06 | ANN standard-BCE control | 0.9326 | 0.4634 | 0.2794 | 0.3486 | 0.8072 | 0.3381 | — |
| 06 | ANN; random over-sampling + weighted BCE | 0.8841 | 0.2787 | 0.5000 | 0.3579 | 0.7565 | 0.2942 | — |
| 07 | ANN; Adam | 0.6068 | 0.1303 | 0.8971 | 0.2276 | 0.8466 | 0.3048 | — |
| 07 | ANN; AdamW | 0.6030 | 0.1277 | 0.8824 | 0.2230 | 0.8497 | 0.3218 | — |
| 07 | ANN; SGD (lr=0.01, momentum=0.9) | 0.5546 | 0.1195 | 0.9265 | 0.2118 | 0.8381 | 0.3203 | — |
| 07 | ANN; RMSprop | 0.5897 | 0.1270 | 0.9118 | 0.2230 | 0.8588 | 0.3386 | — |
| 07 | ANN; Adagrad | 0.5783 | 0.1240 | 0.9118 | 0.2183 | 0.8586 | 0.3456 | — |
| 08 | ANN; SGD (lr=0.001, momentum=0) | 0.0646 | 0.0646 | 1.0000 | 0.1213 | 0.7832 | 0.2303 | — |
| 08 | ANN; SGD (lr=0.001, momentum=0.5) | 0.3989 | 0.0935 | 0.9559 | 0.1704 | 0.8494 | 0.3259 | — |
| 08 | ANN; SGD (lr=0.001, momentum=0.9) | 0.6420 | 0.1399 | 0.8824 | 0.2414 | 0.8478 | 0.3364 | — |
| 08 | ANN; SGD (lr=0.01, momentum=0) | 0.6306 | 0.1393 | 0.9118 | 0.2417 | 0.8384 | 0.2926 | — |
| 08 | ANN; SGD (lr=0.01, momentum=0.5) | 0.5071 | 0.1092 | 0.9265 | 0.1953 | 0.8395 | 0.3057 | — |
| 08 | ANN; SGD (lr=0.01, momentum=0.9) | 0.5546 | 0.1195 | 0.9265 | 0.2118 | 0.8381 | 0.3203 | — |
| 08 | ANN; SGD (lr=0.05, momentum=0) | 0.6144 | 0.1326 | 0.8971 | 0.2311 | 0.8458 | 0.3575 | — |
| 08 | ANN; SGD (lr=0.05, momentum=0.5) | 0.5916 | 0.1276 | 0.9118 | 0.2238 | 0.8496 | 0.3552 | — |
| 08 | ANN; SGD (lr=0.05, momentum=0.9) | 0.2564 | 0.0779 | 0.9706 | 0.1443 | 0.8291 | 0.2906 | — |

## Test results at validation-selected thresholds

Thresholds in this table were selected using validation data. The test metrics below are still measured on the held-out test split.

| Source | Experiment | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Bal. Acc. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 03 | XGBoost; no sampling | 0.45 | 0.9421 | 0.6400 | 0.2353 | 0.3441 | 0.8866 | 0.4985 | 0.6131 |
| 03 | XGBoost; random over-sampling | 0.39 | 0.8908 | 0.3333 | 0.6912 | 0.4498 | 0.8697 | 0.5048 | 0.7979 |
| 03 | XGBoost; random under-sampling | 0.46 | 0.8879 | 0.3188 | 0.6471 | 0.4272 | 0.8589 | 0.4400 | 0.7758 |
| 03 | XGBoost; SMOTE | 0.39 | 0.9136 | 0.3789 | 0.5294 | 0.4417 | 0.8572 | 0.4322 | 0.7348 |
| 05 | ANN baseline; standard BCE | 0.39 | 0.9231 | 0.3818 | 0.3088 | 0.3415 | 0.8072 | 0.3381 | — |
| 05 | ANN; SMOTE | 0.86 | 0.9069 | 0.3026 | 0.3382 | 0.3194 | 0.7567 | 0.2463 | — |
| 05 | ANN; random under-sampling | 0.86 | 0.8851 | 0.2613 | 0.4265 | 0.3240 | 0.8014 | 0.2346 | — |
| 05 | ANN; random over-sampling | 0.38 | 0.8917 | 0.2982 | 0.5000 | 0.3736 | 0.7738 | 0.2999 | — |

## Class-imbalance analysis and observations

- **Accuracy alone hides missed positives.** The Logistic Regression baseline has 0.9354 accuracy but only 0.0294 recall. XGBoost without sampling has 0.9402 accuracy and 0.1765 recall. The high-accuracy baselines are not the best diabetes-detection choices when minority-class recall matters.
- **XGBoost random over-sampling gives the strongest balanced test results.** At threshold 0.50 it has the highest F1 (0.4737) and ties for the highest PR-AUC (0.5048). Its recall is 0.6618, with precision 0.3689. The validation-selected threshold 0.39 raises recall to 0.6912 and Balanced Accuracy to 0.7979 while lowering precision to 0.3333 and F1 to 0.4498.
- **Other XGBoost sampling strategies trade precision for recall.** Under-sampling reaches 0.6471 recall at the default threshold but has 0.3411 precision and 0.4467 F1. SMOTE has lower recall (0.4265) and PR-AUC (0.4322) than random over-sampling in the recorded test results.
- **ANN sampling helps recall unevenly.** In ANN 05, under-sampling raises default-threshold recall to 0.6618, but precision is 0.1822 and F1 is 0.2857. Random over-sampling has 0.4412 recall and 0.3529 F1; its validation-selected threshold reaches 0.5000 recall and 0.3736 F1. SMOTE improves recall over the ANN baseline but lowers F1 and PR-AUC.
- **Weighted BCE further shifts the ANN toward positive predictions.** ANN 06 over-sampling plus weighted BCE reaches 0.5000 recall and 0.3579 F1, versus its standard-BCE control's 0.2794 recall and 0.3486 F1. Precision falls from 0.4634 to 0.2787, and PR-AUC from 0.3381 to 0.2942.
- **High ANN recall comes with many false positives.** The ANN 08 configuration with lr=0.001 and momentum=0 reaches recall 1.0000, but precision is 0.0646, F1 is 0.1213, and PR-AUC is 0.2303. The configuration selected by validation PR-AUC (lr=0.01, momentum=0.9; validation PR-AUC 0.3735) records test recall 0.9265, precision 0.1195, F1 0.2118, and PR-AUC 0.3203.
- **Threshold tuning changes the operating point.** For XGBoost random over-sampling, moving from 0.50 to 0.39 improves recall by 0.0294 and Balanced Accuracy by 0.0061, at the cost of 0.0356 precision and 0.0239 F1. This is a practical trade-off rather than an across-the-board improvement.
- **Optimizer sweeps do not erase the precision-recall trade-off.** ANN 07 Adagrad has the sweep's highest PR-AUC (0.3456), while Adam has its highest F1 (0.2276). The ANN 08 SGD sweep's highest test PR-AUC is 0.3575 at lr=0.05, momentum=0; the validation-selected configuration differs. Results are based on the saved split and should not be treated as evidence of generalization across populations.

## Best Model & Justification

**Selected benchmark configuration:** XGBoost with random over-sampling and a 0.39 threshold selected on validation data. The recorded approach is `GridSearchCV; refit on train+validation`, using a stratified 20% test split (random state 42), a 15% validation split (random state 42), and five-fold shuffled CV scored by F1. Its recorded best CV F1 is 0.4265. The search space is stored in the CSV, but the selected per-strategy XGBoost parameter values are not, so they are not inferred here.

On the held-out test set this configuration records **Precision 0.3333, Recall 0.6912, F1 0.4498, PR-AUC 0.5048, and Balanced Accuracy 0.7979** (Accuracy 0.8908; ROC-AUC 0.8697). It ties for the strongest PR-AUC and has the highest Balanced Accuracy among the configurations with recorded confusion matrices. The default 0.50 threshold has the best test F1 (0.4737) and higher precision (0.3689), but lower recall (0.6618) and Balanced Accuracy (0.7918). Given the project's priority of identifying diabetic cases, the validation-selected threshold is the preferable balance: it gains recall while retaining the top PR-AUC, with a modest reduction in precision and F1.

ANN SGD settings achieve higher recall in isolation, including 1.0000 recall for lr=0.001 and momentum=0, but their much lower precision, F1, and PR-AUC indicate a substantially larger false-positive burden. The selected XGBoost operating point is therefore the strongest recorded compromise across minority-class Recall, F1, PR-AUC, and the available Balanced Accuracy values—not a choice based on Accuracy alone. This is a model-comparison result, not a clinical recommendation; independent validation is required before any real-world use.
