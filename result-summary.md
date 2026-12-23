# Top Model Evaluation Results

## Scope and comparison conventions

This summary covers only the five distinct XGBoost configurations listed in [top-result.csv](./top-result.csv), ranked by held-out test F1-score. Where a configuration has several recorded threshold evaluations, the listed result is its highest recorded test F1; non-default thresholds were selected using validation data. Test metrics come from the stratified 20% test split (random state 42). Tuning runs use a separate 15% validation split of the training portion (random state 42). Precision, Recall, and F1-score refer to the positive class (`Yes`); PR-AUC is average precision. No models were retrained.

CV F1 values in configuration labels identify the saved tuning runs; they are not used to rank the models. Selected hyperparameters are included where recorded. The saved output truncates the selected parameter dictionaries for the latest Stage 1 and Stage 2 results, and the earlier XGBoost notebook does not record per-strategy selected values; those values are not inferred.

## Top-performing models

| Rank | Model / configuration | Training approach | Sampling strategy | Threshold | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | XGBoost - Stage 1 winner (CV F1 0.423362) | Stage 1 RandomizedSearchCV | No Sampling; scale_pos_weight | 0.43 | 0.9440 | 0.5849 | 0.4559 | 0.5124 | 0.8837 | 0.5206 |
| 2 | XGBoost - Stage 2 winner (CV F1 0.439490) | Stage 2 focused GridSearchCV | No Sampling; scale_pos_weight | 0.46 | 0.9421 | 0.5686 | 0.4265 | 0.4874 | 0.8858 | 0.4989 |
| 3 | XGBoost - Stage 2 winner (CV F1 0.438876) | Stage 2 focused GridSearchCV | No Sampling; scale_pos_weight | 0.48 | 0.9440 | 0.5957 | 0.4118 | 0.4870 | 0.8791 | 0.5108 |
| 4 | XGBoost - Random Over-Sampling configuration | GridSearchCV; refit on train+validation | Random Over-Sampling | 0.50 | 0.9050 | 0.3689 | 0.6618 | 0.4737 | 0.8697 | 0.5048 |
| 5 | XGBoost - Stage 1 winner (CV F1 0.430366) | Stage 1 RandomizedSearchCV | No Sampling; scale_pos_weight | 0.46 | 0.9411 | 0.5625 | 0.3971 | 0.4655 | 0.8867 | 0.5056 |

## Performance analysis

The Stage 1 configuration at rank 1 has the highest test F1 and PR-AUC, giving it the strongest recorded balance of positive-class precision and recall among these five. The random over-sampling configuration at rank 4 has the highest recall, but its lower precision indicates a greater false-positive trade-off. Rank 5 has the highest ROC-AUC, suggesting stronger overall class ranking across thresholds, though its selected operating point has a lower F1 than rank 1. Rank 3 has the highest precision among the five, with lower recall than rank 1.

These results show different operating-point trade-offs rather than a universal winner on every metric. They are based on one held-out split and should be treated as comparative evidence, not as evidence of clinical readiness.

## Best Performing Model

The **XGBoost Stage 1 winner** with no resampling and `scale_pos_weight` is the overall best-performing configuration by held-out test F1. It used the Stage 1 RandomizedSearchCV approach and a **0.43 classification threshold**, selected from validation data using the balanced-accuracy criterion with a validation-precision floor.

On the held-out test set, it recorded **Accuracy 0.9440, Precision 0.5849, Recall 0.4559, F1-score 0.5124, ROC-AUC 0.8837, PR-AUC 0.5206, and Balanced Accuracy 0.7168**. Its selected parameter values are truncated in the saved notebook output and are therefore not reported here. Independent validation is needed before drawing conclusions beyond this recorded split.
