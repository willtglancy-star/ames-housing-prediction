# Experiment log

Run: December 27, 2026 · Python 3.14.10 · seed 42 · five fixed outer folds. All model configurations used matching validation IDs. The first Python candidate was submitted by the user and scored 0.12450 (user-reported).

## Historical reproduction

- Question: Can Python recover the old filtered R baseline?
- Configuration: original 61 exclusions, original R seed-42 split, original project rules, log1p and OLS.
- Result: Python MSE 0.0137881075 vs documented R MSE 0.013788 (rounded); Python RMSE 0.11742277.
- Limitation: historical holdout excludes difficult houses; not directly comparable to modern CV.

## Controlled experiments

| Configuration | Research question | Mean CV | Fold SD | Interpretation |
|---|---|---:|---:|---|
| catboost_native__none__expanded | Does retaining original predictors improve native CatBoost? | 0.12433 | 0.01812 | Delta -0.00166 vs native CatBoost on legacy features. |
| catboost_onehot__none__legacy | How does one-hot CatBoost perform? | 0.12474 | 0.01904 | Fixed boosting settings; compare native encoding on same predictors. |
| catboost_native__none__legacy | Does native categorical handling improve CatBoost? | 0.12598 | 0.01577 | Delta +0.00125 vs one-hot on legacy predictors. |
| catboost_native__manual__legacy | Does historical removal help? | 0.12604 | 0.01156 | Delta +0.00006 vs same model with all rows; retrospective. |
| catboost_native__mad__legacy | Does inner-CV residual MAD help? | 0.12658 | 0.01555 | Delta +0.00059 vs same model with all rows. |
| ridge__mad__legacy | Does inner-CV residual MAD help? | 0.13610 | 0.04620 | Delta -0.01222 vs same model with all rows. |
| ols__mad__legacy | Does inner-CV residual MAD help? | 0.14066 | 0.04639 | Delta -0.04187 vs same model with all rows. |
| ridge__manual__legacy | Does historical removal help? | 0.14287 | 0.05132 | Delta -0.00545 vs same model with all rows; retrospective. |
| ridge__none__legacy | What is the no-removal model benchmark? | 0.14832 | 0.04248 | Baseline for controlled comparisons. |
| huber__none__legacy | What is the no-removal model benchmark? | 0.14866 | 0.04814 | Baseline for controlled comparisons. |
| ols__manual__legacy | Does historical removal help? | 0.15111 | 0.05158 | Delta -0.03142 vs same model with all rows; retrospective. |
| ols__none__legacy | What is the no-removal model benchmark? | 0.18253 | 0.04342 | Baseline for controlled comparisons. |
| mean__none__legacy | What is the no-removal model benchmark? | 0.39878 | 0.02810 | Baseline for controlled comparisons. |

## Unsuccessful initial experiment

Huber with alpha=0.01 and 2,000 iterations failed to converge. Numerical repair: center the target, increase alpha to 1.0 and allow 5,000 iterations; revised run converged in all five folds. This is disclosed as a numerical configuration change, not a hyperparameter search. The nonconverged scores are not used.

## Limits

The historical list and legacy feature decisions are retrospective. The selected candidate is the exploratory winner on the observed folds, not an independently tested or tuned model. All hypergeometric tail values are descriptive references only. See METHODS.md.
