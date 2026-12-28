# Methodology and experiment design

## Question
Can we improve the validation design of the Fall 2026 DDSC Ames Housing project, determine whether training-only outlier removal helps, and compare linear regression with CatBoost?

## Historical reproduction
The original R Markdown removed 61 manually selected IDs (4.18% of 1,460 rows), split the remaining 1,399 with R seed 42 and used log1p(SalePrice). Its reported validation MSE was 0.013788 on 280 rows. We regenerate the split using R's sampling algorithm, store the IDs in `results/historical_split.csv`, and replicate the documented categorical modes, factor reference levels, medians, derived features and OLS. Differences caused by numerical treatment of rank deficiency may occur. Historical results are not directly comparable to new scores on all homes.

## Primary evaluation
- Five shuffled folds, seed 42, 1,168 training and 292 validation observations each.
- Every house is predicted once per configuration; no validation observations are deleted.
- Target = natural log of SalePrice. RMSE is calculated in log space, matching the competition. Dollar predictions use exp.
- Structural absence and row-local feature formulas are applied independently to each house. Imputation statistics, category encoders, and constant column decisions are fitted on training data only.
- Historical variable exclusions were informed by the original full-data project and are retained as a retrospective design decision, not a pristine preregistered feature-selection process. The expanded CatBoost experiment retains original components plus engineered features.
- The no-removal, manual-removal, and automated-removal treatments reuse identical validation folds. Models refit preprocessing on retained training rows.
- Fixed hyperparameters: Ridge alpha=10; CatBoost depth=6, learning rate=.05, 800 iterations; native and one-hot variants share these settings. Huber is an exploratory robust-regression comparator (epsilon 1.35, alpha=1, centered log target). The first Huber run at alpha=.01 hit the iteration limit; we increased regularization, centered the target, and increased the iteration budget to achieve numerical convergence, not as a score-driven search. No hyperparameter search or ensembling is performed. The old hand-selected ensemble was not optimized.
- Validation mean, fold standard deviation, pooled out-of-fold RMSE and training mean are reported. Fold SD is not an independent-sample confidence interval.

## Outlier strategy
The historical team used scatterplots and boxplots to flag houses; because the historical list used the full dataset, manual removal is a retrospective comparison.

Automatic detection runs an inner four-fold ridge regression **only on the outer training subset**. Its cross-fitted log residuals are centered by their median and scaled by 1.4826 times MAD (normal-consistent robust scale). A score above 3.5 is the predefined heuristic. Flagged rows are held out of final fitting only, never out of scoring. This is intended to identify difficult conditional predictions, not prove data errors.

Retrospective diagnostics compare this concept with full-dataset OOF ridge residuals and OLS studentized residuals, Cook's distance, and leverage. High leverage means unusual predictor patterns; Cook's distance estimates coefficient influence; large residuals indicate model disagreement. Diagnostics are not interchangeable with verified errors. Perfectly fitted singleton/leverage-one cases have undefined residual influence statistics and are not counted by those thresholds.

The top-61 residual comparison fixes the list size to match the historical list. The expected overlap under uniform random selection is K*n/N. The hypergeometric upper tail is reported *only as a random-overlap reference*, not a valid inferential p-value: manual and automated selections were based on the same dataset and may share selection signals. No claim of statistically proven outliers follows.

## Model selection and limitations
The best non-manual configuration on these exploratory folds is refitted on all eligible rows to generate a local Kaggle submission. Because the same CV results are used to select the candidate, its reported score may be optimistic. Nested or independent repeated evaluation, more sophisticated feature design, and tuning are useful future work. The Kaggle submission is not automatically uploaded. The historical leaderboard result is a separate external benchmark.

## Attribution
The original project was a team effort. This extension was developed independently by William Glancy with AI-assisted implementation and testing, preserving the historical decisions where possible. Original source attribution and caveats are in `original_r/README.md`.
