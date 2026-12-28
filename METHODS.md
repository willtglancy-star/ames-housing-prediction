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

## Follow-up optimization
CatBoost: five outer folds, two inner folds, three base settings with three iteration checkpoints each. The final full-data selection uses three inner folds. Select native and one-hot configurations and one of five blend weights based on inner OOF scores. A larger search was interrupted before completing an outer fold due to runtime, not for poor scores. The final search uses limited categorical interaction complexity (1), CatBoost one-hot threshold 10, and Plain boosting.

Regularized linear: three inner folds select Ridge alpha 10 or Elastic Net alpha .0005/.001/.002 with L1 ratio .8 and optional training-only MAD removal. Fold-fitted skew transformation and scaling, fixed ordinal quality codes and quality-area interactions improve feature representation. The original CatBoost OOF predictions are blended at a predeclared 70% log-price weight with 30% linear predictions. Because the original CatBoost configuration was selected on these previous outer folds, the comparison is conditional and exploratory. No new leaderboard scores were used to select parameters.

## Diverse regression families
Use fixed Lasso, Elastic Net, polynomial/RBF kernel ridge, SVR, Huber-loss GradientBoostingRegressor, XGBoost and LightGBM settings. Add fixed area/quality, age/condition, amenity-presence, ratio and ordinal-quality features. Fit imputation, skew-based log transforms, scaling and one-hot encoding on training only; compare optional cross-fitted training MAD exclusions. The diverse blend weights (Lasso .10, polynomial kernel ridge .10, SVR .15, gradient boosting .10, XGBoost .15, LightGBM .10 and frozen CatBoost .30) were specified before evaluation. The original CatBoost was historically selected on these same outer folds. The observed mean .12106 is exploratory, not an unbiased estimate after selecting among methods. See REFERENCES.md.

## Narrow domain rule and stacked regressions
Inspired by public Ames examples and the data documentation, we test GrLivArea > 4000 and SalePrice < 300000 only within fitting data. The rule retains all outer holdouts even when both extreme houses fall into one fold. It is externally informed and retrospective, not independent discovery. Fit Lasso, polynomial kernel ridge, SVR, XGBoost, LightGBM, and one-hot CatBoost on the retained subset. The fixed blend uses weights .15/.15/.15/.20/.10/.25; the nested blend optimizes nonnegative sum-to-one weights on three inner OOF folds with a .0002 quadratic penalty toward the fixed weights, then evaluates against each untouched outer validation fold. The full-data stack learns weights on full-training OOF predictions before refitting the base models. Fixed blend mean .12059 beat nested stack .12204; report both. No Kaggle feedback was used.

## Repeated fold sensitivity
Reevaluate the frozen CatBoost and two fixed blends on seed-2027 shuffled five-fold partition. All preprocessing and removals refit on each training portion; no outer labels tune weights. Average the two partition-level fold means and separately pool squared log errors across repeats. These repeats are correlated and not a fresh independent sample. Select the diverse fixed blend for the next submission as an exploratory choice based on both partitions.

## Environment notes

Tested on Python 3.14.10 on macOS. For macOS LightGBM import errors related to libomp, install an appropriate OpenMP runtime or, when available, use scikit-learn's bundled runtime:
```bash
export DYLD_LIBRARY_PATH="$(python -c 'import pathlib,sklearn; print(pathlib.Path(sklearn.__file__).parent / ".dylibs")')"
```

After `python -m src.run_experiments`, the detailed follow-up experiments can be reproduced with:
```bash
python -m src.plot_results
python -m src.tune_catboost
python -m src.blend_linear
python -m src.diverse_models
python -m src.domain_stack
python -m src.repeat_check
```

The final submission score was 0.11850 log RMSE (rank 430/4,167, as recorded by the project lead on Dec 27, 2026).
