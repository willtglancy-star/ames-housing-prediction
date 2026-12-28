# Ames Housing Price Prediction

**An independent Python extension of the Fall 2026 Davis Data Science Club (DDSC) team project.**

Predict residential sale prices in Ames, Iowa, using Kaggle's [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) dataset. This extension asks whether a historical, manually cleaned regression workflow can be reproduced, whether training-only outlier treatment improves prediction, and how those choices interact with modern boosting models.

**William Glancy** · UC Davis, Managerial Economics / Statistics minor · DDSC Project Lead

**Best Kaggle result: 0.11850 log RMSE · rank 420 / 4,100 (top 10.2%) · 4.37% lower log RMSE than the Fall 2026 team model (user-reported December 27, 2026).**

## Key findings

- **Reproducibility:** The Python implementation recovered the original R validation MSE of approximately 0.013788, using the historical R split and preprocessing rather than a new random split.
- **Evaluation:** All 1,460 labeled houses were included in a fixed five-fold validation design. Manual and automated outlier treatment only remove training observations.
- **Model-dependent impact:** Removing difficult training observations improved OLS and Ridge on these folds, but neither removal method improved the original-feature CatBoost model.
- **Best first-stage model:** Native-category CatBoost using the expanded feature set and all training observations. The user-reported Kaggle score from that submission was 0.12450 (local 5-fold mean 0.12433).

## 1. Original team project

The Fall 2026 team used R, structural missingness rules, housing-specific engineered features, exploratory correlations, a historical list of 61 manually flagged houses, regression, regularization, boosting and a weighted ensemble.

Historical Kaggle submission history (lower is better):

| Model | Historical competition log RMSE |
|---|---:|
| CatBoost — no outlier removal | **0.12391** |
| CatBoost — alternate configuration | 0.12404 |
| Weighted ensemble | 0.12422 |
| Gradient boosting | 0.12754 |
| Ridge | 0.13750 |
| Linear regression | 0.14961 |

The historical scores come from the team's recorded submission screenshot. The exact second CatBoost configuration is not independently confirmed. The historical R files are preserved in the private archive; the new Python implementation is the reproducible extension.

## 2. Experimental design

1. Reproduce the R linear-regression baseline on its original 1,119/280 filtered split.
2. Use **shuffled 5-fold CV** (seed 42) on all 1,460 houses.
3. Fit imputation, encoding and model parameters in each training fold.
4. Compare OLS, Ridge, Huber regression and CatBoost with fixed settings, alongside a mean-prediction benchmark.
5. Compare three training treatments: all observations, retrospective manual removal, and inner-CV residual MAD removal.
6. Compare native-category and one-hot CatBoost, then retain more original predictors in an expanded native-category configuration.

The competition metric is log RMSE: the square root of the mean squared difference between predicted and actual natural log sale prices. See [METHODS.md](METHODS.md) for details and limitations.

## 3. Results

| Model | Predictor set | Removal | Mean log RMSE | Fold SD | Pooled OOF RMSE |
|---|---|---|---:|---:|---:|
| CatBoost (native) | expanded | None | **0.12433** | 0.01812 | 0.12538 |
| CatBoost (one-hot) | legacy | None | 0.12474 | 0.01904 | 0.12589 |
| CatBoost (native) | legacy | None | 0.12598 | 0.01577 | 0.12677 |
| CatBoost (native) | legacy | Manual¹ | 0.12604 | 0.01156 | 0.12646 |
| CatBoost (native) | legacy | Automated MAD | 0.12658 | 0.01555 | 0.12734 |
| Ridge | legacy | Automated MAD | 0.13610 | 0.04620 | 0.14223 |
| OLS | legacy | Automated MAD | 0.14066 | 0.04639 | 0.14666 |
| Ridge | legacy | Manual¹ | 0.14287 | 0.05132 | 0.15006 |
| Ridge | legacy | None | 0.14832 | 0.04248 | 0.15311 |
| Huber | legacy | None | 0.14866 | 0.04814 | 0.15477 |
| OLS | legacy | Manual¹ | 0.15111 | 0.05158 | 0.15799 |
| OLS | legacy | None | 0.18253 | 0.04342 | 0.18662 |
| Mean benchmark | legacy | None | 0.39878 | 0.02810 | 0.39958 |

¹ Manual selection is retrospective. The primary comparison uses identical held-out folds, but the historical list was informed by examination of the dataset. Lower is better. The mean across folds and pooled RMSE differ because RMSE is nonlinear.

![Model comparison on identical cross-validation folds](results/model_comparison.png)

![Effect of training-only outlier treatment](results/outlier_comparison.png)

### Outlier agreement

The original team manually flagged 61 houses using scatterplots and boxplots. The new retrospective out-of-fold MAD rule flagged 35 houses, with 7 overlapping the historical list. When selecting the 61 highest MAD scores for a count-matched comparison, 10 houses overlapped; random selection would have an expected overlap of 2.55. This is descriptive, not an inferential finding: both procedures may respond to similar housing characteristics.

A high-leverage home, an influential regression point, an unusual predictor profile and a high prediction error are different concepts. None necessarily indicates a data error. The automatic training-only rule is therefore evaluated by its effect on predictions, not by whether it reproduces the team's list.

Detailed results: [fold scores](results/fold_scores.csv) · [model summary](results/model_summary.csv) · [outlier overlap](results/outlier_overlap.csv) · [experiment log](results/experiment_log.md).

## Follow-up: nested tuning and blending

| Procedure | Mean outer log RMSE | Fold SD | Pooled OOF log RMSE |
|---|---:|---:|---:|
| Original fixed Python CatBoost | 0.12433 | 0.01812 | 0.12538 |
| Nested-selected CatBoost single model | 0.12342 | 0.01922 | 0.12461 |
| Nested-selected CatBoost blend | 0.12267 | 0.02003 | 0.12398 |
| **Fixed CatBoost + regularized-linear blend** | **0.12229** | 0.02154 | 0.12379 |

The first Python submission scored 0.12450 on Kaggle (user-reported). In the follow-up, inner-fold selection chose CatBoost depth, iteration count, encoding and blend weight; complementary Ridge/Elastic Net used inner-fold selection of regularization and train-only MAD treatment. A predeclared 70/30 CatBoost/linear blend improved four of five outer folds. The original CatBoost was previously selected on these same outer folds; comparisons remain exploratory, not independent post-selection estimates.

After reproducing the initial experiments, run `python -m src.tune_catboost` and `python -m src.blend_linear` to reproduce the results. See [nested fold scores](results/nested_fold_scores.csv) and [linear blend fold scores](results/linear_blend_fold_scores.csv).

## Expanded regression benchmark

Published Ames Housing approaches motivated adding Lasso, Elastic Net, kernel ridge (polynomial and RBF kernels), support-vector regression, gradient boosting, XGBoost, LightGBM, and a fixed diverse blend. We used independently implemented housing-domain features and identical outer folds, with no validation-row removal. [External references](REFERENCES.md) provide context.

| Selected model | Mean 5-fold log RMSE | Pooled OOF log RMSE |
|---|---:|---:|
| Diverse fixed blend | **0.12106** | 0.12311 |
| XGBoost | 0.12402 | 0.12525 |
| Lasso (training MAD removal) | 0.12552 | 0.12837 |
| Elastic Net (training MAD removal) | 0.12576 | 0.12870 |
| Gradient boosting | 0.12687 | 0.12850 |
| Polynomial kernel ridge (training MAD removal) | 0.12750 | 0.13229 |
| SVR (training MAD removal) | 0.12822 | 0.13203 |
| LightGBM | 0.12939 | 0.13075 |

See [all expanded results](results/diverse_summary.csv) and [fold scores](results/diverse_fold_scores.csv). The blend weights were specified before this evaluation. Its CV score is exploratory; the user subsequently reported an actual Kaggle score of **0.11850**, ranking **420 / 4,100**.

Run `python -m src.diverse_models` after the baseline. On macOS, if LightGBM cannot load libomp, install an appropriate OpenMP runtime or use the bundled scikit-learn runtime available in this environment:
```bash
export DYLD_LIBRARY_PATH="$(python -c 'import pathlib,sklearn; print(pathlib.Path(sklearn.__file__).parent / ".dylibs")')"
```

### Literature-informed narrow outlier rule and nested stacking

Published Ames work documents extreme large, low-price partial sales. We tested a narrow rule (above 4,000 sq ft and below $300,000), applying it **only on the fitting subset**. On all data it removes two homes rather than the original 61. We compare a fixed six-model blend and inner-CV learned nonnegative stacking weights across Lasso, kernel ridge, SVR, XGBoost, LightGBM and one-hot CatBoost.

| Procedure | Mean CV log RMSE | Pooled OOF log RMSE |
|---|---:|---:|
| Domain-rule fixed blend | **0.12059** | 0.12300 |
| Domain-rule nested stack | 0.12204 | 0.12454 |
| Diverse fixed blend (previous) | 0.12106 | 0.12311 |

The two literature-rule houses account for 20.46% of the diverse blend's squared out-of-fold loss. Excluding them from reporting would lower pooled RMSE to 0.10987, but **that is only a sensitivity diagnostic**, not our primary metric. The valid primary score includes all 1,460 houses. The rule is retrospective and literature-informed.

Run `python -m src.domain_stack` after the environment setup. See [stacking results](results/domain_stack_summary.csv) and [error sensitivity](results/error_sensitivity.json).

### Repeat-CV sensitivity check

We repeated the original frozen CatBoost and two leading fixed blends on a distinct shuffled five-fold partition (seed 2027), to check whether the original split favored one configuration.

| Model | Seed 42 mean | Seed 2027 mean | Average across partitions |
|---|---:|---:|---:|
| diverse_fixed_blend | 0.12106 | 0.11441 | 0.11773 |
| domain_fixed_blend | 0.12059 | 0.11886 | 0.11973 |
| frozen_catboost | 0.12433 | 0.11672 | 0.12052 |

The diverse fixed blend was selected based on both partitions and subsequently scored **0.11850** on Kaggle (rank 420 / 4,100, user-reported). The repeats use the same underlying houses and are not independent experiments. Reproduce with `python -m src.repeat_check`. See [repeated CV comparison](results/repeated_comparison.csv).

## 4. Reproduce the project

Tested with Python 3.14.10 on macOS.

```bash
git clone https://github.com/willtglancy-star/ames-housing-prediction.git
cd ames-housing-prediction
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download `train.csv` and `test.csv` from the [competition data page](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) and place the files in `data/`. The raw files are not tracked in Git.

```bash
python -m unittest discover -s tests -v
python -m src.run_experiments
python -m src.plot_results
```

The commands generate detailed result CSVs, charts and a local `results/submission.csv` with 1,459 positive sale price predictions. The historical R split is included so reproducing it does not require R; the generating R script is documented in the repository. To view the optional walkthrough, open [the notebook](notebooks/results_walkthrough.ipynb) in Jupyter after installing Jupyter separately.

## 5. Repository layout

```text
src/             Feature engineering, fold-fitted preprocessing, modeling, diagnostics
tests/           Tests for data rules, fold coverage, imputation and prediction
notebooks/       Guided results walkthrough
results/         Reproducible fold assignments, summaries, charts and experiment log
original_r/      Archived historical team analysis (private pending attribution review)
data/            Setup instructions; raw data excluded
```

## Limitations and next steps

The manually selected IDs and some historical feature choices reflect prior examination of the dataset. The manual benchmark is retrospective. The random-overlap calculation is descriptive rather than a formal p-value. Fixed hyperparameters and a single five-fold partition are appropriate for exploration but do not yield an independent post-selection estimate. More extensive nested/repeated CV, systematic tuning, and calibrated uncertainty estimates remain possible future work.

The original DDSC analysis was a collaborative team effort. The independent Python extension was developed by William Glancy with AI-assisted implementation, testing and documentation. See [original analysis attribution](original_r/README.md). The historical leaderboard score should not be conflated with the extension's cross-validation result. The first Python submission scored 0.12450 on Kaggle, as reported by the user.
