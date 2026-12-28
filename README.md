# Ames Housing Price Prediction

**An independent Python extension of the Fall 2026 Davis Data Science Club (DDSC) team project.**

Predict residential sale prices in Ames, Iowa, using Kaggle's [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) dataset. This extension asks whether a historical, manually cleaned regression workflow can be reproduced, whether training-only outlier treatment improves prediction, and how those choices interact with modern boosting models.

**William Glancy** · UC Davis, Managerial Economics / Statistics minor · DDSC Project Lead

## Key findings

- **Reproducibility:** The Python implementation recovered the original R validation MSE of approximately 0.013788, using the historical R split and preprocessing rather than a new random split.
- **Evaluation:** All 1,460 labeled houses were included in a fixed five-fold validation design. Manual and automated outlier treatment only remove training observations.
- **Model-dependent impact:** Removing difficult training observations improved OLS and Ridge on these folds, but neither removal method improved the original-feature CatBoost model.
- **Best exploratory model:** Native-category CatBoost using the expanded feature set and all training observations. The user-reported Kaggle score from that submission was 0.12450 (local 5-fold mean 0.12433).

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
