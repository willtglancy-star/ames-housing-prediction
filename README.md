# Ames Housing Price Prediction

**Davis Data Science Club · UC Davis · Fall 2026**

I led a team working on Kaggle's [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) competition. We used housing characteristics from Ames, Iowa, to predict residential sale prices through exploratory analysis, feature engineering and regression.

After the club project ended, I continued the analysis in Python to compare our original approach with additional models and evaluate how the predictions held up under cross-validation.

## Results

| Project stage | Kaggle log RMSE |
|---|---:|
| Original DDSC team project (R) | 0.12391 |
| Independent project extension (Python) | **0.11850** |

The final submission ranked **430 out of 4,167 participants (top 10.3%)** on December 27, 2026, improving on our original score by 4.37%.

## Original team project

As project lead, I coordinated our research and brought the team's findings together into an R Markdown workflow. Our work included:

- Exploratory analysis using scatterplots, boxplots and correlation heatmaps.
- Cleaning missing values and identifying unusual housing observations.
- Engineering features for house age, renovation age, floor area and bathrooms.
- Comparing linear regression, regularized regression, gradient boosting and CatBoost.
- Creating and evaluating Kaggle submissions.

The original analysis is available in the [R project folder](original_r/), including the [initial R Markdown walkthrough](original_r/week4_baseline.Rmd) and [final modeling code](original_r/final_team_analysis.Rmd).

## Python extension

I wanted to explore whether our approach could be made more reproducible and how different models responded to outlier treatment. The extension preserves our original feature-engineering ideas while adding:

- Five-fold cross-validation and a second fold partition to assess consistency.
- Comparisons of the team's historical outliers with automated residual and influence diagnostics.
- Ridge, Lasso, Elastic Net, kernel ridge, SVR, gradient boosting, XGBoost, LightGBM and CatBoost.
- An ensemble of seven models, selected through local validation before submitting to Kaggle.

### Model comparison

| Model | Mean log RMSE across two five-fold partitions |
|---|---:|
| CatBoost | 0.12052 |
| Narrow outlier-rule ensemble | 0.11973 |
| Diverse regression ensemble | **0.11774** |

The diverse ensemble produced the best overall validation result and the final Kaggle submission. Outlier removal helped some traditional regression models, but did not consistently improve CatBoost.

![Outlier treatment and regression performance](results/outlier_comparison.png)

I kept all houses in the validation folds, including unusual ones. The repeated folds use the same underlying dataset, so they are useful for comparing models but do not constitute an independent test set.

## Reproduce the analysis

Download `train.csv` and `test.csv` from the [competition data page](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data) and place them in `data/`. The raw dataset and prediction files are not included in this repository.

```bash
git clone https://github.com/willtglancy-star/ames-housing-prediction.git
cd ames-housing-prediction
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m unittest discover -s tests -v
python -m src.run_experiments
python -m src.diverse_models
```

The final ensemble predictions are written to `results/diverse_fixed_blend_submission.csv`. Tested on macOS with Python 3.14.10. On macOS, LightGBM may require OpenMP; see the [methodology notes](METHODS.md#environment-notes) for setup.

## Explore the project

| Folder or file | Contents |
|---|---|
| [original_r/](original_r/) | Original DDSC team analysis |
| [src/](src/) | Python preprocessing, model training and evaluation |
| [notebooks/](notebooks/) | Results walkthrough |
| [results/](results/) | Validation results and experiment log |
| [METHODS.md](METHODS.md) | Detailed experimental design and limitations |
| [REFERENCES.md](REFERENCES.md) | Research and modeling references |

The original R analysis was completed collaboratively by the DDSC team. I led the project and continued it independently, using AI-assisted programming and testing for the Python extension.
