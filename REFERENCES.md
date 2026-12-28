# External research and inspiration

The following public examples informed **choice of model families and experiment designs**, not copied implementations or third-party predictions. We wrote our own fold-aware code and retained every validation observation.

- [Serigne, Stacked Regressions: Top 4% on LeaderBoard (Kaggle)](https://www.kaggle.com/serigne/stacked-regressions-top-4-on-leaderboard) — diverse regularized models, kernel regression, boosting and stacking. The notebook page lists a best score of 0.11924.
- [Nanashi, House Prices Solution [top 1%] (Kaggle discussion)](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/discussion/83751) — Lasso, Ridge, SVR, gradient boosting, XGBoost, LightGBM and blending; author reports 0.10649 on the leaderboard. This is a third-party result, not a benchmark we verified.
- [Jessi Liu, House Prices — Advanced Regression](https://github.com/Jessi-Liu/house-prices-prediction) — a comparable educational project with model diversity, target encoding, and ensembles; the documented 0.1081 CV and 0.12071 leaderboard scores illustrate why local scores are not interchangeable with leaderboard scores.
- [Ames Housing data documentation (public mirror)](https://github.com/odsti/datasets/blob/main/ames_houses/DataDocumentation.txt) — the dataset author discusses unusual very large homes and partial sales.
- [paologentleman, House Prices: Advanced Regression Techniques](https://github.com/paologentleman/House-Prices-Advanced-Regression-Techniques) — example of the externally documented training rule, GrLivArea > 4000 and SalePrice < 300000. We test it on fitting rows only; we never score a filtered validation sample.

These sources help justify model diversity and a narrow, literature-informed outlier sensitivity test, not the accuracy of any new submission. Third-party scores depend on preprocessing, competition split, and the competition's rolling leaderboard; they should not be interpreted as directly comparable CV scores.
