# Interview notes

**What did you do?** Led a Fall 2026 DDSC team project in R and subsequently developed an independent AI-assisted Python extension to reproduce and improve the evaluation. Be honest about the distinction: the team selected features and flagged outliers; the extension's implementation was assisted by AI.

**Why log prices?** The competition measures errors in log price, emphasizing relative differences rather than raw-dollar errors.

**What is cross-validation?** Fit on four fifths, predict the remaining fifth, repeat so every house is held out once. The same folds make controlled comparisons more meaningful.

**What is leakage?** Information from held-out observations can affect a model through imputation, encoding, feature selection, outlier filtering, or tuning. We fit learned preprocessing on training only and never delete validation examples.

**What does MAD identify?** Median absolute deviation robustly scales residuals. An extreme model residual is not proof that an observation is erroneous. Inner CV produces predictions for training examples without fitting on those examples.

**Why Cook's distance?** It measures a point's influence on OLS estimates, combining residual size and leverage. It is model dependent.

**Why is retrospective manual removal not unbiased?** The original team inspected the full dataset, so the list may reflect held-out targets. We preserve it as a benchmark, not an independent selection method.

**Why Ridge?** A coefficient penalty shrinks unstable estimates, helping with correlated and high-dimensional predictors.

**Why CatBoost?** It captures nonlinear relations and interactions and can handle categorical values directly; one-hot encoding and native categorical handling are separate experiments. Neither is guaranteed to win.

**What can we conclude?** The comparison is specific to this dataset, folds, preprocessing and fixed model settings. The new CV result is not the historical Kaggle score; model selection uses the same CV and may be optimistic. More validation and tuning are future work.

Before discussing the project in an interview, open the README, run the notebook or review the saved result tables, and make sure you can explain each answer in your own words.
