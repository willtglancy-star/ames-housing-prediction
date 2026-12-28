"""Reproduce historical split, run fixed-fold experiments, and render portfolio results."""
import argparse
import json
from pathlib import Path
import warnings
import platform

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from .preprocessing import read_housing, MANUAL_IDS
from .models import HousingModel, rmse, SEED
from .outliers import training_only_flags, robust_flags, influence_diagnostics, overlap_summary

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
EXPERIMENTS = [
    ("mean", "none", False),
    ("ols", "none", False),
    ("ridge", "none", False),
    ("huber", "none", False),
    ("catboost_onehot", "none", False),
    ("catboost_native", "none", False),
    ("ols", "manual", False),
    ("ridge", "manual", False),
    ("catboost_native", "manual", False),
    ("ols", "mad", False),
    ("ridge", "mad", False),
    ("catboost_native", "mad", False),
    ("catboost_native", "none", True),
]


def label(kind, treatment, expanded):
    return f"{kind}__{treatment}__{'expanded' if expanded else 'legacy'}"


def legacy_baseline(train):
    split_path = RESULTS / "historical_split.csv"
    if not split_path.exists():
        return {"status": "not reproduced; no historical split"}
    split = pd.read_csv(split_path).set_index("Id")["split"]
    idx = train.Id.map(split)
    tr = idx.eq("train")
    va = idx.eq("validation")
    y = np.log1p(train.SalePrice.to_numpy())
    model = HousingModel("ols", historical=True).fit(train.loc[tr], y[tr])
    pred = model.predict(train.loc[va])
    score = rmse(y[va], pred)
    return {"historical_reported_mse": 0.013788, "historical_reported_rmse": np.sqrt(0.013788),
            "python_mse": score**2, "python_rmse": score, "train_rows": int(tr.sum()),
            "validation_rows": int(va.sum()), "rank": int(model.model.rank_),
            "encoded_predictors": int(model.model.n_features_in_)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    train = read_housing(args.data_dir / "train.csv")
    test = read_housing(args.data_dir / "test.csv")
    assert train.Id.is_unique and test.Id.is_unique and set(train.Id).isdisjoint(test.Id)
    assert len(train) == 1460 and len(test) == 1459
    assert "SalePrice" not in test and (train.SalePrice > 0).all()
    y = np.log(train.SalePrice.to_numpy())
    legacy = legacy_baseline(train)
    print("Historical baseline:", legacy, flush=True)
    (RESULTS / "historical_baseline.json").write_text(json.dumps(legacy, indent=2) + "\n")

    cv = KFold(n_splits=args.folds, shuffle=True, random_state=SEED)
    assignment = np.empty(len(train), dtype=int)
    scores = []
    oof = {label(*e): np.empty(len(train)) for e in EXPERIMENTS}
    flags_log = []
    for fold, (tr, va) in enumerate(cv.split(train), 1):
        assignment[va] = fold
        x_fit, x_val = train.iloc[tr], train.iloc[va]
        y_fit, y_val = y[tr], y[va]
        manual = x_fit.Id.isin(MANUAL_IDS).to_numpy()
        mad = training_only_flags(x_fit, y_fit)
        masks = {"none": np.ones(len(tr), bool), "manual": ~manual, "mad": ~mad}
        flags_log.append({"fold": fold, "train_total": len(tr), "validation_total": len(va),
                          "manual_removed": int(manual.sum()), "mad_removed": int(mad.sum()),
                          "overlap": int((manual & mad).sum())})
        print(f"Fold {fold}: {len(tr)} train, {len(va)} validation, {manual.sum()} manual / {mad.sum()} MAD flags", flush=True)
        for kind, treatment, expanded in EXPERIMENTS:
            key = label(kind, treatment, expanded)
            keep = masks[treatment]
            model = HousingModel(kind, expanded=expanded).fit(x_fit.iloc[keep], y_fit[keep])
            prediction = model.predict(x_val)
            assert np.isfinite(prediction).all() and len(prediction) == len(va)
            oof[key][va] = prediction
            train_score = rmse(y_fit[keep], model.predict(x_fit.iloc[keep]))
            val_score = rmse(y_val, prediction)
            scores.append({"experiment": key, "model": kind, "treatment": treatment,
                           "features": "expanded" if expanded else "legacy", "fold": fold,
                           "training_rows": int(keep.sum()), "validation_rows": len(va),
                           "train_log_rmse": train_score, "validation_log_rmse": val_score})
            print(f"  {key}: {val_score:.5f}", flush=True)

    folds = pd.DataFrame({"Id": train.Id, "fold": assignment})
    folds.to_csv(RESULTS / "cv_folds.csv", index=False)
    pd.DataFrame(flags_log).to_csv(RESULTS / "fold_outlier_counts.csv", index=False)
    detailed = pd.DataFrame(scores)
    detailed.to_csv(RESULTS / "fold_scores.csv", index=False)
    summary = detailed.groupby(["experiment", "model", "treatment", "features"], sort=False).agg(
        mean_log_rmse=("validation_log_rmse", "mean"),
        sd_log_rmse=("validation_log_rmse", "std"),
        mean_train_log_rmse=("train_log_rmse", "mean"),
    ).reset_index()
    summary["pooled_oof_log_rmse"] = [rmse(y, oof[k]) for k in summary.experiment]
    summary["delta_vs_same_model_no_removal"] = [
        row.mean_log_rmse - summary.loc[summary.experiment.eq(label(row.model, "none", row.features == "expanded")), "mean_log_rmse"].iloc[0]
        for row in summary.itertuples()
    ]
    summary = summary.sort_values("mean_log_rmse")
    summary.to_csv(RESULTS / "model_summary.csv", index=False)
    pd.DataFrame({"Id": train.Id, "actual_log_price": y, **oof}).to_csv(RESULTS / "oof_predictions.csv", index=False)

    # Retrospective comparison: the OOF ridge scores reuse the main CV predictions.
    residual = y - oof[label("ridge", "none", False)]
    mad_flags, mad_score = robust_flags(residual)
    top61 = np.zeros(len(train), bool)
    top61[np.argsort(-mad_score, kind="stable")[:len(MANUAL_IDS)]] = True
    h, studentized, cook, rank = influence_diagnostics(train, y)
    sets = {
        "OOF residual MAD > 3.5": mad_flags,
        "OOF residual MAD top 61": top61,
        "OLS abs studentized residual > 3": np.abs(studentized) > 3,
        "OLS Cook distance > 4/n": cook > 4 / len(train),
        "OLS high leverage > 2p/n": h > 2 * rank / len(train),
    }
    overlap_summary(train.Id.to_numpy(), sets).to_csv(RESULTS / "outlier_overlap.csv", index=False)
    pd.DataFrame({"Id": train.Id, "manual_flag": train.Id.isin(MANUAL_IDS), "ridge_oof_residual": residual,
                  "mad_score": mad_score, "leverage": h, "studentized_residual": studentized,
                  "cooks_distance": cook}).to_csv(RESULTS / "outlier_diagnostics.csv", index=False)

    # Final candidate: retrospective manual-removal configurations are excluded from selection.
    best = summary.loc[summary.treatment.ne("manual")].iloc[0]
    keep = ~training_only_flags(train, y) if best.treatment == "mad" else np.ones(len(train), bool)
    final = HousingModel(best.model, expanded=best.features == "expanded").fit(train.iloc[keep], y[keep])
    prices = np.exp(final.predict(test))
    assert len(prices) == 1459 and np.isfinite(prices).all() and (prices > 0).all()
    pd.DataFrame({"Id": test.Id, "SalePrice": prices}).to_csv(RESULTS / "submission.csv", index=False)
    meta = {"seed": SEED, "folds": args.folds, "training_size": len(train), "test_size": len(test),
            "final_candidate": best.experiment, "final_training_rows": int(keep.sum()),
            "metric": "RMSE of natural log SalePrice", "python": platform.python_version(),
            "ols_diagnostic_rank": rank, "kaggle_submission": "not submitted"}
    (RESULTS / "run_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("\n", summary.to_string(index=False), flush=True)
    print("\nSelected candidate:", best.experiment, flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="Found unknown categories")
    # Limit BLAS threads for small, repeated fits and reproducible runtime.
    with threadpool_limits(limits=2):
        main()
