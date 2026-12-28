"""Nested CatBoost search: inner folds select settings; outer folds only assess."""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
from .preprocessing import HousingPreprocessor, read_housing
from .models import make_encoder, rmse

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
SEED = 42
# A bounded, predeclared search. Evaluate checkpoints without retraining.
CONFIGS = [
    dict(name="native_d4", encoding="native", expanded=True, depth=4, learning_rate=.05, l2_leaf_reg=3, checkpoints=[500,900,1200]),
    dict(name="native_d6", encoding="native", expanded=True, depth=6, learning_rate=.05, l2_leaf_reg=3, checkpoints=[500,800,1000]),
    dict(name="onehot_d5", encoding="onehot", expanded=True, depth=5, learning_rate=.05, l2_leaf_reg=5, checkpoints=[500,900,1200]),
]
WEIGHTS = [0., .25, .5, .75, 1.]
KEYS = [(c["name"], n) for c in CONFIGS for n in c["checkpoints"]]


def fit_predict(config, x_train, y_train, x_val, checkpoints, seed=SEED):
    prep = HousingPreprocessor(expanded=config["expanded"])
    fit = prep.fit_transform(x_train)
    val = prep.transform(x_val)
    cat_features = None
    if config["encoding"] == "onehot":
        encoder = make_encoder(prep)
        fit = encoder.fit_transform(fit)
        val = encoder.transform(val)
    else:
        cat_features = prep.categorical
    model = CatBoostRegressor(iterations=max(checkpoints), depth=config["depth"],
        learning_rate=config["learning_rate"], l2_leaf_reg=config["l2_leaf_reg"],
        random_seed=seed, loss_function="RMSE", thread_count=2,
        max_ctr_complexity=1, one_hot_max_size=10, boosting_type="Plain",
        verbose=False, allow_writing_files=False)
    model.fit(fit, y_train, cat_features=cat_features)
    return {n: model.predict(val, ntree_end=n) for n in checkpoints}


def select_on_inner(x, y, seed, n_splits=2):
    predictions = {key: np.empty(len(x)) for key in KEYS}
    for inner, (tr, va) in enumerate(KFold(n_splits, shuffle=True, random_state=seed).split(x), 1):
        for c in CONFIGS:
            preds = fit_predict(c, x.iloc[tr], y[tr], x.iloc[va], c["checkpoints"])
            print(f"    completed {c['name']} in inner fold {inner}", flush=True)
            for n, pred in preds.items():
                predictions[(c["name"], n)][va] = pred
        print(f"  internal fold {inner}/{n_splits} complete", flush=True)
    scores = {k: rmse(y, v) for k, v in predictions.items()}
    native = min((k for k in KEYS if k[0].startswith("native")), key=scores.get)
    onehot = min((k for k in KEYS if k[0].startswith("onehot")), key=scores.get)
    weights = {w: rmse(y, w*predictions[native]+(1-w)*predictions[onehot]) for w in WEIGHTS}
    w = min(weights, key=weights.get)
    best = min(scores, key=scores.get)
    return native, onehot, w, best, scores, weights


def predict_key(key, x, y, val):
    c = next(c for c in CONFIGS if c["name"] == key[0])
    return fit_predict(c, x, y, val, [key[1]])[key[1]]


def main():
    train = read_housing(ROOT/"data/train.csv")
    test = read_housing(ROOT/"data/test.csv")
    y = np.log(train.SalePrice.to_numpy())
    outer = KFold(5, shuffle=True, random_state=SEED)
    old = pd.read_csv(OUT/"model_summary.csv").query('experiment == "catboost_native__none__expanded"').iloc[0]
    metrics, search_rows, blend_rows = [], [], []
    all_oof = {k: np.zeros(len(train)) for k in ("selected_native", "selected_onehot", "inner_best_single", "inner_selected_blend")}
    for fold, (tr, va) in enumerate(outer.split(train), 1):
        print(f"Outer fold {fold}/5: {len(tr)} search-training, {len(va)} untouched evaluation", flush=True)
        x, val = train.iloc[tr], train.iloc[va]
        native, onehot, w, best, scores, weights = select_on_inner(x, y[tr], 4200 + fold)
        for key, score in scores.items():
            search_rows.append({"outer_fold":fold,"config":key[0],"iterations":key[1],"inner_pooled_log_rmse":score})
        for weight, score in weights.items():
            blend_rows.append({"outer_fold":fold,"native_weight":weight,"inner_pooled_log_rmse":score})
        p_native = predict_key(native, x, y[tr], val)
        p_onehot = predict_key(onehot, x, y[tr], val)
        p_best = p_native if best == native else p_onehot
        variants = {"selected_native":p_native,"selected_onehot":p_onehot,
                    "inner_best_single":p_best,"inner_selected_blend":w*p_native+(1-w)*p_onehot}
        for kind, pred in variants.items():
            all_oof[kind][va] = pred
            metrics.append({"fold":fold,"procedure":kind,"native_config":native[0],
                "native_iterations":native[1],"onehot_config":onehot[0],"onehot_iterations":onehot[1],
                "best_single_config":best[0],"best_single_iterations":best[1],"native_weight":w,
                "outer_log_rmse":rmse(y[va],pred)})
        print(f"  native {native}; one-hot {onehot}; blend weight {w}; outer single {rmse(y[va],p_best):.5f}, blend {rmse(y[va],variants['inner_selected_blend']):.5f}",flush=True)
        # Progress checkpoint (also useful if stopped).
        pd.DataFrame(metrics).to_csv(OUT/"nested_fold_scores.csv",index=False)
        pd.DataFrame(search_rows).to_csv(OUT/"nested_search_scores.csv",index=False)
        pd.DataFrame(blend_rows).to_csv(OUT/"nested_blend_scores.csv",index=False)

    detail = pd.DataFrame(metrics)
    summary = detail.groupby("procedure").outer_log_rmse.agg(["mean","std"]).reset_index().rename(columns={"mean":"outer_mean_log_rmse","std":"outer_sd_log_rmse"})
    summary["pooled_oof_log_rmse"] = summary.procedure.map({k:rmse(y,v) for k,v in all_oof.items()})
    summary = summary.sort_values("outer_mean_log_rmse")
    summary.to_csv(OUT/"nested_summary.csv",index=False)
    print(summary.to_string(index=False),flush=True)
    # On all 1460 training houses, repeat inner selection (never touch Kaggle targets).
    print("Final full-data selection: 3 internal folds",flush=True)
    native, onehot, w, best, scores, weights = select_on_inner(train,y,4206,n_splits=3)
    p_native = predict_key(native,train,y,test)
    p_onehot = predict_key(onehot,train,y,test)
    variants = {"selected_native":p_native,"selected_onehot":p_onehot,
                "inner_best_single":p_native if best==native else p_onehot,
                "inner_selected_blend":w*p_native+(1-w)*p_onehot}
    # Commit to the predeclared inner-selected blend procedure. Other metrics are diagnostic.
    pred = variants["inner_selected_blend"]
    prices = np.exp(pred)
    assert len(prices)==1459 and (prices>0).all() and np.isfinite(prices).all()
    pd.DataFrame({"Id":test.Id,"SalePrice":prices}).to_csv(OUT/"tuned_submission.csv",index=False)
    pd.DataFrame([{"config":k[0],"iterations":k[1],"inner_pooled_log_rmse":v} for k,v in scores.items()]).to_csv(OUT/"final_search_scores.csv",index=False)
    metadata = {"outer_folds":5,"inner_folds":2,"final_inner_folds":3,"outer_seed":42,
        "final_selected_native":list(native),"final_selected_onehot":list(onehot),
        "final_native_weight":w,"final_best_single":list(best),"final_blend_inner_log_rmse":weights[w],
        "prior_fixed_cv_mean_log_rmse":float(old.mean_log_rmse),
        "prior_fixed_cv_pooled_log_rmse":float(old.pooled_oof_log_rmse),
        "prior_kaggle_log_rmse_user_reported":.12450,
        "new_kaggle_log_rmse":None,
        "candidate_procedure":"inner_selected_blend"}
    (OUT/"tuning_metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(metadata,flush=True)


if __name__=="__main__":
    warnings.filterwarnings("ignore",message="Found unknown categories")
    with threadpool_limits(limits=2):
        main()
