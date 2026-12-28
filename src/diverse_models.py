"""Broader Ames regressions inspired by published model families, independently implemented.

All candidates use the original five outer folds. Feature transformations are
fitted on training rows only. Blends are predefined, not optimized on Kaggle.
"""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import Lasso, ElasticNet
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from .preprocessing import HousingPreprocessor, read_housing
from .blend_linear import add_ordinal_features
from .outliers import training_only_flags
from .models import rmse

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results"
CAT="catboost_native__none__expanded"
CANDIDATES=[
    ("lasso",False),("lasso",True),
    ("elastic_net",False),("elastic_net",True),
    ("kernel_polynomial",False),("kernel_polynomial",True),
    ("kernel_rbf",False),
    ("svr",False),("svr",True),
    ("gradient_boosting",False),
    ("xgboost",False),("lightgbm",False),
]
# Predetermined diversified blend of model families. Not chosen after looking at these scores.
WEIGHTS={"lasso_mad":.10,"kernel_polynomial_mad":.10,"svr_none":.15,
         "gradient_boosting_none":.10,"xgboost_none":.15,"lightgbm_none":.10,"frozen_catboost":.30}


def enrich(x):
    """Housing-domain formulas; each row is transformed independently."""
    x=add_ordinal_features(x)
    x["usable_sf"]=x.GrLivArea+x.BsmtFinSF1+x.BsmtFinSF2
    x["quality_living_area"]=x.OverallQual*x.GrLivArea
    x["quality_finished_area"]=x.OverallQual*x.usable_sf
    x["quality_age"]=x.OverallQual*x.HouseAge
    x["condition_age"]=x.OverallCond*x.HouseAge
    x["remodeled"]=(x.YearBuilt!=x.YearRemodAdd).astype(int)
    x["new_house"]=(x.HouseAge==0).astype(int)
    x["has_basement"]=(x.TotalBsmtSF>0).astype(int)
    x["has_garage"]=(x.GarageArea>0).astype(int)
    x["has_fireplace"]=(x.Fireplaces>0).astype(int)
    x["has_second_floor"]=(x["2ndFlrSF"]>0).astype(int)
    x["has_pool"]=(x.PoolArea>0).astype(int) if "PoolArea" in x else 0
    x["lot_coverage"]=x["1stFlrSF"]/(x.LotArea+1)
    x["garage_area_per_car"]=x.GarageArea/(x.GarageCars+.5)
    x["finished_basement_share"]=(x.BsmtFinSF1+x.BsmtFinSF2)/(x.TotalBsmtSF+1)
    x["second_floor_share"]=x["2ndFlrSF"]/(x.GrLivArea+1)
    x["sale_month"]=x.MoSold.astype(str)
    return x


def matrices(train,val):
    prep=HousingPreprocessor(expanded=True)
    a=enrich(prep.fit_transform(train))
    b=enrich(prep.transform(val))
    num=a.select_dtypes(include="number").columns.tolist()
    cat=[c for c in a if c not in num]
    for c in num:
        if a[c].min()>=0 and a[c].skew()>.75:
            a[c]=np.log1p(a[c])
            b[c]=np.log1p(b[c].clip(lower=0))
    enc=ColumnTransformer([("num",StandardScaler(),num),
        ("cat",OneHotEncoder(handle_unknown="ignore",sparse_output=False),cat)],sparse_threshold=0)
    return enc.fit_transform(a),enc.transform(b)


def model(kind):
    if kind=="lasso": return Lasso(alpha=.0005,max_iter=12000,tol=1e-5)
    if kind=="elastic_net": return ElasticNet(alpha=.0007,l1_ratio=.8,max_iter=12000,tol=1e-5)
    if kind=="kernel_polynomial": return KernelRidge(alpha=.25,kernel="polynomial",degree=2,coef0=2.,gamma=.002)
    if kind=="kernel_rbf": return KernelRidge(alpha=.035,kernel="rbf",gamma=.001)
    if kind=="svr": return SVR(C=20.,epsilon=.01,gamma=.0005)
    if kind=="gradient_boosting": return GradientBoostingRegressor(
        n_estimators=800,learning_rate=.035,max_depth=3,min_samples_leaf=5,loss="huber",
        subsample=.85,max_features=.75,random_state=42)
    if kind=="xgboost": return XGBRegressor(n_estimators=1000,learning_rate=.035,
        max_depth=3,min_child_weight=2,subsample=.85,colsample_bytree=.75,
        reg_lambda=2.,reg_alpha=.001,tree_method="hist",n_jobs=2,random_state=42)
    if kind=="lightgbm": return LGBMRegressor(n_estimators=1000,learning_rate=.035,
        num_leaves=8,max_depth=4,min_child_samples=12,reg_alpha=.01,reg_lambda=1.,
        subsample=.85,subsample_freq=1,colsample_bytree=.75,n_jobs=2,random_state=42,verbosity=-1)
    raise ValueError(kind)


def key(kind,remove): return kind+("_mad" if remove else "_none")


def fit_all(x,y,val):
    predictions={}
    flags=training_only_flags(x,y)
    for remove in (False,True):
        keep=~flags if remove else np.ones(len(x),bool)
        a,b=matrices(x.iloc[keep],val)
        for kind,flag in CANDIDATES:
            if flag!=remove:continue
            m=model(kind).fit(a,y[keep])
            predictions[key(kind,remove)]=m.predict(b)
    return predictions


def main():
    train=read_housing(ROOT/"data/train.csv")
    test=read_housing(ROOT/"data/test.csv")
    y=np.log(train.SalePrice.to_numpy())
    base=pd.read_csv(OUT/"oof_predictions.csv").set_index("Id")
    original=base.loc[train.Id,CAT].to_numpy()
    predictions={key(*c):np.empty(len(train)) for c in CANDIDATES}
    predictions["frozen_catboost"]=original
    scores=[]
    for fold,(tr,va) in enumerate(KFold(5,shuffle=True,random_state=42).split(train),1):
        p=fit_all(train.iloc[tr],y[tr],train.iloc[va])
        for k,v in p.items():
            predictions[k][va]=v
            scores.append({"model":k,"fold":fold,"log_rmse":rmse(y[va],v)})
        blend=sum(w*(p[k] if k!="frozen_catboost" else original[va]) for k,w in WEIGHTS.items())
        scores.append({"model":"diverse_fixed_blend","fold":fold,"log_rmse":rmse(y[va],blend)})
        scores.append({"model":"frozen_catboost","fold":fold,"log_rmse":rmse(y[va],original[va])})
        print("Fold",fold, sorted([(k,round(rmse(y[va],v),5)) for k,v in p.items()],key=lambda x:x[1]),"blend",rmse(y[va],blend),flush=True)
    predictions["diverse_fixed_blend"]=sum(w*predictions[k] for k,w in WEIGHTS.items())
    s=pd.DataFrame(scores);s.to_csv(OUT/"diverse_fold_scores.csv",index=False)
    summary=s.groupby("model").log_rmse.agg(["mean","std"]).reset_index()
    summary["pooled_oof"]=summary.model.map({k:rmse(y,v) for k,v in predictions.items()})
    summary=summary.sort_values("mean")
    summary.to_csv(OUT/"diverse_summary.csv",index=False)
    print(summary.to_string(index=False),flush=True)
    # Save OOF predictions locally for diagnostics; don't publish row-level values.
    pd.DataFrame({"Id":train.Id,**predictions}).to_csv(OUT/"diverse_oof_predictions.csv",index=False)
    test_preds=fit_all(train,y,test)
    cat=np.log(pd.read_csv(OUT/"submission.csv").set_index("Id").loc[test.Id,"SalePrice"].to_numpy())
    test_preds["frozen_catboost"]=cat
    test_preds["diverse_fixed_blend"]=sum(w*test_preds[k] for k,w in WEIGHTS.items())
    for k in ("diverse_fixed_blend",summary.iloc[0].model):
        prices=np.exp(test_preds[k]);assert np.isfinite(prices).all() and (prices>0).all() and len(prices)==1459
        pd.DataFrame({"Id":test.Id,"SalePrice":prices}).to_csv(OUT/f"{k}_submission.csv",index=False)
    pd.DataFrame({"Id":test.Id,**test_preds}).to_csv(OUT/"diverse_test_log_predictions.csv",index=False)
    (OUT/"diverse_metadata.json").write_text(json.dumps({"weights":WEIGHTS,"best_exploratory_model":summary.iloc[0].model,
        "kaggle_score":None,"outer_folds":5,"seed":42},indent=2)+"\n")
if __name__=="__main__":
    warnings.filterwarnings("ignore",message="Found unknown categories")
    warnings.filterwarnings("ignore",message="X does not have valid feature names")
    with threadpool_limits(2):main()
