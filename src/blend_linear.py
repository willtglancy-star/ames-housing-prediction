"""Complementary regularized linear model, nested selection, and a fixed CatBoost blend.

The CatBoost predictions are from the original frozen five-fold candidate, not
predictions from models trained on the held-out houses.
"""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
from .preprocessing import HousingPreprocessor, read_housing
from .models import rmse
from .outliers import training_only_flags

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results"
CAT_KEY="catboost_native__none__expanded"
# Predeclared blend weights; no optimization using held-out labels.
CAT_WEIGHT=.70
CANDIDATES=[("ridge",10.,False),("ridge",10.,True),
            ("elastic",.0005,False),("elastic",.0005,True),
            ("elastic",.001,False),("elastic",.001,True),
            ("elastic",.002,False),("elastic",.002,True)]
QUALITY={"None":0,"Po":1,"Fa":2,"TA":3,"Gd":4,"Ex":5,"__UNKNOWN__":-1}
QUALITY_COLS=["ExterQual","ExterCond","BsmtQual","BsmtCond","HeatingQC","KitchenQual",
              "FireplaceQu","GarageQual","GarageCond","PoolQC"]


def add_ordinal_features(x):
    x=x.copy()
    for col in QUALITY_COLS:
        if col in x:
            x[f"{col}_ordinal"]=x[col].map(QUALITY).fillna(-1).astype(float)
    x["quality_area"]=x.OverallQual*x.TotalArea
    return x


def transform_pair(x_fit,x_val):
    p=HousingPreprocessor(expanded=True)
    a=add_ordinal_features(p.fit_transform(x_fit))
    b=add_ordinal_features(p.transform(x_val))
    num=a.select_dtypes(include="number").columns.tolist()
    cat=[c for c in a if c not in num]
    # Log transform skewed nonnegative numerical variables using fit rows only.
    for col in num:
        if a[col].min()>=0 and a[col].skew()>.75:
            a[col]=np.log1p(a[col])
            b[col]=np.log1p(b[col].clip(lower=0))
    enc=ColumnTransformer([
        ("numeric",StandardScaler(),num),
        ("category",OneHotEncoder(handle_unknown="ignore",sparse_output=False),cat),
    ],sparse_threshold=0)
    return enc.fit_transform(a),enc.transform(b)


def predictions(x,y,val,candidates):
    result={}
    for remove in sorted(set(c[2] for c in candidates)):
        keep=~training_only_flags(x,y) if remove else np.ones(len(x),bool)
        a,b=transform_pair(x.iloc[keep],val)
        for kind,alpha,flag in candidates:
            if flag!=remove: continue
            model=Ridge(alpha=alpha) if kind=="ridge" else ElasticNet(alpha=alpha,l1_ratio=.8,max_iter=10000,tol=1e-5)
            model.fit(a,y[keep]);result[(kind,alpha,flag)]=model.predict(b)
    return result


def select(x,y,seed):
    p={c:np.empty(len(x)) for c in CANDIDATES}
    for tr,va in KFold(3,shuffle=True,random_state=seed).split(x):
        fit=predictions(x.iloc[tr],y[tr],x.iloc[va],CANDIDATES)
        for c,v in fit.items():p[c][va]=v
    scores={c:rmse(y,v) for c,v in p.items()}
    return min(scores,key=scores.get),scores


def main():
    train=read_housing(ROOT/"data/train.csv")
    test=read_housing(ROOT/"data/test.csv")
    y=np.log(train.SalePrice.to_numpy())
    prior=pd.read_csv(OUT/"oof_predictions.csv").set_index("Id")
    p_cat=prior.loc[train.Id,CAT_KEY].to_numpy()
    p_linear=np.empty(len(train))
    rows=[]
    for fold,(tr,va) in enumerate(KFold(5,shuffle=True,random_state=42).split(train),1):
        choice,scores=select(train.iloc[tr],y[tr],4250+fold)
        p=predictions(train.iloc[tr],y[tr],train.iloc[va],[choice])[choice]
        p_linear[va]=p
        blend=CAT_WEIGHT*p_cat[va]+(1-CAT_WEIGHT)*p
        rec={"fold":fold,"model":choice[0],"alpha":choice[1],"mad_remove":choice[2],
             "linear_log_rmse":rmse(y[va],p),"fixed_catboost_log_rmse":rmse(y[va],p_cat[va]),
             "fixed_blend_log_rmse":rmse(y[va],blend)}
        rows.append(rec);print(rec,flush=True)
    d=pd.DataFrame(rows);d.to_csv(OUT/"linear_blend_fold_scores.csv",index=False)
    summary=d[["linear_log_rmse","fixed_catboost_log_rmse","fixed_blend_log_rmse"]].agg(["mean","std"]).T
    summary["pooled"]= [rmse(y,p_linear),rmse(y,p_cat),rmse(y,CAT_WEIGHT*p_cat+(1-CAT_WEIGHT)*p_linear)]
    summary.to_csv(OUT/"linear_blend_summary.csv")
    print(summary.to_string(),flush=True)
    choice,_=select(train,y,4256)
    p=predictions(train,y,test,[choice])[choice]
    old=pd.read_csv(OUT/"submission.csv").set_index("Id")
    cat=np.log(old.loc[test.Id,"SalePrice"].to_numpy())
    blend=np.exp(CAT_WEIGHT*cat+(1-CAT_WEIGHT)*p)
    assert np.isfinite(blend).all() and (blend>0).all() and len(blend)==1459
    pd.DataFrame({"Id":test.Id,"SalePrice":blend}).to_csv(OUT/"linear_blend_submission.csv",index=False)
    (OUT/"linear_blend_metadata.json").write_text(json.dumps({"fixed_catboost_weight":CAT_WEIGHT,"linear_model":choice[0],"alpha":choice[1],"mad_remove":choice[2],"kaggle_score":None},indent=2)+"\n")

if __name__=="__main__":
    warnings.filterwarnings("ignore",message="Found unknown categories")
    with threadpool_limits(1):
        main()
