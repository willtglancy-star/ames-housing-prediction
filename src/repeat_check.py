"""Sensitivity check: a different five-fold partition, not an independent dataset."""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
from .preprocessing import read_housing
from .models import HousingModel, rmse
from .diverse_models import fit_all, WEIGHTS
from .domain_stack import predict_models, FIXED
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results"

def main():
    train=read_housing(ROOT/"data/train.csv")
    y=np.log(train.SalePrice.to_numpy());rows=[]
    names=["frozen_catboost","diverse_fixed_blend","domain_fixed_blend"]
    oof={n:np.empty(len(train)) for n in names}
    for fold,(tr,va) in enumerate(KFold(5,shuffle=True,random_state=2027).split(train),1):
        x,v=train.iloc[tr],train.iloc[va]
        cat=HousingModel("catboost_native",expanded=True).fit(x,y[tr]).predict(v)
        diverse=fit_all(x,y[tr],v)
        d=sum(w*(cat if k=="frozen_catboost" else diverse[k]) for k,w in WEIGHTS.items())
        dom=predict_models(x,y[tr],v)@FIXED
        for name,p in zip(names,[cat,d,dom]):
            oof[name][va]=p;rows.append({"fold":fold,"model":name,"log_rmse":rmse(y[va],p)})
        print(fold,[(n,round(rmse(y[va],p),5)) for n,p in zip(names,[cat,d,dom])],flush=True)
    s=pd.DataFrame(rows);s.to_csv(OUT/"repeat_fold_scores.csv",index=False)
    summary=s.groupby("model").log_rmse.agg(["mean","std"]).reset_index()
    summary["pooled_oof"]=summary.model.map({k:rmse(y,p) for k,p in oof.items()})
    summary.to_csv(OUT/"repeat_summary.csv",index=False)
    print(summary.to_string(index=False),flush=True)
if __name__=="__main__":
    warnings.filterwarnings("ignore",message="Found unknown categories")
    warnings.filterwarnings("ignore",message="X does not have valid feature names")
    with threadpool_limits(2):main()
