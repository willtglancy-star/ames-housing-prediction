"""Literature-informed narrow training rule and nested nonnegative stacking.

The known large/low-price rule comes from published Ames work. It is applied
only to fitting rows. All outer evaluation homes, including those matching the
rule, remain in the metric. Stacking weights are learned on inner OOF predictions.
"""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import KFold
from catboost import CatBoostRegressor
from threadpoolctl import threadpool_limits
from .preprocessing import read_housing
from .diverse_models import matrices, model
from .models import rmse

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results"
MODELS=["lasso","kernel_polynomial","svr","xgboost","lightgbm","catboost_onehot"]
FIXED=np.array([.15,.15,.15,.20,.10,.25])
PENALTY=.0002


def keep_domain(x):
    # External literature rule; labels from the current fitting subset only.
    return ~((x.GrLivArea>4000)&(x.SalePrice<300000)).to_numpy()


def predict_models(x,y,val):
    keep=keep_domain(x)
    a,b=matrices(x.iloc[keep],val)
    ans=[]
    for name in MODELS:
        m=(CatBoostRegressor(iterations=1000,depth=5,learning_rate=.05,l2_leaf_reg=5,
            random_seed=42,thread_count=2,verbose=False,allow_writing_files=False)
            if name=="catboost_onehot" else model(name))
        m.fit(a,y[keep])
        ans.append(m.predict(b))
    return np.column_stack(ans)


def weights_from_oof(p,y):
    # Convex log-price blend, shrunk toward a predefined diversified prior.
    def loss(w):return np.mean((y-p@w)**2)+PENALTY*np.sum((w-FIXED)**2)
    fit=minimize(loss,FIXED,method="SLSQP",bounds=[(0,1)]*len(FIXED),
                 constraints=[{"type":"eq","fun":lambda w:w.sum()-1}],
                 options={"ftol":1e-12,"maxiter":300})
    if not fit.success:raise RuntimeError(fit.message)
    return fit.x


def inner_oof(x,y,seed):
    p=np.empty((len(x),len(MODELS)))
    for tr,va in KFold(3,shuffle=True,random_state=seed).split(x):
        p[va]=predict_models(x.iloc[tr],y[tr],x.iloc[va])
    return p


def main():
    train=read_housing(ROOT/"data/train.csv")
    test=read_housing(ROOT/"data/test.csv")
    y=np.log(train.SalePrice.to_numpy())
    p=np.empty((len(train),len(MODELS)))
    meta=np.empty(len(train))
    fixed=np.empty(len(train))
    rows=[];weights=[]
    for fold,(tr,va) in enumerate(KFold(5,shuffle=True,random_state=42).split(train),1):
        x=train.iloc[tr];yy=y[tr]
        inner=inner_oof(x,yy,4300+fold)
        w=weights_from_oof(inner,yy)
        pred=predict_models(x,yy,train.iloc[va])
        p[va]=pred;meta[va]=pred@w;fixed[va]=pred@FIXED
        for name,v in zip(MODELS,pred.T):
            rows.append({"model":name+"_domain","fold":fold,"log_rmse":rmse(y[va],v)})
        rows += [{"model":"domain_stacked","fold":fold,"log_rmse":rmse(y[va],meta[va])},
                 {"model":"domain_fixed_blend","fold":fold,"log_rmse":rmse(y[va],fixed[va])}]
        weights.append({"fold":fold,"removed_fit_rows":int((~keep_domain(x)).sum()),**dict(zip(MODELS,w))})
        print(f"Fold {fold}: removal {(~keep_domain(x)).sum()}, stacked {rmse(y[va],meta[va]):.5f}, fixed {rmse(y[va],fixed[va]):.5f}, weights {w.round(3)}",flush=True)
        pd.DataFrame(rows).to_csv(OUT/"domain_stack_fold_scores.csv",index=False)
        pd.DataFrame(weights).to_csv(OUT/"domain_stack_weights.csv",index=False)
    pred_dict={name+"_domain":v for name,v in zip(MODELS,p.T)}
    pred_dict.update(domain_stacked=meta,domain_fixed_blend=fixed)
    s=pd.DataFrame(rows).groupby("model").log_rmse.agg(["mean","std"]).reset_index()
    s["pooled_oof"]=s.model.map({k:rmse(y,v) for k,v in pred_dict.items()})
    s=s.sort_values("mean");s.to_csv(OUT/"domain_stack_summary.csv",index=False)
    print(s.to_string(index=False),flush=True)
    w=weights_from_oof(p,y)
    test_preds=predict_models(train,y,test)
    for name,log in [("domain_stacked",test_preds@w),("domain_fixed_blend",test_preds@FIXED)]:
        prices=np.exp(log);assert len(prices)==1459 and np.isfinite(prices).all() and (prices>0).all()
        pd.DataFrame({"Id":test.Id,"SalePrice":prices}).to_csv(OUT/f"{name}_submission.csv",index=False)
    (OUT/"domain_stack_metadata.json").write_text(json.dumps({"full_training_rows_removed":int((~keep_domain(train)).sum()),
        "fixed_weights":dict(zip(MODELS,FIXED.tolist())),"final_nested_stack_weights":dict(zip(MODELS,w.tolist())),
        "weight_penalty":PENALTY,"outer_folds":5,"inner_folds":3,"kaggle_score":None},indent=2)+"\n")
    print("Final weights",w,flush=True)
if __name__=="__main__":
    warnings.filterwarnings("ignore",message="Found unknown categories")
    warnings.filterwarnings("ignore",message="X does not have valid feature names")
    with threadpool_limits(2):main()
