"""Generate report figures from the saved experiment tables."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1] / "results"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "font.family": "sans-serif",
                     "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff"})
s = pd.read_csv(ROOT / "model_summary.csv")
names = {"ols":"OLS","ridge":"Ridge","huber":"Huber","catboost_native":"CatBoost (native)",
         "catboost_onehot":"CatBoost (one-hot)","mean":"Mean prediction"}
base = s[s.treatment.eq("none") & s.model.ne("mean")].sort_values("mean_log_rmse", ascending=False)
fig, ax = plt.subplots(figsize=(10.5, 5.2), layout="constrained")
labels = [names[r.model] + (" + expanded features" if r.features == "expanded" else "") for r in base.itertuples()]
ax.barh(labels, base.mean_log_rmse, xerr=base.sd_log_rmse,
        color=["#007d78" if v == base.mean_log_rmse.min() else "#567d9f" for v in base.mean_log_rmse],
        alpha=.95, height=.63, error_kw={"capsize":4,"ecolor":"#52616a","lw":1})
for i, row in enumerate(base.itertuples()):
    ax.text(row.mean_log_rmse + row.sd_log_rmse + .003, i, f"{row.mean_log_rmse:.4f}", va="center")
ax.set_xlim(0, max((base.mean_log_rmse + base.sd_log_rmse))*1.25)
ax.set_xlabel("Mean validation log RMSE (lower is better); error bars = fold SD")
ax.set_title("Model comparison on identical validation folds\nNo outlier removal • fixed model settings", loc="left")
ax.grid(axis="x", alpha=.18)
fig.savefig(ROOT/"model_comparison.png", dpi=180)
plt.close(fig)

subset = s[s.model.isin(["ols","ridge","catboost_native"]) & s.features.eq("legacy")]
fig, ax = plt.subplots(figsize=(9.5, 4.8), layout="constrained")
models = ["ols","ridge","catboost_native"]
positions = np.arange(len(models))
colors = {"none":"#567d9f","manual":"#bb7544","mad":"#007d78"}
for i, (tr, pretty) in enumerate([("none","All observations"),("manual","Manual (retrospective)"),("mad","Cross-fitted MAD")]):
    t = subset[subset.treatment.eq(tr)].set_index("model").loc[models]
    ax.bar(positions+(i-1)*.25, t.mean_log_rmse, width=.23, color=colors[tr], label=pretty)
    for x, v in zip(positions+(i-1)*.25, t.mean_log_rmse):
        ax.text(x, v+.002, f"{v:.3f}", ha="center", fontsize=9)
ax.set_xticks(positions, [names[n] for n in models])
ax.set_ylim(0, subset.mean_log_rmse.max()*1.18)
ax.set_ylabel("Mean validation log RMSE")
ax.set_title("Effect of training-only outlier treatment", loc="left")
ax.legend(frameon=False, loc="upper right")
ax.grid(axis="y", alpha=.18)
fig.savefig(ROOT/"outlier_comparison.png", dpi=180)
plt.close(fig)
