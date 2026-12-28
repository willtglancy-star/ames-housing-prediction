"""Small, fixed model configurations; selection is exploratory, not tuned."""
import numpy as np
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge, LinearRegression, HuberRegressor

from .preprocessing import HousingPreprocessor

SEED = 42


def rmse(y, pred):
    return float(np.sqrt(np.mean(np.square(np.asarray(y) - np.asarray(pred)))))


def make_encoder(prep, scale=False):
    return ColumnTransformer([
        ("numeric", StandardScaler() if scale else "passthrough", prep.numeric),
        ("category", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), prep.categorical),
    ], sparse_threshold=0)


class HousingModel:
    def __init__(self, kind, expanded=False, historical=False):
        self.kind = kind
        self.prep = HousingPreprocessor(expanded=expanded, historical=historical)

    def fit(self, x, y):
        prepared = self.prep.fit_transform(x)
        if self.kind == "mean":
            self.mean = np.mean(y)
            return self
        if self.kind == "catboost_native":
            self.model = CatBoostRegressor(iterations=800, depth=6, learning_rate=0.05,
                loss_function="RMSE", random_seed=SEED, thread_count=4,
                verbose=False, allow_writing_files=False)
            self.model.fit(prepared, y, cat_features=self.prep.categorical)
        else:
            self.encoder = make_encoder(self.prep, scale=self.kind in {"ridge", "huber"})
            design = self.encoder.fit_transform(prepared)
            if self.kind == "ols":
                # Scaled columns improve numerical rank determination without changing OLS.
                self.ols_scale = np.where(np.std(design, axis=0) > 0, np.std(design, axis=0), 1)
                self.model = LinearRegression(tol=1e-9)
                design = design / self.ols_scale
            elif self.kind == "ridge":
                self.model = Ridge(alpha=10.0)
            elif self.kind == "huber":
                self.model = HuberRegressor(epsilon=1.35, alpha=1.0, max_iter=5000, tol=1e-5)
                self.target_center = float(np.mean(y))
            elif self.kind == "catboost_onehot":
                self.model = CatBoostRegressor(iterations=800, depth=6, learning_rate=0.05,
                    loss_function="RMSE", random_seed=SEED, thread_count=4,
                    verbose=False, allow_writing_files=False)
            else:
                raise ValueError(self.kind)
            self.model.fit(design, y - self.target_center if self.kind == "huber" else y)
            if self.kind == "huber" and self.model.n_iter_ >= self.model.max_iter:
                raise RuntimeError("Huber regression failed to converge")
        return self

    def predict(self, x):
        if self.kind == "mean":
            return np.full(len(x), self.mean)
        prepared = self.prep.transform(x)
        if self.kind == "catboost_native":
            return self.model.predict(prepared)
        design = self.encoder.transform(prepared)
        if self.kind == "ols":
            design = design / self.ols_scale
        return self.model.predict(design) + (self.target_center if self.kind == "huber" else 0)
