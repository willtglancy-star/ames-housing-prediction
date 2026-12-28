"""Shared, fold-fitted housing preprocessing. No targets or IDs enter features."""
from __future__ import annotations

import numpy as np
import pandas as pd

MANUAL_IDS = frozenset([
    6, 45, 54, 56, 94, 145, 186, 198, 206, 225, 250, 292,
    298, 305, 314, 331, 336, 347, 385, 452, 458, 496, 524,
    530, 571, 582, 584, 598, 636, 692, 707, 739, 770, 804,
    810, 811, 826, 844, 898, 899, 935, 955, 1047, 1062,
    1069, 1170, 1171, 1183, 1191, 1211, 1231, 1299, 1314,
    1329, 1347, 1351, 1387, 1397, 1424, 1438, 1460,
])
LEGACY_DROP = [
    "PoolQC", "MiscFeature", "Alley", "Fence", "GarageYrBlt", "GarageCond", "BsmtFinType2",
    "YrSold", "YearBuilt", "YearRemodAdd", "1stFlrSF", "2ndFlrSF",
    "BsmtFinSF1", "BsmtFinSF2", "GrLivArea", "TotalBsmtSF",
    "FullBath", "BsmtFullBath", "HalfBath", "BsmtHalfBath",
    "OpenPorchSF", "3SsnPorch", "EnclosedPorch", "ScreenPorch", "WoodDeckSF",
    "TotalFinishedSF", "GarageArea",
]


def read_housing(path):
    """Don't let a CSV reader treat the legitimate 'None' category as missing."""
    return pd.read_csv(path, keep_default_na=False, na_values=["NA", ""])


def make_features(frame: pd.DataFrame, expanded: bool = False) -> pd.DataFrame:
    """Row-local rules only: no estimated statistics are used here."""
    x = frame.drop(columns=["Id", "SalePrice", "LogSalePrice"], errors="ignore").copy()
    groups = [
        (x.Fireplaces.eq(0), ["FireplaceQu"]),
        (x.GarageCars.eq(0) & x.GarageArea.eq(0),
         ["GarageType", "GarageFinish", "GarageQual", "GarageCond"]),
        (x.TotalBsmtSF.eq(0),
         ["BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2"]),
    ]
    if expanded:
        groups += [(x.PoolArea.eq(0), ["PoolQC"])]
    for mask, cols in groups:
        for col in cols:
            x[col] = x[col].astype("object")
            x.loc[mask & x[col].isna(), col] = "None"
    if expanded:
        # The data dictionary uses NA for absence of these amenities.
        for col in ["Alley", "Fence", "MiscFeature"]:
            x[col] = x[col].fillna("None")
    x["HouseAge"] = x.YrSold - x.YearBuilt
    x["RemodAge"] = x.YrSold - x.YearRemodAdd
    x["TotalFinishedSF"] = x["1stFlrSF"] + x["2ndFlrSF"] + x.BsmtFinSF1 + x.BsmtFinSF2
    x["TotalArea"] = x.GrLivArea + x.TotalBsmtSF
    x["TotalBaths"] = x.FullBath + x.BsmtFullBath + 0.5 * (x.HalfBath + x.BsmtHalfBath)
    x["TotalPorchDeckSF"] = x.OpenPorchSF + x["3SsnPorch"] + x.EnclosedPorch + x.ScreenPorch + x.WoodDeckSF
    x["MSSubClass"] = x["MSSubClass"].astype(str)
    if not expanded:
        x = x.drop(columns=LEGACY_DROP)
    return x


class HousingPreprocessor:
    """Learn imputation, categories and constant-column decisions from fit rows only."""

    def __init__(self, *, expanded=False, historical=False):
        self.expanded = expanded
        self.historical = historical

    def fit(self, frame):
        x = make_features(frame, self.expanded)
        self.frontage = x.groupby("Neighborhood")["LotFrontage"].median()
        self.frontage_fallback = x["LotFrontage"].median()
        x["LotFrontage"] = x["LotFrontage"].fillna(x.Neighborhood.map(self.frontage)).fillna(self.frontage_fallback)
        self.numeric = x.select_dtypes(include="number").columns.tolist()
        self.categorical = [c for c in x.columns if c not in self.numeric]
        self.medians = x[self.numeric].median().fillna(0)
        self.modes = {}
        self.levels = {}
        for col in self.categorical:
            mode = x[col].mode()
            self.modes[col] = str(mode.iloc[0]) if len(mode) else "__UNKNOWN__"
            self.levels[col] = set(x[col].dropna().astype(str))
        cleaned = self._fill(x)
        self.columns = [c for c in x.columns if cleaned[c].nunique() > 1]
        self.numeric = [c for c in self.columns if c in self.numeric]
        self.categorical = [c for c in self.columns if c in self.categorical]
        return self

    def _fill(self, x):
        x = x.copy()
        x["LotFrontage"] = x["LotFrontage"].fillna(x.Neighborhood.map(self.frontage)).fillna(self.frontage_fallback)
        for col in self.numeric:
            x[col] = x[col].fillna(self.medians[col]).astype(float)
        for col in self.categorical:
            fill = self.modes[col] if self.historical else "__UNKNOWN__"
            values = x[col].astype("object")
            if self.historical:
                values = values.where(values.isin(self.levels[col]), fill)
            x[col] = values.fillna(fill).astype(str)
        return x

    def transform(self, frame):
        return self._fill(make_features(frame, self.expanded))[self.columns]

    def fit_transform(self, frame):
        return self.fit(frame).transform(frame)
