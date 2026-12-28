import unittest
from pathlib import Path
import numpy as np
from sklearn.model_selection import KFold
from src.preprocessing import read_housing, HousingPreprocessor, make_features, MANUAL_IDS
from src.models import HousingModel, rmse
from src.outliers import robust_flags, training_only_flags

ROOT = Path(__file__).resolve().parents[1]


class TestHousing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = read_housing(ROOT / "data/train.csv")

    def test_manual_benchmark(self):
        self.assertEqual(len(MANUAL_IDS), 61)
        self.assertEqual(self.train.Id.isin(MANUAL_IDS).sum(), 61)

    def test_features_and_target_exclusion(self):
        raw = self.train.iloc[:100]
        x = make_features(raw)
        np.testing.assert_array_equal(x.HouseAge, raw.YrSold - raw.YearBuilt)
        np.testing.assert_array_equal(x.TotalArea, raw.GrLivArea + raw.TotalBsmtSF)
        self.assertNotIn("SalePrice", x.columns)
        self.assertNotIn("Id", x.columns)
        self.assertTrue(x.loc[raw.Fireplaces.eq(0), "FireplaceQu"].eq("None").all())

    def test_fit_only_imputation_and_unseen_category(self):
        fit = self.train.iloc[:500].copy()
        holdout = self.train.iloc[500:510].copy()
        p = HousingPreprocessor().fit(fit)
        original_medians = p.medians.copy()
        holdout.loc[:, "LotFrontage"] = np.nan
        holdout.loc[:, "Neighborhood"] = "unseen_neighborhood"
        x = p.transform(holdout)
        self.assertTrue(x.LotFrontage.eq(p.frontage_fallback).all())
        self.assertTrue(original_medians.equals(p.medians))
        self.assertEqual(list(x.columns), p.columns)
        self.assertFalse(x.isna().any().any())

    def test_mad_flags(self):
        flags, scores = robust_flags(np.array([-1., -.5, 0., .5, 1., 50.]))
        self.assertTrue(flags[-1])
        self.assertEqual(flags.sum(), 1)

    def test_validation_coverage(self):
        seen = np.zeros(len(self.train))
        for tr, val in KFold(5, shuffle=True, random_state=42).split(self.train):
            self.assertEqual(len(set(tr) & set(val)), 0)
            seen[val] += 1
        self.assertTrue((seen == 1).all())

    def test_ridge_and_scores(self):
        fit = self.train.iloc[:400]
        val = self.train.iloc[400:470]
        model = HousingModel("ridge").fit(fit, np.log(fit.SalePrice.to_numpy()))
        p = model.predict(val)
        self.assertEqual(len(p), len(val))
        self.assertTrue(np.isfinite(p).all())
        self.assertEqual(rmse([1, 2], [1, 2]), 0)

if __name__ == "__main__":
    unittest.main()
