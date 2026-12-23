"""Fast regression tests. No network or foundation model checkpoints required."""

import sys, unittest
from pathlib import Path
from dataclasses import replace
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from carbench import Settings, TrainingMedians, prepare, make_fold, encode, prices
from carbench.data import fields, clean_listings
from carbench.classical import control, run_tree, base_cb, xgb_specs, search_cat


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = pd.read_csv(root / "data/listings.csv")
        cls.config = replace(Settings(), threads=2, max_rounds=25, patience=5)
        cls.d, cls.ids = prepare(cls.raw, cls.config)
        cls.fold = make_fold(cls.d, cls.ids, 42, cls.config)

    def test_normalization_preserves_source(self):
        original = self.raw.copy(deep=True)
        d, ids = prepare(self.raw, self.config)
        pd.testing.assert_frame_equal(original, self.raw)
        np.testing.assert_array_equal(ids, self.ids)
        self.assertEqual(len(d), 4104)

    def test_rows_only_removed_by_original_duplicate_key(self):
        original = self.raw
        keep = ~original.duplicated(subset=fields)
        self.assertEqual(len(original), 4116)
        self.assertEqual(int((~keep).sum()), 12)
        np.testing.assert_array_equal(self.d.row, np.flatnonzero(keep))
        self.assertEqual(original.payment_options.isna().sum(), 901)
        self.assertEqual(self.d.payment_options.isna().sum(), 896)
        self.assertEqual(int((original.payment_options.isna() & ~keep).sum()), 5)

    def test_payment_labels_and_counts_match_source_notebook(self):
        clean = self.fold.final.transform(self.d)
        self.assertEqual(
            clean.payment_options.value_counts().to_dict(),
            {"Cash": 3430, "Cash or Installment": 642, "Exchange": 17, "Installments": 15},
        )
        observed = self.d.payment_options.dropna()
        self.assertTrue(clean.loc[observed.index, "payment_options"].equals(observed))
        self.assertFalse(clean.isna().any().any())

    def test_training_mode_is_applied_to_unseen_rows(self):
        train = self.d.iloc[:4].copy()
        train["payment_options"] = ["Exchange", "Exchange", "Cash", np.nan]
        query = self.d.iloc[4:8].copy()
        query["payment_options"] = [np.nan, "Cash", "Cash", "Purchase"]
        fitted = TrainingMedians.fit(train)
        self.assertEqual(
            fitted.transform(query).payment_options.to_list(),
            ["Exchange", "Cash", "Cash", "Purchase"],
        )
        self.assertTrue(pd.isna(query.payment_options.iloc[0]))

    def test_engine_and_mileage_rules(self):
        self.assertEqual(self.d.engine_capacity_cc.isna().sum(), 1550)
        self.assertTrue(
            self.d.loc[self.d.fuel_type.eq("Electric"), "engine_capacity_cc"].eq(0).all()
        )
        self.assertFalse(self.d.loc[self.d.condition.eq("Used"), "kilometers"].lt(1000).any())
        self.assertFalse(
            self.d.loc[~self.d.fuel_type.eq("Electric"), "engine_capacity_cc"].lt(600).any()
        )
        self.assertFalse(self.d.color.eq("Blue- Navy Blue").any())

    def test_every_payment_label_is_allowed(self):
        rows = self.raw.iloc[:5].copy()
        rows["price"] = np.arange(1, 6) * 123000
        rows["payment_options"] = [
            "Exchange\nPrice Type",
            "Other",
            "Cash or Installment",
            np.nan,
            "Installments",
        ]
        fresh = clean_listings(rows, self.config.anchor_year)
        self.assertEqual(len(fresh), 5)
        self.assertEqual(
            fresh.payment_options.fillna("-").to_list(),
            ["Exchange", "Other", "Cash or Installment", "-", "Installments"],
        )

    def test_median_is_training_only(self):
        x = self.d.iloc[:4].copy()
        x["engine_capacity_cc"] = [1200, 1600, 2000, np.nan]
        z = self.d.iloc[12:14].copy()
        z["engine_capacity_cc"] = [99999, np.nan]
        fitted = TrainingMedians.fit(x)
        self.assertEqual(fitted.engine_cc, 1600)
        for frame in [x, z]:
            imputed = fitted.transform(frame)
            self.assertAlmostEqual(imputed.engine_capacity_cc_sqrt.iloc[-1], np.sqrt(1600))
            self.assertEqual(imputed.engine_missing.tolist()[-1], 1)
        self.assertTrue(pd.isna(z.engine_capacity_cc.iloc[-1]))

    def test_heldout_values_cannot_move_medians(self):
        f = self.fold
        counterfactual = self.d.copy()
        counterfactual.loc[f.test, ["engine_capacity_cc", "kilometers"]] = [17651, 987654]
        varied = make_fold(counterfactual, self.ids, 42, self.config)
        self.assertEqual(f.final, varied.final)
        self.assertEqual(f.inner, varied.inner)
        pd.testing.assert_frame_equal(f.X_dev, varied.X_dev)

    def test_group_and_target_isolation(self):
        f = self.fold
        self.assertEqual(set(self.ids[f.dev]) & set(f.groups), set())
        self.assertEqual(set(self.ids[f.train]) & set(self.ids[f.val]), set())
        self.assertFalse({"price", "price_log", "row"} & set(f.X_dev.columns))
        self.assertTrue(f.X_dev.merge(f.X_test).empty)
        self.assertEqual(len(f.test), 828)

    def test_unseen_category_does_not_enter_vocabulary(self):
        f = self.fold
        query = f.X_test.iloc[:2].copy()
        query["brand"] = "unseen_brand_for_testing"
        for mode in ["codes", "ohe"]:
            enc, _, right = encode(mode, f.X_train, query)
            self.assertNotIn(
                "unseen_brand_for_testing", enc.named_transformers_["cat"].categories_[0]
            )
            if mode == "codes":
                self.assertTrue((right[:, 0] == -1).all())
            else:
                size = len(enc.named_transformers_["cat"].categories_[0])
                self.assertEqual(right[:, :size].nnz, 0)

    def test_tiny_tree_refits_repeat(self):
        for spec in [base_cb, xgb_specs[2]]:
            a = run_tree(spec, self.fold, self.config)
            b = run_tree(spec, self.fold, self.config)
            np.testing.assert_allclose(a.prediction, b.prediction, rtol=1e-6)
            self.assertEqual(a.name, spec.name)

    def test_optimization_uses_best_trial(self):
        study, info = search_cat(self.fold, self.config, 2, False)
        self.assertEqual(info["best_params"], study.best_params)
        self.assertEqual(info["trial_number"], study.best_trial.number)
        self.assertAlmostEqual(info["validation_log_rmse"], study.best_value)

    def test_sgd_rare_missingness_is_finite(self):
        self.assertEqual(self.d.kilometers.isna().sum(), 145)
        result = control(self.fold, self.config, linear=True)
        self.assertTrue(np.isfinite(result.prediction).all())
        self.assertTrue(np.isfinite(result.train_prediction).all())
        self.assertLess(
            result.metrics(self.fold)["mae"],
            control(self.fold, self.config, False).metrics(self.fold)["mae"],
        )

    def test_inverse_target(self):
        y = [0.0, 100000.0, 5900000.0]
        np.testing.assert_allclose(prices(np.log1p(y)), y)


if __name__ == "__main__":
    unittest.main()
