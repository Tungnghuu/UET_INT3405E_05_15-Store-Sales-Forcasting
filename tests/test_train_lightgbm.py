"""Small, deterministic checks for forecasting features and submission output."""
"""Small, deterministic checks for forecasting features and submission output."""

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from sales_features import make_features
from train_lightgbm import rmsle, split_validation, write_submission


def daily_history():
    dates = pd.date_range("2020-01-01", "2020-01-31", freq="D")
    return pd.DataFrame({
        "id": np.arange(len(dates)),
        "date": dates,
        "store_nbr": 1,
        "family": "FOOD",
        "sales": np.arange(1, len(dates) + 1, dtype=float),
        "onpromotion": 0,
    })


def target_rows(dates, stores=None, index=None):
    dates = pd.to_datetime(dates)
    return pd.DataFrame({
        "id": np.arange(100, 100 + len(dates)),
        "date": dates,
        "store_nbr": 1 if stores is None else stores,
        "family": "FOOD",
        "onpromotion": np.arange(len(dates)),
    }, index=index)


class FeatureTests(unittest.TestCase):
    def test_calendar_lag_does_not_shift_across_missing_day(self):
        history = daily_history()
        history = history.loc[history["date"] != pd.Timestamp("2020-01-16")]
        features = make_features(history, target_rows(["2020-02-01"]))
        self.assertTrue(pd.isna(features.iloc[0]["sales_lag_16"]))
        self.assertAlmostEqual(features.iloc[0]["sales_lag_21"], math.log1p(11), delta=1e-6)

    def test_rolling_window_ends_16_calendar_days_before_target(self):
        history = daily_history()
        history.loc[history["date"] > "2020-01-16", "sales"] = 1_000_000
        features = make_features(history, target_rows(["2020-02-01"]))
        expected_logs = np.log1p(np.arange(10, 17, dtype=float))
        self.assertAlmostEqual(features.iloc[0]["sales_roll_mean_7"], expected_logs.mean(), delta=1e-6)
        self.assertAlmostEqual(features.iloc[0]["sales_roll_std_7"], expected_logs.std(ddof=0), delta=1e-6)

    def test_rolling_window_ignores_missing_day_without_filling_zero(self):
        history = daily_history()
        history = history.loc[history["date"] != pd.Timestamp("2020-01-15")]
        features = make_features(history, target_rows(["2020-02-01"]))
        expected = np.log1p(np.array([10, 11, 12, 13, 14, 16], dtype=float)).mean()
        self.assertAlmostEqual(features.iloc[0]["sales_roll_mean_7"], expected, delta=1e-6)

    def test_original_target_order_and_index_survive_multiple_series(self):
        history = daily_history()
        second_store = history.copy()
        second_store["store_nbr"] = 2
        second_store["sales"] += 100
        history = pd.concat([history, second_store], ignore_index=True)
        targets = target_rows(
            ["2020-02-02", "2020-02-01", "2020-02-02"],
            stores=[2, 1, 1],
            index=pd.Index([42, 7, 99], name="original_row"),
        )
        features = make_features(history, targets)
        self.assertTrue(features.index.equals(targets.index))
        np.testing.assert_allclose(features["sales_lag_16"], np.log1p([117, 16, 17]))
        np.testing.assert_array_equal(features["onpromotion"], targets["onpromotion"])
        self.assertTrue({"date", "id", "sales"}.isdisjoint(features.columns))

    def test_heldout_sales_cannot_change_features_in_16_day_horizon(self):
        history = daily_history()
        targets = target_rows(pd.date_range("2020-02-01", "2020-02-16"))
        targets["sales"] = np.arange(1, 17, dtype=float)
        original = make_features(history, targets)

        changed_targets = targets.copy()
        changed_targets["sales"] = 1_000_000
        changed_targets["id"] += 100_000
        pd.testing.assert_frame_equal(original, make_features(history, changed_targets))

        # Even if a caller supplies those future observations in history,
        # horizon-safe lags must not use any of them for these 16 targets.
        with_future = pd.concat([history, changed_targets], ignore_index=True)
        pd.testing.assert_frame_equal(original, make_features(with_future, targets))

    def test_longer_horizon_moves_rolling_and_lags_back(self):
        features = make_features(daily_history(), target_rows(["2020-02-01"]), horizon=21)
        self.assertAlmostEqual(features.iloc[0]["sales_lag_21"], math.log1p(11), delta=1e-6)
        if "sales_lag_16" in features:
            self.fail("A 21-day horizon must not expose a 16-day sales lag")
        expected = np.log1p(np.arange(5, 12, dtype=float)).mean()
        self.assertAlmostEqual(features.iloc[0]["sales_roll_mean_7"], expected, delta=1e-6)


class TrainingOutputTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.output = self.root / "outputs" / "submission.csv"
        self.test = target_rows(["2020-02-01", "2020-02-02"])
        self.sample = pd.DataFrame({"id": self.test["id"].to_numpy(), "sales": [0.0, 0.0]})

    def test_validation_split_holds_out_calendar_days_not_row_count(self):
        train = daily_history()
        train = train.loc[~train["date"].isin(pd.to_datetime(["2020-01-20", "2020-01-21"]))]
        train = train.sample(frac=1, random_state=12)
        history, validation = split_validation(train, validation_days=16)
        self.assertEqual(len(history), 15)
        self.assertEqual(len(validation), 14)
        self.assertTrue((history["date"] < pd.Timestamp("2020-01-16")).all())
        self.assertTrue((validation["date"] >= pd.Timestamp("2020-01-16")).all())
        self.assertEqual(validation["date"].max(), pd.Timestamp("2020-01-31"))
        self.assertEqual(len(history) + len(validation), len(train))

    def test_rmsle_has_known_value(self):
        self.assertAlmostEqual(rmsle(np.array([15.0]), np.array([3.0])), math.log(4))
        self.assertAlmostEqual(
            rmsle(np.array([0.0, 3.0]), np.array([0.0, 1.0])), math.log(2) / math.sqrt(2)
        )

    def test_submission_preserves_ids_and_predictions(self):
        self.test["id"] = [111, 100]
        self.sample["id"] = [111, 100]
        count = write_submission(self.test, self.sample, np.array([1.25, 0.0]), self.output)
        self.assertEqual(count, 2)
        result = pd.read_csv(self.output)
        self.assertEqual(list(result.columns), ["id", "sales"])
        self.assertEqual(result["id"].tolist(), [111, 100])
        np.testing.assert_allclose(result["sales"], [1.25, 0.0])

    def test_id_mismatch_preserves_existing_output(self):
        self.output.parent.mkdir()
        original = b"previous valid submission\n"
        self.output.write_bytes(original)
        self.sample["id"] = self.sample["id"].iloc[::-1].to_numpy()
        with self.assertRaises(ValueError):
            write_submission(self.test, self.sample, np.array([1.0, 2.0]), self.output)
        self.assertEqual(self.output.read_bytes(), original)

    def test_invalid_prediction_values_or_count_cannot_replace_output(self):
        self.output.parent.mkdir()
        original = b"previous valid submission\n"
        self.output.write_bytes(original)
        for predictions in ([1.0], [1.0, 2.0, 3.0], [1.0, np.nan], [np.inf, 1.0], [-1.0, 1.0]):
            with self.subTest(predictions=predictions):
                with self.assertRaises(ValueError):
                    write_submission(self.test, self.sample, np.array(predictions), self.output)
                self.assertEqual(self.output.read_bytes(), original)

    def test_sample_and_test_count_mismatch_is_rejected(self):
        for sample in (self.sample.iloc[:1], pd.concat([self.sample, self.sample.iloc[:1]])):
            with self.subTest(rows=len(sample)):
                with self.assertRaises(ValueError):
                    write_submission(self.test, sample, np.array([1.0, 2.0]), self.output)
                self.assertFalse(self.output.exists())

    def test_duplicate_negative_or_noninteger_ids_are_rejected(self):
        for ids in ([100, 100], [-1, 101], [100.5, 101], ["bad", "101"]):
            with self.subTest(ids=ids):
                test = self.test.copy()
                sample = self.sample.copy()
                test["id"] = ids
                sample["id"] = ids
                with self.assertRaises(ValueError):
                    write_submission(test, sample, np.array([1.0, 2.0]), self.output)
                self.assertFalse(self.output.exists())

    def test_sample_header_must_be_exact(self):
        for sample in (self.sample[["sales", "id"]], self.sample.assign(extra=0)):
            with self.subTest(columns=list(sample.columns)):
                with self.assertRaises(ValueError):
                    write_submission(self.test, sample, np.array([1.0, 2.0]), self.output)

    def test_protected_input_path_cannot_be_overwritten(self):
        source = self.root / "train.csv"
        original = b"source training data\n"
        source.write_bytes(original)
        with self.assertRaises(ValueError):
            write_submission(
                self.test, self.sample, np.array([1.0, 2.0]), source,
                protected_paths=(source,),
            )
        self.assertEqual(source.read_bytes(), original)

    def test_tiny_cpu_cli_validates_refits_and_exports_in_temporary_directory(self):
        data_dir = self.root / "cli_data"
        data_dir.mkdir()
        train = pd.MultiIndex.from_product(
            [pd.date_range("2020-01-01", periods=100), [1, 2], ["FOOD", "BEAUTY"]],
            names=["date", "store_nbr", "family"],
        ).to_frame(index=False)
        train.insert(0, "id", np.arange(len(train)))
        train["onpromotion"] = np.arange(len(train)) % 3
        train["sales"] = (
            10 + 3 * train["store_nbr"] + train["date"].dt.day_of_week
            + 5 * train["family"].eq("FOOD") + 2 * train["onpromotion"]
        )
        test = pd.MultiIndex.from_product(
            [pd.date_range(train["date"].max() + pd.Timedelta(days=1), periods=16),
             [1, 2], ["FOOD", "BEAUTY"]],
            names=["date", "store_nbr", "family"],
        ).to_frame(index=False)
        test.insert(0, "id", np.arange(len(train), len(train) + len(test)))
        test["onpromotion"] = np.arange(len(test)) % 3
        sample = pd.DataFrame({"id": test["id"], "sales": 0})
        train.to_csv(data_dir / "train.csv", index=False)
        test.to_csv(data_dir / "test.csv", index=False)
        sample.to_csv(data_dir / "sample_submission.csv", index=False)
        artifacts = self.root / "artifacts"
        result = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "train_lightgbm.py"),
             "--data-dir", str(data_dir), "--output", str(self.output),
             "--artifacts-dir", str(artifacts), "--train-days", "60",
             "--n-estimators", "4", "--num-leaves", "7", "--threads", "1"],
            cwd=self.root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            timeout=45,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        submission = pd.read_csv(self.output)
        np.testing.assert_array_equal(submission["id"], test["id"])
        self.assertTrue(np.isfinite(submission["sales"]).all())
        self.assertTrue((submission["sales"] >= 0).all())
        report = json.loads((artifacts / "metrics" / "lightgbm.json").read_text(encoding="utf-8"))
        self.assertEqual(report["submission_rows"], len(test))
        self.assertEqual(report["validation_rows"], 16 * 4)
        self.assertTrue(1 <= report["best_iteration"] <= 4)
        self.assertTrue((artifacts / "models" / "lightgbm.txt").is_file())


if __name__ == "__main__":
    unittest.main()
