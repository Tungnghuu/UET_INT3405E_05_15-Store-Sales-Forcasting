"""Run the notebook's model and ensemble cells on small, isolated data."""

import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_notebook_workflow as workflow


class NotebookModelTests(unittest.TestCase):
    def setUp(self):
        self.fixture = workflow.NotebookWorkflowTests()
        self.fixture.setUpClass()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def prepare_namespace(self):
        namespace = self.fixture.prepare_namespace()
        namespace["xgb"] = xgb
        namespace["XGB_MODEL_PARAMETERS"].update(
            n_jobs=1, max_depth=3, min_child_weight=1,
        )
        return namespace

    def execute(self, heading, namespace):
        self.fixture.execute(heading, namespace)

    def fit_models(self):
        namespace = self.prepare_namespace()
        for heading in ("### 7.2.", "### 7.5.", "### 7.6.",
                        "### 8.1.", "### 8.4.", "### 8.5."):
            self.execute(heading, namespace)
        return namespace

    def assert_submission(self, path, namespace):
        submission = pd.read_csv(path)
        self.assertEqual(list(submission.columns), ["id", "sales"])
        np.testing.assert_array_equal(submission["id"], namespace["test"]["id"])
        self.assertTrue(np.isfinite(submission["sales"]).all())
        self.assertTrue((submission["sales"] >= 0).all())

    def test_xgboost_refit_exports_matching_submission_and_loadable_model(self):
        namespace = self.fit_models()
        self.assert_submission(namespace["XGB_OUTPUT_PATH"], namespace)
        report = json.loads(namespace["XGB_REPORT_PATH"].read_text(encoding="utf-8"))
        self.assertEqual(report["submission_rows"], len(namespace["test"]))
        self.assertEqual(report["train_days"], 40)
        self.assertTrue(np.isfinite(report["xgboost_rmsle"]))
        restored = xgb.XGBRegressor()
        restored.load_model(namespace["XGB_MODEL_PATH"])
        self.assertGreater(restored.get_booster().num_boosted_rounds(), 0)

    def test_ensemble_checks_configuration_and_validation_ids_before_writing(self):
        namespace = self.fit_models()
        self.execute("## 9. Ensemble", namespace)
        self.assert_submission(namespace["ENSEMBLE_OUTPUT_PATH"], namespace)
        report = json.loads(namespace["ENSEMBLE_REPORT_PATH"].read_text(encoding="utf-8"))
        self.assertAlmostEqual(report["weight_lightgbm"] + report["weight_xgboost"], 1.0)
        self.assertLessEqual(report["ensemble_rmsle"], report["equal_blend_rmsle"] + 1e-12)

        paths = [namespace["ENSEMBLE_OUTPUT_PATH"], namespace["ENSEMBLE_REPORT_PATH"],
                 namespace["OUTPUT_DIR"] / "predictions" / "ensemble_validation.csv"]
        previous = {path: path.read_bytes() for path in paths}
        writer = Mock(wraps=namespace["write_submission"])
        namespace["write_submission"] = writer
        original_parameters = copy.deepcopy(namespace["MODEL_PARAMETERS"])
        namespace["MODEL_PARAMETERS"]["num_leaves"] += 1
        with self.assertRaises(RuntimeError):
            self.execute("## 9. Ensemble", namespace)
        namespace["MODEL_PARAMETERS"] = original_parameters
        original_validation = namespace["xgb_validation_output"]
        namespace["xgb_validation_output"] = original_validation.iloc[::-1].copy()
        with self.assertRaises((RuntimeError, ValueError)):
            self.execute("## 9. Ensemble", namespace)
        writer.assert_not_called()
        for path, contents in previous.items():
            self.assertEqual(path.read_bytes(), contents)

    def test_direct_groups_cover_every_row_and_export_predictions(self):
        namespace = self.prepare_namespace()
        namespace["RUN_DIRECT_MULTI_HORIZON"] = True
        self.assertEqual(namespace["HORIZON_GROUPS"], ((1, 2), (3, 5), (6, 9), (10, 16)))
        for heading in ("### 10.1.", "### 10.2.", "### 10.3.", "### 10.4."):
            self.execute(heading, namespace)
        self.assert_submission(namespace["DIRECT_OUTPUT_PATH"], namespace)
        report = json.loads(namespace["DIRECT_REPORT_PATH"].read_text(encoding="utf-8"))
        self.assertEqual(report["horizon_groups"], [[1, 2], [3, 5], [6, 9], [10, 16]])
        self.assertEqual(report["submission_rows"], len(namespace["test"]))
        self.assertTrue(np.isfinite(report["direct_ensemble_rmsle"]))
        validation = pd.read_csv(namespace["OUTPUT_DIR"] / "predictions" / "direct_ensemble_validation.csv")
        np.testing.assert_array_equal(validation["id"], namespace["validation"]["id"])
        self.assertTrue(np.isfinite(validation["prediction"]).all())

    def test_direct_validation_features_ignore_future_oil_prices(self):
        namespace = self.prepare_namespace()
        namespace["RUN_DIRECT_MULTI_HORIZON"] = True
        dates = pd.date_range(namespace["train"]["date"].min(), namespace["test"]["date"].max())
        oil = pd.DataFrame({"date": dates, "dcoilwtico": 30.0 + np.arange(len(dates))})
        namespace["AUX_DATA"] = {"oil": oil}
        real_make_features = namespace["make_features"]
        observed = []

        def capture_validation_features(history, targets, *args, **kwargs):
            features = real_make_features(history, targets, *args, **kwargs)
            if (pd.to_datetime(history["date"]).max() < namespace["validation_start"]
                    and (pd.to_datetime(targets["date"]) >= namespace["validation_start"]).all()):
                observed.append(features.filter(like="oil_").copy())
            return features

        namespace["make_features"] = capture_validation_features
        self.execute("### 10.1.", namespace)
        self.execute("### 10.2.", namespace)
        first_features = pd.concat(observed).sort_index()
        self.assertEqual(len(first_features), len(namespace["validation"]))
        self.assertGreater(len(first_features.columns), 0)

        changed_oil = oil.copy()
        changed_oil.loc[changed_oil["date"] > namespace["history"]["date"].max(), "dcoilwtico"] = 1e6
        namespace["AUX_DATA"] = {"oil": changed_oil}
        observed.clear()
        self.execute("### 10.1.", namespace)
        self.execute("### 10.2.", namespace)
        pd.testing.assert_frame_equal(first_features, pd.concat(observed).sort_index())


if __name__ == "__main__":
    unittest.main()
