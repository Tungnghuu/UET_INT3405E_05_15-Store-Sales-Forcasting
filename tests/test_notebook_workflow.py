"""Exercise the notebook's real cells with synthetic data and temporary outputs."""

import copy
from contextlib import redirect_stdout
import gc
import importlib.metadata
import io
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter
import unittest
from unittest.mock import Mock, patch

import lightgbm as lgb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from sales_features import make_features
from train_lightgbm import (
    HORIZON, recent_targets, rmsle, sales_from_log, split_validation, write_submission,
)


class NotebookWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        notebook = json.loads((PROJECT_ROOT / "notebooks" / "baseline.ipynb").read_text(encoding="utf-8"))
        cls.cells = notebook["cells"]

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)

    def code_after_heading(self, heading):
        for index, cell in enumerate(self.cells):
            if cell["cell_type"] == "markdown" and heading in "".join(cell.get("source", [])):
                for candidate in self.cells[index + 1:]:
                    if candidate["cell_type"] == "code":
                        return "".join(candidate.get("source", []))
        self.fail(f"Notebook section not found: {heading}")

    def execute(self, heading, namespace):
        source = self.code_after_heading(heading)
        with redirect_stdout(io.StringIO()):
            exec(compile(source, f"baseline.ipynb {heading}", "exec"), namespace)

    def prepare_namespace(self):
        namespace = {
            "__name__": "notebook_workflow_test",
            "PROJECT_ROOT": self.root,
            "Path": Path,
            "perf_counter": perf_counter,
            "gc": gc,
            "importlib": importlib,
            "json": json,
            "lgb": lgb,
            "np": np,
            "pd": pd,
            "display": lambda *args, **kwargs: None,
            "HORIZON": HORIZON,
            "make_features": make_features,
            "recent_targets": recent_targets,
            "rmsle": rmsle,
            "sales_from_log": sales_from_log,
            "write_submission": write_submission,
        }
        self.execute("## 2. Cấu hình", namespace)
        namespace.update(TRAIN_DAYS=40, N_ESTIMATORS=4, THREADS=1)
        namespace["MODEL_PARAMETERS"].update(n_jobs=1, num_leaves=7, min_child_samples=5)

        train = pd.MultiIndex.from_product(
            [pd.date_range("2020-01-01", periods=70), [1, 2]],
            names=["date", "store_nbr"],
        ).to_frame(index=False)
        train.insert(0, "id", np.arange(len(train)))
        train["family"] = "FOOD"
        train["onpromotion"] = np.arange(len(train)) % 3
        train["sales"] = (
            10 + 2 * train["store_nbr"] + train["date"].dt.day_of_week
            + 3 * train["onpromotion"]
        ).astype(float)
        test = pd.MultiIndex.from_product(
            [pd.date_range(train["date"].max() + pd.Timedelta(days=1), periods=16), [1, 2]],
            names=["date", "store_nbr"],
        ).to_frame(index=False)
        test.insert(0, "id", np.arange(len(train), len(train) + len(test)))
        test["family"] = "FOOD"
        test["onpromotion"] = np.arange(len(test)) % 3
        sample = pd.DataFrame({"id": test["id"], "sales": 0.0})
        data_dir = self.root / "data" / "raw"
        data_dir.mkdir(parents=True)
        for frame, filename in ((train, "train.csv"), (test, "test.csv"), (sample, "sample_submission.csv")):
            frame.to_csv(data_dir / filename, index=False)

        history, validation = split_validation(train)
        training_rows = recent_targets(history, namespace["TRAIN_DAYS"])
        x_train = make_features(history, training_rows)
        x_valid = make_features(history, validation.drop(columns="sales"))
        namespace.update(
            DATA_DIR=data_dir,
            protected_paths=[data_dir / name for name in ("train.csv", "test.csv", "sample_submission.csv")],
            train=train,
            test=test,
            sample=sample,
            history=history,
            validation=validation,
            training_rows=training_rows,
            validation_training_rows=len(training_rows),
            validation_start=validation["date"].min(),
            validation_end=validation["date"].max(),
            X_train=x_train,
            X_valid=x_valid,
            y_train=np.log1p(training_rows["sales"].to_numpy(dtype=float)),
            y_valid=np.log1p(validation["sales"].to_numpy(dtype=float)),
            feature_names=list(x_train.columns),
            baseline={"rmsle": 0.7},
        )
        return namespace

    def fit_validation(self):
        namespace = self.prepare_namespace()
        self.execute("### 7.2.", namespace)
        return namespace

    def fit_final(self):
        namespace = self.fit_validation()
        self.execute("### 7.5.", namespace)
        return namespace

    @staticmethod
    def output_paths(namespace):
        return (
            namespace["OUTPUT_PATH"],
            namespace["MODEL_PATH"],
            namespace["REPORT_PATH"],
            namespace["OUTPUT_DIR"] / "predictions" / "lightgbm_validation.csv",
            namespace["OUTPUT_DIR"] / "metrics" / "lightgbm_feature_importance.csv",
        )

    def seed_previous_outputs(self, namespace):
        previous = {}
        for number, path in enumerate(self.output_paths(namespace)):
            path.parent.mkdir(parents=True, exist_ok=True)
            contents = f"previous output {number}\n".encode("utf-8")
            path.write_bytes(contents)
            previous[path] = contents
        return previous

    def assert_previous_outputs_unchanged(self, previous):
        for path, contents in previous.items():
            with self.subTest(path=path.name):
                self.assertEqual(path.read_bytes(), contents)

    def test_validation_fit_prepares_export_without_display_or_plot_cells(self):
        namespace = self.fit_validation()
        for name in ("validation_predictions", "validation_output", "importance", "comparison"):
            self.assertIn(name, namespace)
        self.assertEqual(len(namespace["validation_output"]), len(namespace["validation"]))
        self.assertTrue(np.isfinite(namespace["validation_score"]))

        # Deliberately skip sections 7.3 and 7.4 entirely.
        self.execute("### 7.5.", namespace)
        self.assertIn("validation_model", namespace)
        self.assertIn("history", namespace)
        self.assertIn("training_rows", namespace)
        self.execute("### 7.6.", namespace)

        submission = pd.read_csv(namespace["OUTPUT_PATH"])
        np.testing.assert_array_equal(submission["id"], namespace["test"]["id"])
        self.assertTrue(np.isfinite(submission["sales"]).all())
        report = json.loads(namespace["REPORT_PATH"].read_text(encoding="utf-8"))
        self.assertEqual(report["train_days"], 40)
        self.assertEqual(report["submission_rows"], len(namespace["test"]))
        self.assertEqual(report["workflow"], "notebooks/baseline.ipynb")
        self.assertTrue(namespace["MODEL_PATH"].is_file())

    def test_missing_export_state_cannot_write_any_output(self):
        namespace = self.fit_final()
        previous = self.seed_previous_outputs(namespace)
        writer = Mock(wraps=write_submission)
        namespace["write_submission"] = writer
        for name in ("validation_output", "importance", "test_predictions"):
            with self.subTest(missing=name):
                saved = namespace.pop(name)
                try:
                    with self.assertRaises(RuntimeError) as failure:
                        self.execute("### 7.6.", namespace)
                    self.assertRegex(str(failure.exception), r"7\.[125]")
                    writer.assert_not_called()
                    self.assert_previous_outputs_unchanged(previous)
                finally:
                    namespace[name] = saved

    def test_config_change_after_validation_rejects_refit_before_training(self):
        namespace = self.fit_validation()
        namespace["TRAIN_DAYS"] += 1
        with patch.object(lgb.LGBMRegressor, "fit", side_effect=AssertionError("Unexpected refit")):
            with self.assertRaises(RuntimeError):
                self.execute("### 7.5.", namespace)
        self.assertFalse(namespace["OUTPUT_PATH"].exists())

    def test_stale_configuration_or_final_snapshot_cannot_export(self):
        namespace = self.fit_final()
        previous = self.seed_previous_outputs(namespace)
        writer = Mock(wraps=write_submission)
        namespace["write_submission"] = writer
        originals = {
            name: copy.deepcopy(namespace[name])
            for name in ("MODEL_PARAMETERS", "validation_run_config", "final_run_config")
        }
        for changed in ("MODEL_PARAMETERS", "validation_run_config", "final_run_config"):
            with self.subTest(changed=changed):
                try:
                    if changed == "MODEL_PARAMETERS":
                        namespace[changed]["num_leaves"] += 1
                    else:
                        namespace[changed]["train_days"] += 1
                    with self.assertRaises(RuntimeError):
                        self.execute("### 7.6.", namespace)
                    writer.assert_not_called()
                    self.assert_previous_outputs_unchanged(previous)
                finally:
                    for name, value in originals.items():
                        namespace[name] = copy.deepcopy(value)


if __name__ == "__main__":
    unittest.main()
