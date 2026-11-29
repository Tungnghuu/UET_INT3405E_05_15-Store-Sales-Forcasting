"""Behavior checks for the baseline and its CSV submission contract."""

import csv
from contextlib import redirect_stdout
from datetime import date, timedelta
import io
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import generate_submission as forecast


TRAIN_COLUMNS = ("id", "date", "store_nbr", "family", "sales", "onpromotion")
TEST_COLUMNS = ("id", "date", "store_nbr", "family", "onpromotion")
SAMPLE_COLUMNS = ("id", "sales")


def training_row(row_id, day, sales, store=1, family="FOOD"):
    return {
        "id": row_id,
        "date": str(day),
        "store_nbr": store,
        "family": family,
        "sales": sales,
        "onpromotion": 0,
    }


def test_row(row_id, day="2020-01-09", store=1, family="FOOD"):
    return {
        "id": row_id,
        "date": str(day),
        "store_nbr": store,
        "family": family,
        "onpromotion": 0,
    }


class ForecastTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.train = self.root / "train.csv"
        self.test = self.root / "test.csv"
        self.sample = self.root / "sample_submission.csv"
        self.output = self.root / "predictions" / "submission.csv"
        self.write_train([
            training_row(0, "2020-01-01", 3),
            training_row(1, "2020-01-08", 3),
        ])
        self.write_test([test_row(10)])
        self.write_sample([10])

    @staticmethod
    def write_csv(path, columns, rows):
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)

    def write_train(self, rows):
        self.write_csv(self.train, TRAIN_COLUMNS, rows)

    def write_test(self, rows):
        self.write_csv(self.test, TEST_COLUMNS, rows)

    def write_sample(self, ids):
        self.write_csv(self.sample, SAMPLE_COLUMNS, [
            {"id": row_id, "sales": 0} for row_id in ids
        ])

    def generate(self, output=None):
        return forecast.generate_submission(
            self.train,
            self.test,
            self.sample,
            self.output if output is None else output,
        )

    def test_log_average_and_each_fallback(self):
        self.write_train([
            training_row(0, "2020-01-01", 1),
            training_row(1, "2020-01-08", 3),
            training_row(2, "2020-01-02", 15),
            training_row(3, "2020-01-01", 63, store=2),
            training_row(4, "2020-01-08", 255, store=3, family="OTHER"),
        ])
        model = forecast.fit_baseline(self.train)
        # Distinct means at each level detect an incorrect fallback order.
        cases = [
            ("store-family-weekday", test_row(10, "2020-01-15"), math.sqrt(8) - 1),
            ("store-family", test_row(10, "2020-01-17"), 128 ** (1 / 3) - 1),
            ("family-weekday", test_row(10, "2020-01-15", store=99), 7),
            ("weekday", test_row(10, "2020-01-15", store=99, family="UNSEEN"),
             (2 * 4 * 64 * 256) ** (1 / 4) - 1),
            ("global", test_row(10, "2020-01-17", store=99, family="UNSEEN"),
             (2 * 4 * 16 * 64 * 256) ** (1 / 5) - 1),
        ]
        for label, row, expected in cases:
            with self.subTest(fallback=label):
                self.assertAlmostEqual(forecast.predict_row(row, model), expected)

    def test_112_day_window_includes_cutoff_and_excludes_previous_day(self):
        latest = date(2020, 4, 30)
        cutoff = latest - timedelta(days=111)
        # The excluded row shares the latest row's weekday, so including it
        # would visibly change that group's prediction.
        self.write_train([
            training_row(0, latest, 3),
            training_row(1, cutoff - timedelta(days=1), 999),
            training_row(2, cutoff, 8, family="EDGE"),
        ])
        self.assertEqual(forecast.read_latest_date(self.train), latest)
        model = forecast.fit_baseline(self.train)
        self.assertEqual(model.cutoff, cutoff)
        self.assertEqual(model.train_end, latest)
        self.assertEqual(model.rows_used, 2)
        self.assertAlmostEqual(
            forecast.predict_row(test_row(10, latest + timedelta(days=7)), model), 3
        )
        self.assertAlmostEqual(
            forecast.predict_row(
                test_row(11, cutoff + timedelta(days=119), family="EDGE"), model
            ),
            8,
        )

    def test_temporal_validation_uses_only_earlier_sales(self):
        self.write_train([
            training_row(0, "2020-01-01", 3),
            training_row(1, "2020-01-08", 3),
            training_row(2, "2020-01-09", 15),
            training_row(3, "2020-01-24", 15),
        ])
        result = forecast.evaluate_baseline(self.train, validation_days=16)
        self.assertEqual(result["rows"], 2)
        self.assertEqual(str(result["start_date"]), "2020-01-09")
        self.assertEqual(str(result["end_date"]), "2020-01-24")
        self.assertAlmostEqual(result["rmsle"], math.log(4))

        # Generation must refit on all training rows after evaluation.
        self.write_test([test_row(10, "2020-01-25")])
        self.generate()
        with self.output.open(encoding="utf-8", newline="") as stream:
            prediction = float(next(csv.DictReader(stream))["sales"])
        self.assertAlmostEqual(prediction, 7, places=5)

    def test_submission_preserves_test_id_order_and_format(self):
        self.write_test([test_row(12), test_row(10)])
        self.write_sample([12, 10])
        self.assertEqual(self.generate(), 2)
        with self.output.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            self.assertEqual(reader.fieldnames, ["id", "sales"])
            rows = list(reader)
        self.assertEqual([row["id"] for row in rows], ["12", "10"])
        self.assertTrue(all(abs(float(row["sales"]) - 3) < 1e-6 for row in rows))

    def test_one_extra_row_on_either_side_is_rejected(self):
        for test_ids, sample_ids in [([10, 11], [10]), ([10], [10, 11])]:
            with self.subTest(test_ids=test_ids, sample_ids=sample_ids):
                self.write_test([test_row(row_id) for row_id in test_ids])
                self.write_sample(sample_ids)
                with self.assertRaises(ValueError):
                    self.generate()
                self.assertFalse(self.output.exists())

    def test_swapped_ids_preserve_existing_output(self):
        self.write_test([test_row(10), test_row(11)])
        self.write_sample([11, 10])
        self.output.parent.mkdir(parents=True)
        original = b"existing submission must survive validation failure\n"
        self.output.write_bytes(original)
        with self.assertRaises(ValueError):
            self.generate()
        self.assertEqual(self.output.read_bytes(), original)

    def test_empty_matching_files_are_rejected(self):
        self.write_test([])
        self.write_sample([])
        with self.assertRaises(ValueError):
            self.generate()
        self.assertFalse(self.output.exists())

    def test_duplicate_or_noninteger_test_ids_are_rejected(self):
        for ids in ([10, 10], ["not-an-integer"], ["10.5"]):
            with self.subTest(ids=ids):
                self.write_test([test_row(row_id) for row_id in ids])
                self.write_sample(ids)
                with self.assertRaises(ValueError):
                    self.generate()
                self.assertFalse(self.output.exists())

    def test_sample_header_must_be_id_sales_in_that_order(self):
        self.write_csv(self.sample, ("sales", "id"), [{"id": 10, "sales": 0}])
        with self.assertRaises(ValueError):
            self.generate()

    def test_test_dates_must_follow_training(self):
        for day in ("2020-01-08", "2020-01-07"):
            with self.subTest(day=day):
                self.write_test([test_row(10, day)])
                with self.assertRaises(ValueError):
                    self.generate()

    def test_invalid_training_sales_are_rejected(self):
        for sales in ("NaN", -1):
            with self.subTest(sales=sales):
                self.write_train([training_row(0, "2020-01-08", sales)])
                with self.assertRaises(ValueError):
                    forecast.fit_baseline(self.train)

    def test_invalid_predictions_are_rejected(self):
        for prediction in (float("nan"), float("inf"), -1.0):
            with self.subTest(prediction=prediction):
                with patch.object(forecast, "predict_row", return_value=prediction):
                    with self.assertRaises(ValueError):
                        self.generate()
                self.assertFalse(self.output.exists())

    def test_output_cannot_overwrite_any_input(self):
        for source in (self.train, self.test, self.sample):
            with self.subTest(source=source.name):
                original = source.read_bytes()
                with self.assertRaises(ValueError):
                    self.generate(output=source)
                self.assertEqual(source.read_bytes(), original)

    @staticmethod
    def fake_kagglehub():
        # Keep these tests independent of the real SDK, credentials and network.
        hub = ModuleType("kagglehub")
        hub.__path__ = []
        exceptions = ModuleType("kagglehub.exceptions")
        exceptions.UnauthenticatedError = type("UnauthenticatedError", (Exception,), {})
        exceptions.KaggleApiHTTPError = type("KaggleApiHTTPError", (Exception,), {})
        hub.exceptions = exceptions
        hub.login = Mock()
        hub.competition_download = Mock()
        return hub, {
            "kagglehub": hub,
            "kagglehub.exceptions": exceptions,
        }

    def test_complete_local_data_does_not_prompt_or_download(self):
        hub, modules = self.fake_kagglehub()
        with patch.dict(sys.modules, modules):
            found = forecast.prepare_data(self.root, download=True, login=True)
        self.assertEqual(found, self.root.resolve())
        hub.login.assert_not_called()
        hub.competition_download.assert_not_called()

    def test_login_authenticates_once_before_download_in_same_session(self):
        hub, modules = self.fake_kagglehub()
        target = self.root / "downloaded"
        session = {"authenticated": False}
        events = []

        def login(**_kwargs):
            session["authenticated"] = True
            events.append("login")

        def download(handle, *, path, output_dir):
            self.assertTrue(session["authenticated"], "Download preceded login")
            self.assertEqual(handle, forecast.COMPETITION)
            self.assertEqual(Path(output_dir), target.resolve())
            events.append(path)
            destination = Path(output_dir) / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((self.root / path).read_bytes())
            return str(destination)

        hub.login.side_effect = login
        hub.competition_download.side_effect = download
        with patch.dict(sys.modules, modules), redirect_stdout(io.StringIO()):
            found = forecast.prepare_data(target, download=True, login=True)
        self.assertEqual(found, target.resolve())
        hub.login.assert_called_once()
        self.assertEqual(events[0], "login")
        self.assertCountEqual(events[1:], forecast.REQUIRED_FILES)
        self.assertEqual(hub.competition_download.call_count, 3)

    def test_missing_authentication_explains_login_in_same_process(self):
        hub, modules = self.fake_kagglehub()
        hub.competition_download.side_effect = hub.exceptions.UnauthenticatedError(
            "User is not authenticated"
        )
        with patch.dict(sys.modules, modules), redirect_stdout(io.StringIO()):
            with self.assertRaises(RuntimeError) as failure:
                forecast.prepare_data(self.root / "downloaded", download=True)
        message = str(failure.exception).lower()
        self.assertIn("--login", message)
        self.assertIn("--download", message)
        self.assertRegex(message, r"(same|current).{0,30}process|does not persist|not saved|in.memory")
        self.assertNotIn("network", message)
        hub.login.assert_not_called()

    def test_cli_runs_from_another_working_directory(self):
        self.write_train([
            training_row(0, "2020-01-01", 3),
            training_row(1, "2020-01-20", 3),
        ])
        self.write_test([test_row(10, "2020-01-21")])
        other_cwd = self.root / "elsewhere"
        other_cwd.mkdir()
        result = subprocess.run(
            [
                sys.executable,
                str(PROJECT_ROOT / "generate_submission.py"),
                "--data-dir", str(self.root),
                "--output", str(self.output),
            ],
            cwd=other_cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        with self.output.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["id"], "10")
        self.assertAlmostEqual(float(rows[0]["sales"]), 3)


if __name__ == "__main__":
    unittest.main()
