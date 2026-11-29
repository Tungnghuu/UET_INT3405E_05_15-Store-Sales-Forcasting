"""Generate a Store Sales submission with the recent weekday average baseline."""

import argparse
import csv
import math
import os
import sys
import tempfile
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import zip_longest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
COMPETITION = "store-sales-time-series-forecasting"
REQUIRED_FILES = ("train.csv", "test.csv", "sample_submission.csv")
LOOKBACK_DAYS = 112


def prepare_data(data_dir=None, download=False, login=False):
    """Use existing CSVs, or explicitly download missing files with KaggleHub."""
    target = Path(data_dir).resolve() if data_dir is not None else PROJECT_ROOT / "data" / "raw"
    candidates = [target]
    if data_dir is None:
        candidates.append(Path("/kaggle/input") / COMPETITION)
    for candidate in candidates:
        if all((candidate / name).is_file() and (candidate / name).stat().st_size
               for name in REQUIRED_FILES):
            return candidate

    missing = [name for name in REQUIRED_FILES
               if not (target / name).is_file() or not (target / name).stat().st_size]
    if not download:
        raise FileNotFoundError(
            f"Missing CSVs in {target}: {', '.join(missing)}. "
            "Extract the competition data there, or run with --download."
        )

    import kagglehub
    from kagglehub.exceptions import KaggleApiHTTPError, UnauthenticatedError

    target.mkdir(parents=True, exist_ok=True)
    if login:
        # KaggleHub 1.0.3 keeps login credentials in this process only.
        # The download request below validates the entered token.
        kagglehub.login(validate_credentials=False)
    for name in missing:
        print(f"Downloading {name} ...", flush=True)
        try:
            # The return value is an extracted path, not a ZIP archive.
            kagglehub.competition_download(COMPETITION, path=name, output_dir=str(target))
        except Exception as error:
            if isinstance(error, UnauthenticatedError):
                message = (
                    "Kaggle credentials were not found in this Python process. "
                    "Retry with --login --download to enter your API token at the hidden prompt. "
                    "Running kagglehub.login() in a separate Python process does not persist login."
                )
            else:
                response = getattr(error, "response", None)
                status = response.status_code if response is not None else None
                if isinstance(error, KaggleApiHTTPError) and status == 401:
                    message = (
                        "Kaggle rejected the API credentials (HTTP 401). "
                        "Retry with --login --download and a valid token from "
                        "https://www.kaggle.com/settings/api."
                    )
                elif isinstance(error, KaggleApiHTTPError) and status == 403:
                    message = (
                        "Kaggle refused access (HTTP 403). Check that your account can access "
                        "the competition and has accepted its rules at "
                        f"https://www.kaggle.com/competitions/{COMPETITION}/rules."
                    )
                else:
                    message = f"Kaggle download failed ({type(error).__name__}). Check your network."
            raise RuntimeError(
                f"{message} You can also download/extract the CSVs manually into {target}."
            ) from error
    if not all((target / name).is_file() and (target / name).stat().st_size
               for name in REQUIRED_FILES):
        raise FileNotFoundError(f"Download did not produce all required CSVs in {target}.")
    return target


@contextmanager
def open_rows(path, required_columns, exact=False):
    with Path(path).open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        if (exact and columns != list(required_columns)) or not set(required_columns) <= set(columns):
            raise ValueError(f"Invalid columns in {path}: expected {', '.join(required_columns)}.")
        yield reader


def read_latest_date(train_path):
    with open_rows(train_path, ("date", "store_nbr", "family", "sales")) as rows:
        latest = max((date.fromisoformat(row["date"]) for row in rows), default=None)
    if latest is None:
        raise ValueError(f"No training rows found in {train_path}.")
    return latest


def checked_sales(value):
    sales = float(value)
    if not math.isfinite(sales) or sales < 0:
        raise ValueError("Training sales must be finite and nonnegative.")
    return sales


@dataclass
class WeekdayAverage:
    group_means: tuple
    global_log_mean: float
    train_end: date
    cutoff: date
    rows_used: int


def group_keys(row, row_date):
    store, family, weekday = int(row["store_nbr"]), row["family"], row_date.weekday()
    return ((store, family, weekday), (store, family), (family, weekday), (weekday,))


def fit_baseline(train_path, lookback_days=LOOKBACK_DAYS, end_date=None):
    """Average log1p(sales) over an inclusive lookback ending at end_date."""
    if lookback_days < 1:
        raise ValueError("lookback_days must be at least 1.")
    train_end = end_date if end_date is not None else read_latest_date(train_path)
    cutoff = train_end - timedelta(days=lookback_days - 1)
    totals = tuple(defaultdict(lambda: [0.0, 0]) for _ in range(4))
    total_log_sales, rows_used = 0.0, 0
    with open_rows(train_path, ("date", "store_nbr", "family", "sales")) as rows:
        for row in rows:
            row_date = date.fromisoformat(row["date"])
            if not cutoff <= row_date <= train_end:
                continue
            log_sales = math.log1p(checked_sales(row["sales"]))
            for aggregate, key in zip(totals, group_keys(row, row_date)):
                aggregate[key][0] += log_sales
                aggregate[key][1] += 1
            total_log_sales += log_sales
            rows_used += 1
    if not rows_used:
        raise ValueError("No training rows in the lookback window; provide more history.")
    means = tuple({key: total / count for key, (total, count) in aggregate.items()}
                  for aggregate in totals)
    return WeekdayAverage(means, total_log_sales / rows_used, train_end, cutoff, rows_used)


def predict_row(row, fitted_averages):
    row_date = date.fromisoformat(row["date"])
    log_prediction = fitted_averages.global_log_mean
    for means, key in zip(fitted_averages.group_means, group_keys(row, row_date)):
        if key in means:
            log_prediction = means[key]
            break
    prediction = max(0.0, math.expm1(log_prediction))
    if not math.isfinite(prediction):
        raise ValueError("Predictions must be finite and nonnegative.")
    return prediction


def evaluate_baseline(train_path, lookback_days=LOOKBACK_DAYS, validation_days=16):
    """Hold out the last dates, fitting only on history before that period."""
    if validation_days < 1:
        raise ValueError("validation_days must be at least 1.")
    end_date = read_latest_date(train_path)
    start_date = end_date - timedelta(days=validation_days - 1)
    model = fit_baseline(train_path, lookback_days, end_date=start_date - timedelta(days=1))
    squared_error, count = 0.0, 0
    with open_rows(train_path, ("date", "store_nbr", "family", "sales")) as rows:
        for row in rows:
            if not start_date <= date.fromisoformat(row["date"]) <= end_date:
                continue
            actual = checked_sales(row["sales"])
            prediction = predict_row(row, model)
            squared_error += (math.log1p(prediction) - math.log1p(actual)) ** 2
            count += 1
    if not count:
        raise ValueError("No validation rows found.")
    return {"rmsle": math.sqrt(squared_error / count), "rows": count,
            "start_date": start_date, "end_date": end_date}


def generate_submission(train_path, test_path, sample_path, output_path, lookback_days=LOOKBACK_DAYS):
    """Fit all available history, then atomically write a checked id,sales CSV."""
    output_path = Path(output_path).resolve()
    if output_path in {Path(path).resolve() for path in (train_path, test_path, sample_path)}:
        raise ValueError("The output path must not overwrite an input CSV.")
    fitted_averages = fit_baseline(train_path, lookback_days)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with (
            open_rows(test_path, ("id", "date", "store_nbr", "family")) as test_rows,
            open_rows(sample_path, ("id", "sales"), exact=True) as sample_rows,
            tempfile.NamedTemporaryFile(mode="w", newline="", encoding="utf-8",
                                        dir=output_path.parent, suffix=".tmp", delete=False) as output_file,
        ):
            temporary_path = Path(output_file.name)
            writer = csv.DictWriter(output_file, fieldnames=["id", "sales"])
            writer.writeheader()
            seen_ids = set()
            row_count = 0
            for test_row, sample_row in zip_longest(test_rows, sample_rows):
                if test_row is None or sample_row is None:
                    raise ValueError("Test and sample submission have different row counts.")
                if test_row["id"] != sample_row["id"]:
                    raise ValueError("Test and sample submission IDs do not match in row order.")
                row_id = int(test_row["id"])
                if row_id < 0 or row_id in seen_ids:
                    raise ValueError("Test IDs must be unique nonnegative integers.")
                seen_ids.add(row_id)
                if date.fromisoformat(test_row["date"]) <= fitted_averages.train_end:
                    raise ValueError("Test dates must be after the last training date.")
                prediction = predict_row(test_row, fitted_averages)
                if not math.isfinite(prediction) or prediction < 0:
                    raise ValueError("Predictions must be finite and nonnegative.")
                writer.writerow({"id": test_row["id"], "sales": f"{prediction:.6f}"})
                row_count += 1
            if not row_count:
                raise ValueError("Test and sample submission must contain prediction rows.")
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return row_count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Folder containing the three competition CSVs.")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs" / "submissions" / "submission.csv")
    parser.add_argument("--download", action="store_true", help="Download missing CSVs with KaggleHub.")
    parser.add_argument("--login", action="store_true", help="Prompt for a Kaggle token in this process before downloading.")
    parser.add_argument("--validate", action="store_true", help="Report RMSLE on the last 16 training days first.")
    parser.add_argument("--lookback-days", type=int, default=LOOKBACK_DAYS)
    args = parser.parse_args(argv)
    try:
        if args.lookback_days < 1:
            raise ValueError("--lookback-days must be at least 1.")
        data_dir = prepare_data(args.data_dir, download=args.download, login=args.login)
        print(f"Data: {data_dir}", flush=True)
        if args.validate:
            print("Evaluating on the last 16 training days ...", flush=True)
            result = evaluate_baseline(data_dir / "train.csv", args.lookback_days)
            print(f"Validation {result['start_date']} to {result['end_date']}: "
                  f"RMSLE={result['rmsle']:.6f} ({result['rows']:,} rows)", flush=True)
        print(f"Fitting on the most recent {args.lookback_days} days and predicting ...", flush=True)
        count = generate_submission(*(data_dir / name for name in REQUIRED_FILES),
                                    args.output, lookback_days=args.lookback_days)
        print(f"Saved {count:,} predictions to {args.output.resolve()}")
        print("Checked columns id,sales, matching IDs and row counts, finite nonnegative sales.")
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
