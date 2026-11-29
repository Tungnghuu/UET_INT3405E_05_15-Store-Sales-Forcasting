"""Train a LightGBM store-sales forecast, validate 16 days, and write a submission."""

import argparse
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd

from generate_submission import PROJECT_ROOT, evaluate_baseline, prepare_data
from sales_features import make_features

HORIZON = 16
KEYS = ["date", "store_nbr", "family"]


def load_data(data_dir):
    dtypes = {"id": "int32", "store_nbr": "int16", "family": "category",
              "sales": "float32", "onpromotion": "int16"}
    train = pd.read_csv(Path(data_dir) / "train.csv", dtype=dtypes, parse_dates=["date"])
    test = pd.read_csv(Path(data_dir) / "test.csv", dtype={key: value for key, value in dtypes.items()
                                                        if key != "sales"}, parse_dates=["date"])
    sample = pd.read_csv(Path(data_dir) / "sample_submission.csv", dtype={"id": "int32"})
    for name, frame, columns in (("train", train, ["id", *KEYS, "sales", "onpromotion"]),
                                 ("test", test, ["id", *KEYS, "onpromotion"])):
        if not set(columns).issubset(frame.columns) or frame[columns].isna().any().any():
            raise ValueError(f"{name}.csv has missing required columns or values.")
        if frame.empty or frame["id"].duplicated().any() or frame.duplicated(KEYS).any():
            raise ValueError(f"{name}.csv must have nonempty, unique IDs and date/store/family keys.")
        if (frame["id"] < 0).any() or (frame["onpromotion"] < 0).any():
            raise ValueError(f"{name}.csv contains negative IDs or promotions.")
    sales = train["sales"].to_numpy()
    if not np.isfinite(sales).all() or (sales < 0).any():
        raise ValueError("Training sales must be finite and nonnegative.")
    if list(sample.columns) != ["id", "sales"] or not sample["id"].equals(test["id"]):
        raise ValueError("Sample submission must have columns id,sales and match test IDs in order.")
    latest = train["date"].max()
    if test["date"].min() <= latest or test["date"].max() > latest + pd.Timedelta(days=HORIZON):
        raise ValueError("Test dates must be within the 16 days after training ends.")
    return train, test, sample


def split_validation(train, validation_days=HORIZON):
    if validation_days != HORIZON:
        raise ValueError("This model validates the same 16-day horizon as the competition test.")
    dates = pd.to_datetime(train["date"])
    start = dates.max() - pd.Timedelta(days=validation_days - 1)
    history = train.loc[dates < start].copy()
    validation = train.loc[dates >= start].copy()
    if history.empty or validation.empty:
        raise ValueError("Provide training history before the 16-day validation period.")
    return history, validation


def rmsle(actual, predictions):
    actual, predictions = np.asarray(actual, dtype=float), np.asarray(predictions, dtype=float)
    if actual.ndim != 1 or actual.shape != predictions.shape or not actual.size:
        raise ValueError("Actual values and predictions must be nonempty matching vectors.")
    if not np.isfinite(actual).all() or not np.isfinite(predictions).all():
        raise ValueError("Actual values and predictions must be finite.")
    if (actual < 0).any() or (predictions < 0).any():
        raise ValueError("Actual values and predictions must be nonnegative.")
    return float(np.sqrt(np.mean((np.log1p(actual) - np.log1p(predictions)) ** 2)))


def sales_from_log(log_predictions):
    predictions = np.expm1(np.maximum(np.asarray(log_predictions, dtype=float), 0.0))
    if not np.isfinite(predictions).all():
        raise ValueError("The model produced nonfinite sales predictions.")
    return predictions


def write_submission(test_df, sample_df, predictions, output_path, protected_paths=()):
    """Check all rows before atomically replacing the chosen output CSV."""
    output_path = Path(output_path).resolve()
    if output_path in {Path(path).resolve() for path in protected_paths}:
        raise ValueError("The output must not overwrite an input CSV.")
    if list(sample_df.columns) != ["id", "sales"] or "id" not in test_df:
        raise ValueError("Expected sample columns id,sales and test IDs.")
    test_ids = test_df["id"].to_numpy()
    sample_ids = sample_df["id"].to_numpy()
    values = np.asarray(predictions, dtype=float)
    if not len(test_ids) or values.shape != (len(test_ids),) or not np.array_equal(test_ids, sample_ids):
        raise ValueError("Prediction counts and sample submission IDs must match test rows in order.")
    numeric_ids = pd.to_numeric(test_df["id"], errors="raise").to_numpy(dtype=float)
    if (not np.isfinite(numeric_ids).all() or (numeric_ids < 0).any()
            or not np.equal(numeric_ids, np.floor(numeric_ids)).all()
            or pd.Series(numeric_ids).duplicated().any()):
        raise ValueError("Test IDs must be unique nonnegative integers.")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Predictions must be finite and nonnegative.")
    result = pd.DataFrame({"id": numeric_ids.astype(np.int64), "sales": values})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", newline="", encoding="utf-8",
                                         dir=output_path.parent, suffix=".tmp", delete=False) as stream:
            temporary_path = Path(stream.name)
            result.to_csv(stream, index=False, float_format="%.6f")
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return len(result)


def recent_targets(history, train_days):
    first_date = history["date"].max() - pd.Timedelta(days=train_days - 1)
    return history.loc[history["date"] >= first_date].copy()


def model_parameters(args, rounds):
    return dict(objective="regression", n_estimators=rounds, learning_rate=args.learning_rate,
                num_leaves=args.num_leaves, min_child_samples=100, max_bin=127,
                colsample_bytree=0.9, subsample=0.9, subsample_freq=1,
                reg_lambda=1.0, random_state=args.seed, n_jobs=args.threads,
                deterministic=True, force_col_wise=True, verbosity=-1)


def run_training(args):
    started = perf_counter()
    data_dir = prepare_data(args.data_dir, download=args.download, login=args.login)
    protected_paths = [data_dir / name for name in ("train.csv", "test.csv", "sample_submission.csv")]
    if args.output.resolve() in {path.resolve() for path in protected_paths}:
        raise ValueError("The output must not overwrite an input CSV.")
    print(f"Loading data from {data_dir} ...", flush=True)
    train, test, sample = load_data(data_dir)
    history, validation = split_validation(train)
    start_date, end_date = validation["date"].min(), validation["date"].max()
    print(f"Validation: {start_date.date()} to {end_date.date()} ({len(validation):,} rows)", flush=True)
    print("Measuring the existing 112-day baseline ...", flush=True)
    baseline = evaluate_baseline(data_dir / "train.csv")
    print(f"Baseline RMSLE: {baseline['rmsle']:.6f}", flush=True)

    training_rows = recent_targets(history, args.train_days)
    validation_training_rows = len(training_rows)
    print(f"Building training features for {len(training_rows):,} rows ...", flush=True)
    x_train = make_features(history, training_rows, horizon=HORIZON)
    # Validation sales are deliberately absent from the feature history.
    x_validation = make_features(history, validation.drop(columns="sales"), horizon=HORIZON)
    y_train = np.log1p(training_rows["sales"].to_numpy(dtype=np.float64))
    y_validation = np.log1p(validation["sales"].to_numpy(dtype=np.float64))
    print(f"Training LightGBM with {x_train.shape[1]} features on {args.threads} CPU threads ...", flush=True)
    validation_model = lgb.LGBMRegressor(**model_parameters(args, args.n_estimators))
    validation_model.fit(
        x_train, y_train, eval_X=x_validation, eval_y=y_validation, eval_metric="rmse",
        callbacks=[lgb.early_stopping(80, first_metric_only=True), lgb.log_evaluation(50)],
    )
    best_iteration = int(validation_model.best_iteration_ or args.n_estimators)
    validation_predictions = sales_from_log(validation_model.predict(x_validation, num_iteration=best_iteration))
    validation_score = rmsle(validation["sales"], validation_predictions)
    improved = validation_score < baseline["rmsle"]
    print(f"LightGBM RMSLE: {validation_score:.6f}; baseline: {baseline['rmsle']:.6f}; "
          f"best iteration: {best_iteration}; improved: {improved}", flush=True)

    artifacts = args.artifacts_dir.resolve()
    metrics_dir, predictions_dir, model_dir = (artifacts / name for name in ("metrics", "predictions", "models"))
    for directory in (metrics_dir, predictions_dir, model_dir):
        directory.mkdir(parents=True, exist_ok=True)
    validation_output = validation[["id", "date", "store_nbr", "family", "sales"]].copy()
    validation_output["prediction"] = validation_predictions
    validation_output.to_csv(predictions_dir / "lightgbm_validation.csv", index=False, float_format="%.6f")
    feature_names = list(x_train.columns)
    importance = pd.DataFrame({"feature": feature_names,
                               "gain": validation_model.booster_.feature_importance(importance_type="gain")})
    importance.sort_values("gain", ascending=False).to_csv(metrics_dir / "lightgbm_feature_importance.csv", index=False)
    del x_train, x_validation, validation_model, history, training_rows, y_train, y_validation
    gc.collect()

    full_training_rows = recent_targets(train, args.train_days)
    print(f"Building final features and refitting {len(full_training_rows):,} rows for {best_iteration} rounds ...", flush=True)
    x_full = make_features(train, full_training_rows, horizon=HORIZON)
    x_test = make_features(train, test, horizon=HORIZON)
    final_model = lgb.LGBMRegressor(**model_parameters(args, best_iteration))
    final_model.fit(x_full, np.log1p(full_training_rows["sales"].to_numpy(dtype=np.float64)),
                    callbacks=[lgb.log_evaluation(50)])
    predictions = sales_from_log(final_model.predict(x_test))
    count = write_submission(test, sample, predictions, args.output, protected_paths=protected_paths)
    # Python handles Unicode Windows directories when writing the model string.
    model_path = model_dir / "lightgbm.txt"
    model_path.write_text(final_model.booster_.model_to_string(), encoding="utf-8")
    report = {
        "model": "LightGBM", "target": "log1p(sales)", "forecast_horizon_days": HORIZON,
        "validation_start": start_date.date().isoformat(), "validation_end": end_date.date().isoformat(),
        "validation_rows": len(validation), "baseline_rmsle": baseline["rmsle"],
        "lightgbm_rmsle": validation_score, "improved_over_baseline": improved,
        "relative_improvement_percent": 100 * (1 - validation_score / baseline["rmsle"]) if baseline["rmsle"] else None,
        "best_iteration": best_iteration, "train_days": args.train_days,
        "validation_training_rows": validation_training_rows,
        "final_training_rows": len(full_training_rows), "training_history_end": train["date"].max().date().isoformat(),
        "features": feature_names, "parameters": model_parameters(args, best_iteration),
        "versions": {name: importlib.metadata.version(name) for name in ("lightgbm", "numpy", "pandas")},
        "submission_rows": count, "submission_path": str(args.output.resolve()),
        "model_path": str(model_path), "elapsed_seconds": round(perf_counter() - started, 2),
    }
    report_path = metrics_dir / "lightgbm.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {count:,} predictions: {args.output.resolve()}", flush=True)
    print(f"Report: {report_path}", flush=True)
    print(f"Total elapsed: {report['elapsed_seconds']:.1f}s", flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs" / "submissions" / "submission_lightgbm.csv")
    parser.add_argument("--artifacts-dir", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--train-days", type=int, default=730)
    parser.add_argument("--n-estimators", type=int, default=1500)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--num-leaves", type=int, default=63)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--login", action="store_true")
    args = parser.parse_args(argv)
    try:
        if min(args.train_days, args.n_estimators, args.threads) < 1 or args.num_leaves < 2:
            raise ValueError("Train days, estimators, threads must be positive; num-leaves must be at least 2.")
        if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive.")
        run_training(args)
    except (OSError, ValueError, RuntimeError, lgb.basic.LightGBMError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
