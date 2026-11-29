"""Calendar-based features available for a complete multi-day sales forecast.

All sales features contain log1p(sales). They use observations at least
``horizon`` calendar days before each target date. Missing calendar dates stay
missing, so a Christmas gap cannot turn a 21-day lag into a 22-day lag.
"""

from pathlib import Path

import numpy as np
import pandas as pd

LAGS = (16, 21, 28, 35, 42, 49, 56, 91, 364)
ROLLING_WINDOWS = (7, 14, 28, 56)
KEY_COLUMNS = ("date", "store_nbr", "family")


def load_auxiliary_data(data_dir):
    """Load optional Store Sales auxiliary CSVs if present in ``data_dir``."""
    root = Path(data_dir)
    aux = {}
    for key, filename in (
        ("stores", "stores.csv"),
        ("holidays", "holidays_events.csv"),
        ("oil", "oil.csv"),
        ("transactions", "transactions.csv"),
    ):
        path = root / filename
        aux[key] = pd.read_csv(path) if path.is_file() else None
    return aux


def _dates(values):
    result = pd.DatetimeIndex(pd.to_datetime(values, errors="raise"))
    if result.hasnans or (result != result.normalize()).any():
        raise ValueError("Dates must be non-missing calendar days without time components.")
    return result


def _sample(values, row_indices, column_indices):
    """Look up vectorized date/series positions, preserving unknown history."""
    result = np.full(len(row_indices), np.nan, dtype=np.float32)
    valid = (row_indices >= 0) & (row_indices < values.shape[0])
    result[valid] = values[row_indices[valid], column_indices[valid]]
    return result


def make_features(
    history,
    targets,
    horizon=16,
    stores=None,
    holidays=None,
    oil=None,
    transactions=None,
):
    """Return features in exactly the input target row order and index.

    ``history`` must include date/store_nbr/family/sales/onpromotion. ``targets``
    needs date/store_nbr/family/onpromotion; any target sales or IDs are ignored.
    History may include training targets because all sales lookups are causal.
    For a validation/test forecast, pass only history known at the forecast
    origin. The complete target horizon must use the same availability rule.

    Calendar gaps remain NaN. Rolling statistics ignore missing observations
    and use min_periods=1 (population standard deviation is zero for one value).
    """
    if not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError("horizon must be a positive integer.")
    for name, frame, required in (
        ("history", history, (*KEY_COLUMNS, "sales", "onpromotion")),
        ("targets", targets, (*KEY_COLUMNS, "onpromotion")),
    ):
        if not set(required).issubset(frame.columns):
            raise ValueError(f"{name} must contain columns {', '.join(required)}.")
        if frame.loc[:, list(KEY_COLUMNS)].isna().any().any():
            raise ValueError(f"{name} business keys must not be missing.")
        if frame.duplicated(list(KEY_COLUMNS)).any():
            raise ValueError(f"{name} contains duplicate date/store/family business keys.")
    if history.empty:
        raise ValueError("history must contain at least one row.")

    history_dates, target_dates = _dates(history["date"]), _dates(targets["date"])
    # Stable category levels keep independently built train/validation/test
    # frames compatible when their input key sets are the same.
    store_levels = sorted(set(pd.unique(history["store_nbr"])) | set(pd.unique(targets["store_nbr"])))
    family_levels = sorted(set(pd.unique(history["family"])) | set(pd.unique(targets["family"])))
    history_stores = pd.Categorical(history["store_nbr"], categories=store_levels)
    target_stores = pd.Categorical(targets["store_nbr"], categories=store_levels)
    history_families = pd.Categorical(history["family"], categories=family_levels)
    target_families = pd.Categorical(targets["family"], categories=family_levels)
    history_series = history_stores.codes.astype(np.int32) * len(family_levels) + history_families.codes
    target_series = target_stores.codes.astype(np.int32) * len(family_levels) + target_families.codes
    series = np.union1d(history_series, target_series)
    column_indices = pd.Index(series).get_indexer(target_series)

    sales = pd.to_numeric(history["sales"], errors="raise").to_numpy(dtype=np.float64)
    if np.isinf(sales).any() or (sales < 0).any():
        raise ValueError("Historical sales must be nonnegative and cannot be infinite.")
    log_sales = np.log1p(sales).astype(np.float32)
    calendar = pd.date_range(history_dates.min(), history_dates.max(), freq="D")
    row_indices = np.asarray((target_dates - calendar[0]).days, dtype=np.int32)

    def make_panel(values):
        return (
            pd.DataFrame({"date": history_dates, "series": history_series, "value": values})
            .pivot(index="date", columns="series", values="value")
            .reindex(index=calendar, columns=series)
        )

    features = {
        "store_nbr": target_stores,
        "family": target_families,
        "series_id": pd.Categorical(target_series, categories=series),
        "weekday": np.asarray(target_dates.day_of_week, dtype=np.float32),
        "day": np.asarray(target_dates.day, dtype=np.float32),
        "month": np.asarray(target_dates.month, dtype=np.float32),
        "year": np.asarray(target_dates.year, dtype=np.float32),
        "dayofyear": np.asarray(target_dates.day_of_year, dtype=np.float32),
        "weekofyear": target_dates.isocalendar().week.to_numpy(dtype=np.float32),
        "time_index": np.asarray((target_dates - pd.Timestamp("2013-01-01")).days, dtype=np.float32),
        "is_weekend": np.asarray(target_dates.day_of_week >= 5, dtype=np.float32),
        "is_month_start": np.asarray(target_dates.is_month_start, dtype=np.float32),
        "is_month_end": np.asarray(target_dates.is_month_end, dtype=np.float32),
        "is_payday": np.asarray((target_dates.day == 15) | target_dates.is_month_end, dtype=np.float32),
        "onpromotion": pd.to_numeric(targets["onpromotion"], errors="raise").to_numpy(dtype=np.float32),
    }
    features["log_onpromotion"] = np.log1p(features["onpromotion"])
    features["is_promoted"] = (features["onpromotion"] > 0).astype(np.float32)

    panel = make_panel(log_sales)
    matrix = panel.to_numpy(dtype=np.float32)
    safe_lags = sorted({int(horizon), *(lag for lag in LAGS if lag >= horizon)})
    for lag in safe_lags:
        features[f"sales_lag_{lag}"] = _sample(matrix, row_indices - lag, column_indices)
    anchor = row_indices - horizon
    for window in ROLLING_WINDOWS:
        rolling = panel.rolling(window=window, min_periods=1)
        features[f"sales_roll_mean_{window}"] = _sample(
            rolling.mean().to_numpy(dtype=np.float32), anchor, column_indices
        )
        features[f"sales_roll_std_{window}"] = _sample(
            rolling.std(ddof=0).to_numpy(dtype=np.float32), anchor, column_indices
        )
    features["sales_trend_7_28"] = features["sales_roll_mean_7"] - features["sales_roll_mean_28"]
    features["sales_trend_14_56"] = features["sales_roll_mean_14"] - features["sales_roll_mean_56"]
    features["sales_ewm_7"] = _sample(
        panel.ewm(span=7, min_periods=1).mean().to_numpy(dtype=np.float32), anchor, column_indices
    )
    features["sales_ewm_28"] = _sample(
        panel.ewm(span=28, min_periods=1).mean().to_numpy(dtype=np.float32), anchor, column_indices
    )
    features["sales_yoy_roll_mean_28"] = _sample(
        panel.rolling(window=28, min_periods=1).mean().to_numpy(dtype=np.float32),
        anchor - 364,
        column_indices,
    )

    zero_panel = (panel == 0).astype(np.float32)
    zero_panel[panel.isna()] = np.nan
    for window in (14, 28, 56):
        features[f"sales_zero_rate_{window}"] = _sample(
            zero_panel.rolling(window=window, min_periods=1).mean().to_numpy(dtype=np.float32),
            anchor,
            column_indices,
        )

    sums = np.zeros(len(targets), dtype=np.float64)
    counts = np.zeros(len(targets), dtype=np.int8)
    for lag in safe_lags:
        if lag % 7 == 0 and lag <= 56:
            values = features[f"sales_lag_{lag}"]
            known = np.isfinite(values)
            sums[known] += values[known]
            counts[known] += 1
    weekday_mean = np.full(len(targets), np.nan, dtype=np.float32)
    np.divide(sums, counts, out=weekday_mean, where=counts > 0)
    features["sales_weekday_mean"] = weekday_mean

    sums_112 = np.zeros(len(targets), dtype=np.float64)
    counts_112 = np.zeros(len(targets), dtype=np.int16)
    for lag in range(max(7, int(horizon)), 113):
        if lag % 7 == 0:
            values = _sample(matrix, row_indices - lag, column_indices)
            known = np.isfinite(values)
            sums_112[known] += values[known]
            counts_112[known] += 1
    weekday_mean_112 = np.full(len(targets), np.nan, dtype=np.float32)
    np.divide(sums_112, counts_112, out=weekday_mean_112, where=counts_112 > 0)
    features["sales_weekday_mean_112"] = weekday_mean_112

    promotion = pd.to_numeric(history["onpromotion"], errors="raise").to_numpy(dtype=np.float32)
    promotion_panel = make_panel(promotion)
    promotion_matrix = promotion_panel.to_numpy(dtype=np.float32)
    for lag in sorted({int(horizon), *(lag for lag in (21, 28) if lag >= horizon)}):
        features[f"promotion_lag_{lag}"] = _sample(promotion_matrix, row_indices - lag, column_indices)
    features["promotion_roll_mean_28"] = _sample(
        promotion_panel.rolling(28, min_periods=1).mean().to_numpy(dtype=np.float32),
        anchor, column_indices,
    )
    features["promotion_change"] = features["onpromotion"] - features[f"promotion_lag_{horizon}"]

    if stores is not None:
        store_meta = stores.set_index("store_nbr")
        target_store_nums = targets["store_nbr"]
        for col in ("city", "state", "type", "cluster"):
            if col in store_meta.columns:
                mapped = target_store_nums.map(store_meta[col])
                if col == "cluster":
                    features["store_cluster"] = pd.to_numeric(mapped, errors="coerce").to_numpy(dtype=np.float32)
                else:
                    cats = sorted(store_meta[col].dropna().unique())
                    features[f"store_{col}"] = pd.Categorical(mapped, categories=cats)

    if holidays is not None:
        hol = holidays.copy()
        hol["date"] = pd.to_datetime(hol["date"], errors="raise").dt.normalize()
        active = hol[~hol["transferred"].fillna(False).astype(bool)]
        nat_dates = set(active.loc[(active["locale"] == "National") & (active["type"] != "Work Day"), "date"])
        work_dates = set(active.loc[active["type"] == "Work Day", "date"])
        event_dates = set(active.loc[active["type"] == "Event", "date"])
        bridge_dates = set(active.loc[active["type"].isin(["Bridge", "Additional"]), "date"])

        is_nat = target_dates.isin(nat_dates)
        is_nat_tom = (target_dates + pd.Timedelta(days=1)).isin(nat_dates)
        is_nat_yest = (target_dates - pd.Timedelta(days=1)).isin(nat_dates)
        features["is_national_holiday"] = np.asarray(is_nat, dtype=np.float32)
        features["is_national_holiday_tomorrow"] = np.asarray(is_nat_tom, dtype=np.float32)
        features["is_national_holiday_yesterday"] = np.asarray(is_nat_yest, dtype=np.float32)
        features["is_work_day"] = np.asarray(target_dates.isin(work_dates), dtype=np.float32)
        features["is_event"] = np.asarray(target_dates.isin(event_dates), dtype=np.float32)
        features["is_bridge_holiday"] = np.asarray(target_dates.isin(bridge_dates), dtype=np.float32)

        if stores is not None:
            store_meta = stores.set_index("store_nbr")
            target_cities = targets["store_nbr"].map(store_meta["city"]).to_numpy()
            target_states = targets["store_nbr"].map(store_meta["state"]).to_numpy()
            reg_pairs = set(
                zip(
                    active.loc[active["locale"] == "Regional", "date"],
                    active.loc[active["locale"] == "Regional", "locale_name"],
                )
            )
            loc_pairs = set(
                zip(
                    active.loc[active["locale"] == "Local", "date"],
                    active.loc[active["locale"] == "Local", "locale_name"],
                )
            )
            is_reg = np.array([(d, s) in reg_pairs for d, s in zip(target_dates, target_states)], dtype=np.float32)
            is_loc = np.array([(d, c) in loc_pairs for d, c in zip(target_dates, target_cities)], dtype=np.float32)
            features["is_regional_holiday"] = is_reg
            features["is_local_holiday"] = is_loc
            features["is_any_holiday"] = np.asarray((is_nat | (is_reg > 0) | (is_loc > 0)), dtype=np.float32)

    if oil is not None:
        oil_df = oil.copy()
        oil_df["date"] = pd.to_datetime(oil_df["date"], errors="raise").dt.normalize()
        oil_series = oil_df.set_index("date")["dcoilwtico"].sort_index()
        full_oil_idx = pd.date_range(min(calendar[0], oil_series.index.min()), max(calendar[-1], target_dates.max()), freq="D")
        oil_daily = oil_series.reindex(full_oil_idx).ffill().bfill()
        oil_vals = oil_daily.to_numpy(dtype=np.float32)
        oil_pos = np.asarray((target_dates - full_oil_idx[0]).days, dtype=np.int32)
        oil_anchor = oil_pos - int(horizon)
        oil_lag = np.full(len(targets), np.nan, dtype=np.float32)
        valid_oil = (oil_anchor >= 0) & (oil_anchor < len(oil_vals))
        oil_lag[valid_oil] = oil_vals[oil_anchor[valid_oil]]
        oil_roll_28 = oil_daily.rolling(28, min_periods=1).mean().to_numpy(dtype=np.float32)
        oil_mean_28 = np.full(len(targets), np.nan, dtype=np.float32)
        oil_mean_28[valid_oil] = oil_roll_28[oil_anchor[valid_oil]]
        features[f"oil_lag_{horizon}"] = oil_lag
        features["oil_roll_mean_28"] = oil_mean_28
        features["oil_trend_28"] = oil_lag - oil_mean_28

    if transactions is not None:
        tx = transactions.copy()
        tx["date"] = pd.to_datetime(tx["date"], errors="raise").dt.normalize()
        tx = tx[(tx["date"] >= calendar[0]) & (tx["date"] <= calendar[-1])]
        tx_store_codes = pd.Categorical(tx["store_nbr"], categories=target_stores.categories).codes
        valid_tx = tx_store_codes >= 0
        if valid_tx.any():
            tx_panel = (
                pd.DataFrame({
                    "date": tx.loc[valid_tx, "date"],
                    "store": tx_store_codes[valid_tx],
                    "value": np.log1p(pd.to_numeric(tx.loc[valid_tx, "transactions"], errors="raise").to_numpy(dtype=np.float32)),
                })
                .pivot(index="date", columns="store", values="value")
                .reindex(index=calendar, columns=np.arange(len(target_stores.categories)))
            )
            tx_matrix = tx_panel.to_numpy(dtype=np.float32)
            t_store_idx = target_stores.codes.astype(np.int32)
            features[f"tx_lag_{horizon}"] = _sample(tx_matrix, row_indices - int(horizon), t_store_idx)
            features["tx_roll_mean_7"] = _sample(
                tx_panel.rolling(7, min_periods=1).mean().to_numpy(dtype=np.float32), anchor, t_store_idx
            )
            features["tx_roll_mean_28"] = _sample(
                tx_panel.rolling(28, min_periods=1).mean().to_numpy(dtype=np.float32), anchor, t_store_idx
            )

    return pd.DataFrame(features, index=targets.index)
