"""Train a global XGBoost model to forecast daily product sales."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor


LOOKBACK_DAYS = 28
REQUIRED_COLUMNS = ("time", "transactID", "itemID", "order", "salesPrice")
FEATURE_COLUMNS = [
    "itemID",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "mean_7",
    "mean_28",
    "weekday_sin",
    "weekday_cos",
    "year_day_sin",
    "year_day_cos",
    "day_index",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Forecast daily product sales from a pipe-delimited order file."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("orders.csv") / "orders.csv",
        help="Path to orders file (default: orders.csv\\orders.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for model and CSV outputs (default: outputs).",
    )
    parser.add_argument(
        "--forecast-days",
        type=int,
        default=28,
        help="Number of days to forecast (default: 28).",
    )
    parser.add_argument(
        "--holdout-days",
        type=int,
        default=28,
        help="Most recent days reserved for time-ordered evaluation (default: 28).",
    )
    return parser.parse_args()


def read_orders(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Orders file not found: {path}")

    orders = pd.read_csv(
        path,
        sep="|",
        dtype={"transactID": "string", "itemID": "string"},
    )
    missing = set(REQUIRED_COLUMNS).difference(orders.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    orders = orders[list(REQUIRED_COLUMNS)].copy()

    orders["time"] = pd.to_datetime(orders["time"], errors="coerce")
    orders["order"] = pd.to_numeric(orders["order"], errors="coerce")
    orders["salesPrice"] = pd.to_numeric(orders["salesPrice"], errors="coerce")
    if orders.isna().any().any():
        raise ValueError("Input contains missing or invalid required values.")
    if (orders["order"] < 0).any():
        raise ValueError("Negative order quantities are unsupported.")
    if (orders["salesPrice"] < 0).any():
        raise ValueError("Negative salesPrice values are unsupported.")
    if orders.empty:
        raise ValueError("Input file has no order rows.")

    return orders


def build_demand_history(
    orders: pd.DataFrame,
) -> tuple[list[str], pd.DatetimeIndex, np.ndarray]:
    items = sorted(orders["itemID"].unique().tolist())
    dates = pd.date_range(
        orders["time"].min().normalize(),
        orders["time"].max().normalize(),
        freq="D",
    )
    daily = (
        orders.assign(date=orders["time"].dt.normalize())
        .groupby(["itemID", "date"], observed=True)["order"]
        .sum()
        .unstack(fill_value=0)
        .reindex(index=items, columns=dates, fill_value=0)
    )
    demand = daily.to_numpy(dtype=np.float32, copy=True)
    return items, dates, demand


def feature_frame(
    history: np.ndarray,
    dates: pd.DatetimeIndex,
    day_indices: np.ndarray,
    item_count: int,
) -> pd.DataFrame:
    if len(day_indices) == 0:
        raise ValueError("No dates available to build model features.")

    calendar = dates.take(day_indices)
    weekday = calendar.day_of_week.to_numpy(dtype=np.float32)
    year_day = calendar.day_of_year.to_numpy(dtype=np.float32)

    def flattened(values: np.ndarray) -> np.ndarray:
        return values.reshape(-1)

    rows = item_count * len(day_indices)
    return pd.DataFrame(
        {
            "itemID": pd.Categorical(
                np.repeat(np.arange(item_count, dtype=np.int32), len(day_indices)),
                categories=np.arange(item_count, dtype=np.int32),
            ),
            "lag_1": flattened(history[:, day_indices - 1]),
            "lag_7": flattened(history[:, day_indices - 7]),
            "lag_14": flattened(history[:, day_indices - 14]),
            "lag_28": flattened(history[:, day_indices - 28]),
            "mean_7": flattened(
                np.stack(
                    [history[:, day - 7 : day].mean(axis=1) for day in day_indices],
                    axis=1,
                )
            ),
            "mean_28": flattened(
                np.stack(
                    [history[:, day - 28 : day].mean(axis=1) for day in day_indices],
                    axis=1,
                )
            ),
            "weekday_sin": np.tile(np.sin(2 * np.pi * weekday / 7), item_count),
            "weekday_cos": np.tile(np.cos(2 * np.pi * weekday / 7), item_count),
            "year_day_sin": np.tile(np.sin(2 * np.pi * year_day / 365.25), item_count),
            "year_day_cos": np.tile(np.cos(2 * np.pi * year_day / 365.25), item_count),
            "day_index": np.tile(day_indices.astype(np.float32), item_count),
        },
        columns=FEATURE_COLUMNS,
        copy=False,
    )


def make_model() -> XGBRegressor:
    return XGBRegressor(
        objective="reg:squarederror",
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,
        reg_lambda=5,
        tree_method="hist",
        enable_categorical=True,
        n_jobs=-1,
        random_state=42,
    )


def predict_days(
    model: XGBRegressor,
    history: np.ndarray,
    dates: pd.DatetimeIndex,
    day_indices: range,
) -> np.ndarray:
    predictions = np.empty((history.shape[0], len(day_indices)), dtype=np.float32)
    for offset, day in enumerate(day_indices):
        x = feature_frame(
            history,
            dates,
            np.asarray([day], dtype=np.int32),
            history.shape[0],
        )
        prediction = np.maximum(model.predict(x), 0).astype(np.float32)
        history[:, day] = prediction
        predictions[:, offset] = prediction
    return predictions


def evaluate(
    actual: np.ndarray, predicted: np.ndarray, baseline: np.ndarray
) -> dict[str, float]:
    def metrics(values: np.ndarray) -> dict[str, float]:
        errors = values - actual
        total_actual = float(actual.sum())
        return {
            "mae_units_per_item_day": float(np.abs(errors).mean()),
            "rmse_units_per_item_day": float(np.sqrt(np.square(errors).mean())),
            "wape": (
                float(np.abs(errors).sum() / total_actual)
                if total_actual
                else 0.0
            ),
            "forecast_total_units": float(values.sum()),
            "actual_total_units": total_actual,
        }

    return {
        "xgboost": metrics(predicted),
        "same_weekday_last_week_baseline": metrics(baseline),
    }


def main() -> None:
    args = parse_args()
    if args.forecast_days < 1 or args.holdout_days < 1:
        raise ValueError("--forecast-days and --holdout-days must be positive.")

    orders = read_orders(args.input)
    items, dates, demand = build_demand_history(orders)
    item_count, day_count = demand.shape
    if day_count <= LOOKBACK_DAYS + args.holdout_days:
        raise ValueError(
            f"Need more than {LOOKBACK_DAYS + args.holdout_days} days of data; "
            f"found {day_count}."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    first_test_day = day_count - args.holdout_days
    train_days = np.arange(LOOKBACK_DAYS, first_test_day, dtype=np.int32)

    training_x = feature_frame(demand, dates, train_days, item_count)
    training_y = demand[:, train_days].reshape(-1)
    evaluation_model = make_model()
    evaluation_model.fit(training_x, training_y, verbose=False)

    test_history = np.zeros_like(demand)
    test_history[:, :first_test_day] = demand[:, :first_test_day]
    test_predictions = predict_days(
        evaluation_model,
        test_history,
        dates,
        range(first_test_day, day_count),
    )
    actual_test = demand[:, first_test_day:]
    baseline_history = np.zeros_like(demand)
    baseline_history[:, :first_test_day] = demand[:, :first_test_day]
    baseline = np.empty_like(actual_test)
    for offset, day in enumerate(range(first_test_day, day_count)):
        baseline[:, offset] = baseline_history[:, day - 7]
        baseline_history[:, day] = baseline[:, offset]

    metrics = evaluate(actual_test, test_predictions, baseline)
    metrics["evaluation"] = {
        "holdout_days": int(args.holdout_days),
        "holdout_start": dates[first_test_day].date().isoformat(),
        "holdout_end": dates[-1].date().isoformat(),
        "item_count": int(item_count),
    }
    (args.output_dir / "holdout_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    # Refit with all observed dates before forecasting beyond the dataset.
    final_days = np.arange(LOOKBACK_DAYS, day_count, dtype=np.int32)
    final_x = feature_frame(demand, dates, final_days, item_count)
    final_y = demand[:, final_days].reshape(-1)
    model = make_model()
    model.fit(final_x, final_y, verbose=False)
    model.save_model(args.output_dir / "xgboost_sales_model.json")

    future_dates = pd.date_range(
        dates[-1] + pd.Timedelta(days=1), periods=args.forecast_days, freq="D"
    )
    extended_dates = dates.append(future_dates)
    future_history = np.zeros(
        (item_count, day_count + args.forecast_days), dtype=np.float32
    )
    future_history[:, :day_count] = demand
    future_predictions = predict_days(
        model,
        future_history,
        extended_dates,
        range(day_count, day_count + args.forecast_days),
    )

    item_summary = (
        orders.assign(line_sales_value=orders["order"] * orders["salesPrice"])
        .groupby("itemID", observed=True)
        .agg(
            sales_units=("order", "sum"),
            transactions=("transactID", "nunique"),
            sales_value_estimate=("line_sales_value", "sum"),
        )
        .reindex(items)
    )
    item_summary["active_days"] = (demand > 0).sum(axis=1)
    item_summary["average_unit_sales_price"] = (
        item_summary["sales_value_estimate"] / item_summary["sales_units"]
    )
    item_summary.index.name = "itemID"
    item_summary.to_csv(args.output_dir / "product_sales_summary.csv")

    daily_forecast = pd.DataFrame(
        {
            "itemID": np.repeat(items, args.forecast_days),
            "forecast_date": np.tile(future_dates.strftime("%Y-%m-%d"), item_count),
            "predicted_units": future_predictions.reshape(-1),
        }
    )
    daily_forecast["average_unit_sales_price"] = daily_forecast["itemID"].map(
        item_summary["average_unit_sales_price"]
    )
    daily_forecast["gross_sales_value_estimate"] = (
        daily_forecast["predicted_units"]
        * daily_forecast["average_unit_sales_price"]
    )
    daily_forecast.to_csv(args.output_dir / "daily_sales_forecast.csv", index=False)

    forecast_summary = (
        daily_forecast.groupby("itemID", observed=True)
        .agg(
            forecast_units=("predicted_units", "sum"),
            gross_sales_value_estimate=("gross_sales_value_estimate", "sum"),
        )
        .sort_values("forecast_units", ascending=False)
    )
    forecast_summary.to_csv(args.output_dir / "product_forecast_summary.csv")

    print(f"Trained model for {item_count:,} products over {day_count} days.")
    print(f"Holdout WAPE: {metrics['xgboost']['wape']:.3f}")
    print(
        "Same-weekday baseline WAPE: "
        f"{metrics['same_weekday_last_week_baseline']['wape']:.3f}"
    )
    print(f"Outputs written to: {args.output_dir.resolve()}")
    print("Sales value is a gross estimate, not profit or an inventory recommendation.")


if __name__ == "__main__":
    main()
