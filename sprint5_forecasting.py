"""Bounded-memory daily yellow-taxi demand forecasting for Sprint 5.

The module aggregates the persisted Sprint 2 DuckDB view to one 2024 daily
series, compares a seven-day seasonal-naive forecast with a small SARIMA
search, and writes compact CSV, JSON, and Plotly artifacts.  The 41M-row
source is never loaded into Pandas; only the 366-row aggregate is materialized.
All validation and test forecasts use expanding histories ending before the
forecast window, so future observations cannot leak into a prediction.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import platform
import resource
import time
import uuid
import warnings
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import duckdb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from statsmodels.tsa.statespace.sarimax import SARIMAX

import sprint2_eda as sprint2
from download_data import RAW_DIR, RESULTS_DIR, sha256_file


LOGGER = logging.getLogger("nyc_taxi_sprint5")

FORECAST_DIR = RESULTS_DIR / "forecasting"
FIGURE_DIR = FORECAST_DIR / "figures"
DAILY_DEMAND_PATH = FORECAST_DIR / "daily_demand.csv"
FORECAST_METRICS_PATH = FORECAST_DIR / "forecast_metrics.csv"
ROLLING_FORECASTS_PATH = FORECAST_DIR / "rolling_forecasts.csv"
MODEL_CONFIGURATIONS_PATH = FORECAST_DIR / "model_configurations.json"
FUTURE_FORECAST_PATH = FORECAST_DIR / "future_forecast.csv"
FORECAST_REPORT_PATH = FORECAST_DIR / "forecast_report.json"
EXECUTION_REPORT_PATH = RESULTS_DIR / "sprint5_execution_report.json"

YEAR = 2024
SEASONAL_PERIOD = 7
DUCKDB_THREADS = 2
OUTPUT_RESERVE_BYTES = 128 * 1024**2
EXPECTED_DAILY_ROWS = 366
EXPECTED_TOTAL_DEMAND = 41_169_664

SPLIT_BOUNDS = {
    "train": (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-11-01")),
    "validation": (pd.Timestamp("2024-11-01"), pd.Timestamp("2024-12-01")),
    "test": (pd.Timestamp("2024-12-01"), pd.Timestamp("2025-01-01")),
}

SARIMA_CANDIDATES: list[dict[str, Any]] = [
    {
        "candidate_id": "sarima_011_011_7",
        "order": [0, 1, 1],
        "seasonal_order": [0, 1, 1, 7],
        "trend": "n",
    },
    {
        "candidate_id": "sarima_101_011_7",
        "order": [1, 0, 1],
        "seasonal_order": [0, 1, 1, 7],
        "trend": "n",
    },
    {
        "candidate_id": "sarima_111_011_7",
        "order": [1, 1, 1],
        "seasonal_order": [0, 1, 1, 7],
        "trend": "n",
    },
    {
        "candidate_id": "sarima_011_110_7",
        "order": [0, 1, 1],
        "seasonal_order": [1, 1, 0, 7],
        "trend": "n",
    },
]


def _json_safe(value: Any) -> Any:
    """Convert common NumPy/Pandas values and non-finite floats to JSON."""
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is pd.NaT or (pd.isna(value) and not isinstance(value, (str, bytes, bool))):
        return None
    return value


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write a compact UTF-8 JSON artifact with finite numeric values only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _utc_now() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(UTC).isoformat()


def _max_rss_mb() -> float:
    """Return this process's peak resident memory in megabytes."""
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if platform.system() == "Darwin":
        return raw / (1024.0 * 1024.0)
    return raw / 1024.0


def _raw_checksums() -> dict[str, str]:
    """Hash the immutable raw monthly files for an end-of-run integrity check."""
    return {path.name: sha256_file(path) for path in sprint2._raw_trip_paths()}


def complete_daily_series(aggregated: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Reindex a grouped date/count table to all 366 calendar dates.

    Inputs must contain ``date`` and ``demand``.  Missing calendar dates are
    recorded and represented as zero only in the completed series; the
    reconciliation total is calculated before this fill.
    """
    required = {"date", "demand"}
    missing_columns = required.difference(aggregated.columns)
    if missing_columns:
        raise ValueError(f"Daily aggregation is missing columns: {sorted(missing_columns)}")
    frame = aggregated[["date", "demand"]].copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    if frame["date"].duplicated().any():
        raise ValueError("Daily aggregation contains duplicate dates")
    frame["demand"] = pd.to_numeric(frame["demand"], errors="raise")
    expected_dates = pd.date_range(f"{YEAR}-01-01", f"{YEAR}-12-31", freq="D")
    indexed = frame.set_index("date").sort_index()
    outside = indexed.index.difference(expected_dates)
    if len(outside):
        raise ValueError(f"Daily aggregation contains dates outside {YEAR}: {list(outside)}")
    missing_dates = expected_dates.difference(indexed.index)
    original_total = int(indexed["demand"].sum())
    completed = indexed.reindex(expected_dates)
    completed["missing_date"] = completed["demand"].isna()
    completed["demand"] = completed["demand"].fillna(0).astype("int64")
    completed = completed.rename_axis("date").reset_index()
    completed["split"] = completed["date"].map(split_for_date)
    if len(completed) != EXPECTED_DAILY_ROWS:
        raise AssertionError(f"Expected {EXPECTED_DAILY_ROWS} daily observations, got {len(completed)}")
    reconciliation = {
        "expected_daily_observations": EXPECTED_DAILY_ROWS,
        "observed_daily_rows_before_reindex": int(len(frame)),
        "missing_date_count": int(len(missing_dates)),
        "missing_dates": [timestamp.date().isoformat() for timestamp in missing_dates],
        "aggregated_total_demand": original_total,
        "completed_total_demand": int(completed["demand"].sum()),
        "expected_total_demand": EXPECTED_TOTAL_DEMAND,
        "total_reconciles": original_total == EXPECTED_TOTAL_DEMAND == int(completed["demand"].sum()),
    }
    return completed, reconciliation


def aggregate_daily_demand(connection: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate valid 2024 pickup records to one daily demand row in DuckDB."""
    query = """
        SELECT CAST(tpep_pickup_datetime AS DATE) AS date,
               COUNT(*)::BIGINT AS demand
        FROM all_trips
        WHERE valid_pickup_2024
        GROUP BY 1
        ORDER BY 1
    """
    grouped = connection.execute(query).fetchdf()
    return complete_daily_series(grouped)


def split_for_date(value: Any) -> str:
    """Assign a calendar date to train, validation, or final-test bounds."""
    timestamp = pd.Timestamp(value)
    for split_name, (start, end) in SPLIT_BOUNDS.items():
        if start <= timestamp < end:
            return split_name
    raise ValueError(f"Date {timestamp.date()} is outside the 2024 forecasting range")


def chronological_split(series: pd.Series) -> dict[str, pd.Series]:
    """Return the non-overlapping January–October, November, and December slices."""
    normalized = pd.Series(series, copy=True).sort_index()
    normalized.index = pd.to_datetime(normalized.index).normalize()
    if normalized.index.duplicated().any() or not normalized.index.is_monotonic_increasing:
        raise ValueError("Daily series must have unique, increasing dates")
    result: dict[str, pd.Series] = {}
    for split_name, (start, end) in SPLIT_BOUNDS.items():
        part = normalized[(normalized.index >= start) & (normalized.index < end)]
        result[split_name] = part
    if (len(result["train"]), len(result["validation"]), len(result["test"])) != (305, 30, 31):
        raise AssertionError(
            "Expected chronological split lengths (305, 30, 31), got "
            f"{tuple(len(result[name]) for name in ('train', 'validation', 'test'))}"
        )
    if result["train"].index.max() >= result["validation"].index.min():
        raise AssertionError("Training and validation periods overlap")
    if result["validation"].index.max() >= result["test"].index.min():
        raise AssertionError("Validation and test periods overlap")
    return result


def rolling_window_specs(
    split_start: pd.Timestamp,
    split_end: pd.Timestamp,
    *,
    horizon: int = SEASONAL_PERIOD,
) -> list[dict[str, Any]]:
    """Create comparable complete seven-day forecast windows.

    Only complete seven-day windows are retained so validation and test metrics
    compare like-for-like horizons. Every forecast origin is a strict upper
    bound on the history available to the model; trailing partial calendar
    days are outside the comparable-window evaluation.
    """
    if horizon <= 0:
        raise ValueError("Forecast horizon must be positive")
    specs: list[dict[str, Any]] = []
    origin = pd.Timestamp(split_start)
    window_id = 1
    while origin + pd.Timedelta(days=horizon) <= pd.Timestamp(split_end):
        horizon_dates = pd.date_range(origin, periods=horizon, freq="D")
        specs.append(
            {
                "window_id": window_id,
                "origin": origin,
                "forecast_dates": horizon_dates,
                "nominal_horizon": horizon,
            }
        )
        origin = origin + pd.Timedelta(days=horizon)
        window_id += 1
    return specs


def seasonal_naive_forecast(history: pd.Series, horizon: int = SEASONAL_PERIOD, seasonal_period: int = SEASONAL_PERIOD) -> np.ndarray:
    """Repeat the last complete seasonal cycle for the requested horizon."""
    values = np.asarray(history, dtype=float)
    if len(values) < seasonal_period:
        raise ValueError("Seasonal-naive forecasting needs at least one full season")
    if horizon <= 0:
        raise ValueError("Forecast horizon must be positive")
    cycle = values[-seasonal_period:]
    prediction = np.tile(cycle, int(np.ceil(horizon / seasonal_period)))[:horizon]
    return validate_forecast(prediction)


def sarima_forecast(history: pd.Series, config: Mapping[str, Any], horizon: int = SEASONAL_PERIOD) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit one SARIMA configuration and return mean and 95% forecast bounds."""
    if len(history) < 30:
        raise ValueError("SARIMA forecasting needs at least 30 observations")
    order = tuple(int(value) for value in config["order"])
    seasonal_order = tuple(int(value) for value in config["seasonal_order"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(
            history.astype(float),
            order=order,
            seasonal_order=seasonal_order,
            trend=config.get("trend", "n"),
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        fitted = model.fit(disp=False, maxiter=80)
        forecast_result = fitted.get_forecast(steps=horizon)
        mean = np.asarray(forecast_result.predicted_mean, dtype=float)
        interval = forecast_result.conf_int(alpha=0.05)
    lower = np.asarray(interval.iloc[:, 0] if hasattr(interval, "iloc") else interval[:, 0], dtype=float)
    upper = np.asarray(interval.iloc[:, 1] if hasattr(interval, "iloc") else interval[:, 1], dtype=float)
    return validate_forecast(mean), np.maximum(lower, 0.0), np.maximum(upper, 0.0)


def validate_forecast(values: Sequence[float]) -> np.ndarray:
    """Validate and clip a demand forecast to finite non-negative counts."""
    result = np.asarray(values, dtype=float)
    if result.ndim != 1 or not np.isfinite(result).all():
        raise ValueError("Forecast contains non-finite or non-vector values")
    return np.maximum(result, 0.0)


def compute_metrics(actual: Sequence[float], predicted: Sequence[float]) -> dict[str, float | int | None]:
    """Calculate MAE, RMSE, and non-zero-denominator MAPE."""
    observed = np.asarray(actual, dtype=float)
    forecast = np.asarray(predicted, dtype=float)
    if observed.shape != forecast.shape or not len(observed):
        raise ValueError("Actual and predicted arrays must be non-empty and equal length")
    if not np.isfinite(observed).all() or not np.isfinite(forecast).all():
        raise ValueError("Metrics require finite actual and predicted values")
    errors = forecast - observed
    nonzero = observed != 0
    mape = float(np.mean(np.abs(errors[nonzero] / observed[nonzero])) * 100.0) if nonzero.any() else None
    return {
        "n_observations": int(len(observed)),
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "mape_pct": mape,
    }


def _history_for_origin(series: pd.Series, origin: pd.Timestamp) -> pd.Series:
    """Return only observations strictly before a rolling forecast origin."""
    history = series[series.index < origin]
    if len(history) == 0 or history.index.max() >= origin:
        raise AssertionError(f"Forecast history leaks data at origin {origin.date()}")
    return history


def _forecast_method(history: pd.Series, method: str, config: Mapping[str, Any] | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dispatch a cached history to the selected forecast method."""
    if method == "SeasonalNaive":
        mean = seasonal_naive_forecast(history)
        empty = np.full(SEASONAL_PERIOD, np.nan, dtype=float)
        return mean, empty, empty
    if method == "SARIMA":
        if config is None:
            raise ValueError("SARIMA requires a configuration")
        return sarima_forecast(history, config)
    raise ValueError(f"Unknown forecasting method: {method}")


def evaluate_rolling_windows(
    series: pd.Series,
    split_name: str,
    method: str,
    config: Mapping[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate one method on expanding-history seven-day rolling windows."""
    split_start, split_end = SPLIT_BOUNDS[split_name]
    rows: list[dict[str, Any]] = []
    fit_seconds = 0.0
    specs = rolling_window_specs(split_start, split_end)
    for spec in specs:
        origin = spec["origin"]
        history = _history_for_origin(series, origin)
        started = time.perf_counter()
        mean, lower, upper = _forecast_method(history, method, config)
        fit_seconds += time.perf_counter() - started
        dates = spec["forecast_dates"]
        if len(mean) < len(dates):
            raise AssertionError("Forecast shorter than evaluation window")
        actual = series.loc[dates].to_numpy(dtype=float)
        for offset, timestamp in enumerate(dates):
            rows.append(
                {
                    "split": split_name,
                    "method": method,
                    "candidate_id": (config or {}).get("candidate_id", "seasonal_naive"),
                    "window_id": spec["window_id"],
                    "origin": origin,
                    "date": timestamp,
                    "actual": float(actual[offset]),
                    "predicted": float(mean[offset]),
                    "lower_95": float(lower[offset]) if np.isfinite(lower[offset]) else np.nan,
                    "upper_95": float(upper[offset]) if np.isfinite(upper[offset]) else np.nan,
                    "history_end": history.index.max(),
                }
            )
    frame = pd.DataFrame(rows)
    metrics = compute_metrics(frame["actual"], frame["predicted"])
    metrics.update(
        {
            "split": split_name,
            "method": method,
            "candidate_id": (config or {}).get("candidate_id", "seasonal_naive"),
            "window_count": int(len(specs)),
            "fit_and_forecast_seconds": float(fit_seconds),
            "status": "ok",
        }
    )
    return frame, metrics


def _aggregate_daily_frame(daily: pd.DataFrame) -> pd.Series:
    """Validate the daily artifact and return a date-indexed demand series."""
    if len(daily) != EXPECTED_DAILY_ROWS:
        raise ValueError(f"Expected {EXPECTED_DAILY_ROWS} daily rows, got {len(daily)}")
    result = daily.set_index(pd.to_datetime(daily["date"]))["demand"].astype(float)
    if result.index.duplicated().any() or result.isna().any():
        raise ValueError("Daily demand series must have unique, non-null dates and demand")
    return result.sort_index()


def _create_visualizations(daily: pd.DataFrame, test_forecasts: pd.DataFrame, future: pd.DataFrame) -> dict[str, str]:
    """Write exactly three lightweight offline Plotly JSON specifications."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    historical = go.Figure()
    for split_name, color in [("train", "#1f77b4"), ("validation", "#ff7f0e"), ("test", "#2ca02c")]:
        subset = daily[daily["split"] == split_name]
        historical.add_trace(go.Scatter(x=subset["date"], y=subset["demand"], mode="lines", name=f"Observed {split_name}", line={"color": color}))
    historical.update_layout(title="Observed daily NYC yellow-taxi demand (2024)", xaxis_title="Pickup date", yaxis_title="Eligible pickup trips", template="plotly_white")
    path = FIGURE_DIR / "historical_daily_demand.json"
    historical.write_json(path)
    paths["historical_daily_demand"] = str(path)

    comparison = go.Figure()
    comparison.add_trace(go.Scatter(x=test_forecasts["date"], y=test_forecasts["actual"], mode="lines+markers", name="Observed December demand", line={"color": "#1f77b4"}))
    comparison.add_trace(go.Scatter(x=test_forecasts["date"], y=test_forecasts["predicted"], mode="lines+markers", name="Predicted December demand", line={"color": "#d62728"}))
    comparison.update_layout(title="December actual versus predicted demand", xaxis_title="Pickup date", yaxis_title="Eligible pickup trips", template="plotly_white")
    path = FIGURE_DIR / "actual_vs_predicted_test_demand.json"
    comparison.write_json(path)
    paths["actual_vs_predicted_test_demand"] = str(path)

    future_fig = go.Figure()
    recent = daily[daily["date"] >= pd.Timestamp("2024-11-20")]
    future_fig.add_trace(go.Scatter(x=recent["date"], y=recent["demand"], mode="lines+markers", name="Observed through 2024-12-31", line={"color": "#1f77b4"}))
    future_fig.add_trace(go.Scatter(x=future["date"], y=future["forecast"], mode="lines+markers", name="Forecast Jan 1–7, 2025", line={"color": "#9467bd", "dash": "dash"}))
    if future["lower_95"].notna().any() and future["upper_95"].notna().any():
        future_fig.add_trace(go.Scatter(x=future["date"], y=future["upper_95"], mode="lines", line={"width": 0}, showlegend=False, hoverinfo="skip"))
        future_fig.add_trace(go.Scatter(x=future["date"], y=future["lower_95"], mode="lines", line={"width": 0}, fill="tonexty", fillcolor="rgba(148,103,189,0.20)", name="95% interval", hoverinfo="skip"))
    future_fig.update_layout(title="Seven-day demand forecast after the observed 2024 period", xaxis_title="Pickup date", yaxis_title="Eligible pickup trips", template="plotly_white")
    path = FIGURE_DIR / "seven_day_future_forecast.json"
    future_fig.write_json(path)
    paths["seven_day_future_forecast"] = str(path)
    return paths


def _view_available() -> bool:
    """Check whether the persisted all_trips view can be opened."""
    if not sprint2.VIEW_DATABASE.exists():
        return False
    connection = None
    try:
        connection = sprint2.connect_duckdb(str(sprint2.VIEW_DATABASE), temp_dir=sprint2.TEMP_DIR / "sprint5-view-check")
        connection.execute("SELECT 1 FROM all_trips LIMIT 1").fetchone()
        return True
    except Exception:
        return False
    finally:
        if connection is not None:
            connection.close()


def run_sprint5(*, ensure_sprint2: bool = True) -> dict[str, Any]:
    """Run the Sprint 5 forecast, write artifacts, and return the report."""
    started = time.perf_counter()
    started_at_utc = _utc_now()
    start_budget = sprint2.assert_resource_budget(reserve_bytes=OUTPUT_RESERVE_BYTES, context="Sprint 5 startup")
    FORECAST_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    raw_before = _raw_checksums()
    if ensure_sprint2 and not _view_available():
        sprint2.run_sprint2()
    run_temp_dir = sprint2.TEMP_DIR / f"sprint5-{os.getpid()}-{uuid.uuid4().hex}"
    connection = None
    successful = False
    cleanup: dict[str, Any] = {"temporary_directory": str(run_temp_dir), "removed_paths": [], "removed_bytes": 0, "removed_gib": 0.0}
    try:
        connection = sprint2.connect_duckdb(str(sprint2.VIEW_DATABASE), temp_dir=run_temp_dir)
        daily, reconciliation = aggregate_daily_demand(connection)
        daily.to_csv(DAILY_DEMAND_PATH, index=False)
        series = _aggregate_daily_frame(daily)
        split_series = chronological_split(series)

        all_rolling: list[pd.DataFrame] = []
        validation_metrics: list[dict[str, Any]] = []
        baseline_validation, baseline_validation_metrics = evaluate_rolling_windows(series, "validation", "SeasonalNaive")
        all_rolling.append(baseline_validation)
        validation_metrics.append(baseline_validation_metrics)
        sarima_validation: list[tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]] = []
        for candidate in SARIMA_CANDIDATES:
            frame, metrics = evaluate_rolling_windows(series, "validation", "SARIMA", candidate)
            sarima_validation.append((frame, metrics, candidate))
            all_rolling.append(frame)
            validation_metrics.append(metrics)
        successful_sarima = [item for item in sarima_validation if item[1]["status"] == "ok"]
        if not successful_sarima:
            raise RuntimeError("All SARIMA validation candidates failed")
        best_sarima_frame, best_sarima_metrics, best_sarima_config = min(successful_sarima, key=lambda item: float(item[1]["mae"]))
        selected_metrics = min(validation_metrics, key=lambda item: float(item["mae"]))
        selected_method = str(selected_metrics["method"])
        selected_config = None if selected_method == "SeasonalNaive" else next(candidate for candidate in SARIMA_CANDIDATES if candidate["candidate_id"] == selected_metrics["candidate_id"])

        test_baseline, test_baseline_metrics = evaluate_rolling_windows(series, "test", "SeasonalNaive")
        all_rolling.append(test_baseline)
        test_sarima, test_sarima_metrics = evaluate_rolling_windows(series, "test", "SARIMA", best_sarima_config)
        all_rolling.append(test_sarima)
        test_sarima_metrics["selection_role"] = "best_sarima_by_validation_mae"
        test_baseline_metrics["selection_role"] = "baseline"
        selected_metrics["selection_role"] = "selected_by_validation_mae"

        rolling_forecasts = pd.concat(all_rolling, ignore_index=True)
        rolling_forecasts.to_csv(ROLLING_FORECASTS_PATH, index=False)
        metric_rows = validation_metrics + [test_baseline_metrics, test_sarima_metrics]
        metrics_frame = pd.DataFrame(metric_rows)
        metrics_frame.to_csv(FORECAST_METRICS_PATH, index=False)

        future_mean, future_lower, future_upper = _forecast_method(series, selected_method, selected_config)
        future_dates = pd.date_range("2025-01-01", periods=7, freq="D")
        future = pd.DataFrame(
            {
                "date": future_dates,
                "forecast": future_mean,
                "lower_95": future_lower,
                "upper_95": future_upper,
                "forecast_type": "future_forecast",
                "model": selected_method,
                "observed_demand": np.nan,
            }
        )
        future.to_csv(FUTURE_FORECAST_PATH, index=False)
        configurations = {
            "seasonal_naive": {"method": "SeasonalNaive", "seasonal_period": SEASONAL_PERIOD, "horizon": SEASONAL_PERIOD},
            "sarima_search": SARIMA_CANDIDATES,
            "selection_rule": "Minimum validation MAE only",
            "selected_model": {"method": selected_method, "candidate_id": selected_metrics["candidate_id"], "configuration": selected_config},
            "test_sarima_configuration": best_sarima_config,
        }
        _write_json(MODEL_CONFIGURATIONS_PATH, configurations)
        test_selected = test_baseline if selected_method == "SeasonalNaive" else test_sarima
        visualizations = _create_visualizations(daily, test_selected, future)
        raw_after = _raw_checksums()
        resource_usage = {
            "wall_time_seconds": float(time.perf_counter() - started),
            "max_rss_mb_process": _max_rss_mb(),
            "start_resource_budget": start_budget,
            "end_resource_budget": sprint2.resource_budget_snapshot(),
            "duckdb_memory_limit": sprint2.MAX_DUCKDB_MEMORY,
            "duckdb_temp_directory_limit": sprint2.MAX_DUCKDB_TEMP_SIZE,
            "duckdb_threads": DUCKDB_THREADS,
        }
        report: dict[str, Any] = {
            "pipeline": "sprint5_forecasting",
            "daily_observation_count": int(len(daily)),
            "daily_date_range": {"start": str(daily["date"].min().date()), "end": str(daily["date"].max().date())},
            "aggregation_reconciliation": reconciliation,
            "chronological_split": {name: {"start": str(part.index.min().date()), "end": str(part.index.max().date()), "observations": int(len(part))} for name, part in split_series.items()},
            "model_configurations": configurations,
            "validation_results": validation_metrics,
            "test_results": [test_baseline_metrics, test_sarima_metrics],
            "selection": {
                "selected_model": selected_method,
                "selected_candidate_id": selected_metrics["candidate_id"],
                "criterion": "validation_mae",
                "selected_validation_mae": selected_metrics["mae"],
                "best_sarima_candidate_id": best_sarima_metrics["candidate_id"],
            },
            "future_forecast": future.to_dict(orient="records"),
            "visualizations": visualizations,
            "metrics_definitions": {
                "mae": "Mean absolute error in trips",
                "rmse": "Root mean squared error in trips; larger errors receive more weight",
                "mape_pct": "Mean absolute percentage error over non-zero observed days",
            },
            "limitations": [
                "The forecast uses only daily pickup counts and a short 2024 history; it does not include holidays, weather, events, or exogenous drivers.",
                "Validation and December test metrics use four complete, non-overlapping seven-day windows; trailing partial calendar days are excluded so all reported windows have the same horizon.",
                "The SARIMA interval is model-based and does not include structural or data-source uncertainty.",
                "The selected model is optimized for validation MAE and may not be best for other horizons or years.",
            ],
            "resource_usage": resource_usage,
            "raw_files_unchanged": raw_before == raw_after,
            "artifacts": {
                "daily_demand": str(DAILY_DEMAND_PATH),
                "forecast_metrics": str(FORECAST_METRICS_PATH),
                "rolling_forecasts": str(ROLLING_FORECASTS_PATH),
                "model_configurations": str(MODEL_CONFIGURATIONS_PATH),
                "future_forecast": str(FUTURE_FORECAST_PATH),
            },
            "status": "PASS",
        }
        _write_json(FORECAST_REPORT_PATH, report)
        successful = True
    finally:
        if connection is not None:
            connection.close()
        if successful:
            cleanup = sprint2.cleanup_pipeline_temporary_files(run_temp_dir)
    end_budget = sprint2.resource_budget_snapshot()
    execution = {
        "pipeline": "sprint5_forecasting",
        "started_at_utc": started_at_utc,
        "finished_at_utc": _utc_now(),
        "wall_time_seconds": float(time.perf_counter() - started),
        "max_rss_mb_process": _max_rss_mb(),
        "start_resource_budget": start_budget,
        "end_resource_budget": end_budget,
        "temporary_cleanup": cleanup,
        "duckdb_memory_limit": sprint2.MAX_DUCKDB_MEMORY,
        "duckdb_temp_directory_limit": sprint2.MAX_DUCKDB_TEMP_SIZE,
        "duckdb_threads": DUCKDB_THREADS,
        "duckdb_temp_directory": str(run_temp_dir),
        "raw_files_unchanged": raw_before == _raw_checksums(),
        "artifact_paths": [str(path) for path in (DAILY_DEMAND_PATH, FORECAST_METRICS_PATH, ROLLING_FORECASTS_PATH, MODEL_CONFIGURATIONS_PATH, FUTURE_FORECAST_PATH, FORECAST_REPORT_PATH)],
    }
    _write_json(EXECUTION_REPORT_PATH, execution)
    return {"report": report, "execution": execution}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the cached Sprint 5 forecasting workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-ensure-sprint2", action="store_true", help="Require the existing persisted Sprint 2 view")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    summary = run_sprint5(ensure_sprint2=not args.no_ensure_sprint2)
    report = summary["report"]
    print(f"Daily observations: {report['daily_observation_count']}")
    print(f"Selected model: {report['selection']['selected_model']} ({report['selection']['selected_candidate_id']})")
    print(f"Forecast report: {FORECAST_REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
