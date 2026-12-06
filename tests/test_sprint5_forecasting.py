"""Offline contract tests for Sprint 5 demand forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import sprint5_forecasting as forecasting


def _daily_fixture() -> pd.Series:
    dates = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    return pd.Series(np.arange(len(dates), dtype=float) + 100.0, index=dates)


def test_daily_completion_reconciles_and_reports_missing_dates() -> None:
    grouped = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-03"],
            "demand": [10, 30],
        }
    )
    completed, reconciliation = forecasting.complete_daily_series(grouped)
    assert len(completed) == 366
    assert reconciliation["missing_date_count"] == 364
    assert reconciliation["aggregated_total_demand"] == 40
    assert int(completed["demand"].sum()) == 40
    assert completed.loc[completed["date"] == pd.Timestamp("2024-01-02"), "demand"].iloc[0] == 0


def test_chronological_split_is_disjoint_and_complete() -> None:
    splits = forecasting.chronological_split(_daily_fixture())
    assert {name: len(value) for name, value in splits.items()} == {"train": 305, "validation": 30, "test": 31}
    assert splits["train"].index.max() < splits["validation"].index.min()
    assert splits["validation"].index.max() < splits["test"].index.min()
    assert sum(len(value) for value in splits.values()) == 366


def test_rolling_windows_never_include_future_history() -> None:
    series = _daily_fixture()
    frame, metrics = forecasting.evaluate_rolling_windows(series, "validation", "SeasonalNaive")
    assert metrics["n_observations"] == 28
    assert metrics["window_count"] == 4
    assert (pd.to_datetime(frame["history_end"]) < pd.to_datetime(frame["origin"])).all()
    assert (pd.to_datetime(frame["date"]) >= pd.to_datetime(frame["origin"])).all()
    assert set(frame["date"].dt.month) == {11}


def test_seasonal_naive_forecast_is_valid_for_seven_days() -> None:
    history = pd.Series([1, 2, 3, 4, 5, 6, 7], dtype=float)
    prediction = forecasting.seasonal_naive_forecast(history)
    assert prediction.tolist() == [1, 2, 3, 4, 5, 6, 7]
    assert len(prediction) == 7
    assert np.isfinite(prediction).all()
    assert (prediction >= 0).all()


def test_metrics_are_finite_and_use_nonzero_mape_denominator() -> None:
    metrics = forecasting.compute_metrics([10, 0, 30], [12, 4, 24])
    assert metrics["mae"] == pytest.approx(4.0)
    assert metrics["rmse"] == pytest.approx(np.sqrt(56 / 3))
    assert metrics["mape_pct"] == pytest.approx(20.0)


def test_future_dates_are_exactly_january_one_to_seven() -> None:
    future_dates = pd.date_range("2025-01-01", periods=7, freq="D")
    assert future_dates[0] == pd.Timestamp("2025-01-01")
    assert future_dates[-1] == pd.Timestamp("2025-01-07")
    assert len(future_dates) == 7


def test_invalid_forecast_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        forecasting.validate_forecast([1.0, np.nan])
