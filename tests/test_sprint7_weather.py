"""Essential offline contract tests for Sprint 7 weather enrichment."""

from __future__ import annotations

import pandas as pd
import pytest

import sprint7_weather as weather


def _records() -> list[dict[str, object]]:
    return [
        {"DATE": "2024-01-01", "STATION": weather.STATION_ID, "TMAX": "10.0", "TMIN": "2.0", "PRCP": "0.0"},
        {"DATE": "2024-01-02", "STATION": weather.STATION_ID, "TMAX": "8.0", "TMIN": "0.0", "PRCP": "5.0"},
    ]


def test_weather_normalization_derives_mean_temperature_and_rain_flag() -> None:
    frame = weather.normalize_weather_records(_records())
    assert frame["mean_temperature_c"].tolist() == [6.0, 4.0]
    assert frame["rainy_day"].tolist() == [False, True]
    assert frame["noaa_tavg_c"].isna().all()


def test_join_reports_complete_date_coverage() -> None:
    demand = pd.DataFrame({"date": pd.to_datetime(["2024-01-01", "2024-01-02"]), "demand": [100, 200]})
    joined, coverage = weather.join_demand_weather(demand, weather.normalize_weather_records(_records()))
    assert len(joined) == 2
    assert coverage["join_coverage_pct"] == pytest.approx(100.0)
    assert coverage["taxi_only_days"] == 0
    assert coverage["weather_only_days"] == 0


def test_relationship_summary_preserves_weekday_weekend_and_rain_counts() -> None:
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    frame = pd.DataFrame(
        {
            "date": dates,
            "demand": [100, 110, 90, 95],
            "mean_temperature_c": [2, 3, 4, 5],
            "precipitation_mm": [0, 2, 0, 4],
            "rainy_day": [False, True, False, True],
        }
    )
    grouped, report = weather.analyze_weather_relationship(frame)
    assert grouped["days"].sum() == 4
    assert report["complete_analysis_days"] == 4
    assert report["missing_values"]["demand"] == 0
    assert len(report["overall_rain_summary"]) == 2


def test_demand_loader_requires_the_366_day_sprint5_artifact(tmp_path) -> None:
    invalid = tmp_path / "daily_demand.csv"
    pd.DataFrame({"date": ["2024-01-01"], "demand": [1]}).to_csv(invalid, index=False)
    with pytest.raises(ValueError, match="366"):
        weather.load_taxi_demand(invalid)


def test_source_contract_is_explicit() -> None:
    assert weather.STATION_ID == "USW00094728"
    assert weather.NOAA_API_URL.startswith("https://www.ncei.noaa.gov/")
    assert weather.YEAR == 2024
