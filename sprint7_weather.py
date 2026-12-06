"""Short external-weather enrichment for Sprint 7.

The module downloads NOAA/NCEI Daily Summaries for Central Park station
USW00094728, caches the small response, and joins it to the existing 366-day
Sprint 5 taxi-demand series.  It reports descriptive associations only; no
causal or predictive claim is made.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import platform
import resource
import time
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
from plotly.subplots import make_subplots

import sprint2_eda as sprint2
from download_data import RESULTS_DIR


LOGGER = logging.getLogger("nyc_taxi_sprint7")

WEATHER_DIR = RESULTS_DIR / "weather"
FIGURE_DIR = WEATHER_DIR / "figures"
DEMAND_PATH = RESULTS_DIR / "forecasting" / "daily_demand.csv"
NOAA_RAW_PATH = WEATHER_DIR / "noaa_daily_summaries_2024.json"
WEATHER_CSV_PATH = WEATHER_DIR / "weather_daily_2024.csv"
JOINED_PATH = WEATHER_DIR / "taxi_demand_weather_2024.csv"
GROUP_SUMMARY_PATH = WEATHER_DIR / "rain_day_type_summary.csv"
WEATHER_REPORT_PATH = WEATHER_DIR / "weather_report.json"
EXECUTION_REPORT_PATH = RESULTS_DIR / "sprint7_execution_report.json"

NOAA_API_URL = "https://www.ncei.noaa.gov/access/services/data/v1"
STATION_ID = "USW00094728"
STATION_NAME = "NY CITY CENTRAL PARK, NY US"
STATION_LATITUDE = 40.77898
STATION_LONGITUDE = -73.96925
YEAR = 2024
NOAA_TIMEOUT_SECONDS = 60
OUTPUT_RESERVE_BYTES = 32 * 1024**2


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


def _write_json(path: Path, payload: Any) -> None:
    """Write a small JSON artifact with non-finite values normalized."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _max_rss_mb() -> float:
    """Return this process's peak resident memory in megabytes."""
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if platform.system() == "Darwin":
        return raw / (1024.0 * 1024.0)
    return raw / 1024.0


def load_taxi_demand(path: Path = DEMAND_PATH) -> pd.DataFrame:
    """Load the existing 366-row Sprint 5 daily demand artifact.

    Args:
        path: Cached ``daily_demand.csv`` path.

    Returns:
        A sorted 2024 frame with ``date`` and ``demand`` columns.
    """
    if not path.exists():
        raise FileNotFoundError(f"Sprint 5 demand artifact not found: {path}")
    demand = pd.read_csv(path, parse_dates=["date"])
    required = {"date", "demand"}
    missing = required.difference(demand.columns)
    if missing:
        raise ValueError(f"Demand artifact is missing columns: {sorted(missing)}")
    demand = demand[["date", "demand"]].copy().sort_values("date")
    demand["demand"] = pd.to_numeric(demand["demand"], errors="raise")
    if len(demand) != 366 or demand["date"].duplicated().any():
        raise ValueError("Taxi demand must contain exactly 366 unique daily observations")
    return demand.reset_index(drop=True)


def fetch_noaa_daily_summaries(*, force: bool = False, raw_path: Path = NOAA_RAW_PATH) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch or reuse NOAA/NCEI 2024 Daily Summaries for Central Park.

    Args:
        force: Download even when the cached response exists.
        raw_path: Small JSON cache path.

    Returns:
        Raw observation records and retrieval metadata.  The request uses
        NOAA metric units: Celsius for temperature and millimetres for PRCP.
    """
    query = {
        "dataset": "daily-summaries",
        "stations": STATION_ID,
        "startDate": f"{YEAR}-01-01",
        "endDate": f"{YEAR}-12-31",
        "dataTypes": "TAVG,TMAX,TMIN,PRCP",
        "units": "metric",
        "format": "json",
        "includeAttributes": "true",
    }
    retrieved_at = datetime.now(UTC).isoformat()
    cached = raw_path.exists() and not force
    if cached:
        records = json.loads(raw_path.read_text(encoding="utf-8"))
        status_code = 200
    else:
        response = requests.get(NOAA_API_URL, params=query, timeout=NOAA_TIMEOUT_SECONDS)
        response.raise_for_status()
        records = response.json()
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
        status_code = int(response.status_code)
    if not isinstance(records, list) or not records:
        raise ValueError("NOAA response did not contain daily observation records")
    metadata = {
        "source": "NOAA/NCEI Daily Summaries (GHCN-Daily)",
        "api_url": NOAA_API_URL,
        "station_id": STATION_ID,
        "station_name": STATION_NAME,
        "station_latitude": STATION_LATITUDE,
        "station_longitude": STATION_LONGITUDE,
        "period": {"start": f"{YEAR}-01-01", "end": f"{YEAR}-12-31"},
        "requested_data_types": ["TAVG", "TMAX", "TMIN", "PRCP"],
        "requested_units": "metric",
        "temperature_unit": "degrees Celsius",
        "precipitation_unit": "millimetres",
        "retrieval_method": "HTTPS GET to NOAA NCEI Access Data Service; JSON response cached locally",
        "retrieved_at_utc": retrieved_at,
        "http_status": status_code,
        "from_cache": cached,
        "raw_cache": str(raw_path),
    }
    return records, metadata


def normalize_weather_records(records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Normalize NOAA records and derive mean temperature when TAVG is absent.

    NOAA's returned ``TMAX`` and ``TMIN`` are metric degrees Celsius and
    ``PRCP`` is metric millimetres.  ``mean_temperature_c`` is the transparent
    arithmetic mean of available TMAX and TMIN values, not a NOAA TAVG field.
    """
    frame = pd.DataFrame(records)
    if "DATE" not in frame.columns:
        raise ValueError("NOAA records do not contain DATE")
    normalized = pd.DataFrame(
        {
            "date": pd.to_datetime(frame["DATE"], errors="coerce"),
            "station": frame.get("STATION", STATION_ID),
            "tmax_c": pd.to_numeric(frame.get("TMAX"), errors="coerce"),
            "tmin_c": pd.to_numeric(frame.get("TMIN"), errors="coerce"),
            "precipitation_mm": pd.to_numeric(frame.get("PRCP"), errors="coerce"),
            "noaa_tavg_c": pd.to_numeric(frame.get("TAVG"), errors="coerce"),
        }
    )
    normalized["mean_temperature_c"] = normalized[["noaa_tavg_c", "tmax_c", "tmin_c"]].apply(
        lambda row: row["noaa_tavg_c"] if pd.notna(row["noaa_tavg_c"]) else (row["tmax_c"] + row["tmin_c"]) / 2.0,
        axis=1,
    )
    normalized["precipitation_mm"] = normalized["precipitation_mm"].fillna(0.0)
    normalized["rainy_day"] = normalized["precipitation_mm"] > 0.0
    normalized = normalized.sort_values("date").reset_index(drop=True)
    if normalized["date"].isna().any() or normalized["date"].duplicated().any():
        raise ValueError("NOAA weather dates must be unique and valid")
    return normalized


def join_demand_weather(demand: pd.DataFrame, weather: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Join daily taxi demand and weather by calendar date and report coverage."""
    joined = demand.merge(weather, on="date", how="left", validate="one_to_one", indicator=True)
    coverage = {
        "taxi_days": int(len(demand)),
        "weather_days": int(len(weather)),
        "joined_days": int((joined["_merge"] == "both").sum()),
        "weather_only_days": int((joined["_merge"] == "right_only").sum()),
        "taxi_only_days": int((joined["_merge"] == "left_only").sum()),
        "join_coverage_pct": float((joined["_merge"] == "both").mean() * 100.0),
    }
    joined = joined.drop(columns=["_merge"])
    return joined, coverage


def analyze_weather_relationship(joined: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute rainy/non-rainy demand summaries by weekday/weekend and correlations."""
    frame = joined.copy()
    frame["day_type"] = np.where(frame["date"].dt.dayofweek >= 5, "Weekend", "Weekday")
    missing = {column: int(frame[column].isna().sum()) for column in ["demand", "mean_temperature_c", "precipitation_mm", "rainy_day"]}
    analysis_frame = frame.dropna(subset=["demand", "mean_temperature_c", "precipitation_mm", "rainy_day"])
    grouped = (
        analysis_frame.groupby(["day_type", "rainy_day"], as_index=False)
        .agg(
            days=("date", "size"),
            average_demand=("demand", "mean"),
            median_demand=("demand", "median"),
            average_temperature_c=("mean_temperature_c", "mean"),
            average_precipitation_mm=("precipitation_mm", "mean"),
        )
        .sort_values(["day_type", "rainy_day"])
    )
    correlations = {
        "demand_temperature_pearson": float(analysis_frame["demand"].corr(analysis_frame["mean_temperature_c"])),
        "demand_precipitation_pearson": float(analysis_frame["demand"].corr(analysis_frame["precipitation_mm"])),
    }
    overall = (
        analysis_frame.groupby("rainy_day", as_index=False)
        .agg(days=("date", "size"), average_demand=("demand", "mean"), median_demand=("demand", "median"), average_temperature_c=("mean_temperature_c", "mean"), average_precipitation_mm=("precipitation_mm", "mean"))
    )
    report = {
        "missing_values": missing,
        "complete_analysis_days": int(len(analysis_frame)),
        "rainy_day_definition": "PRCP > 0 mm",
        "overall_rain_summary": overall.to_dict(orient="records"),
        "correlations": correlations,
        "descriptive_warning": "These are observational associations and do not establish causation; weekday/weekend composition and other factors may confound them.",
    }
    return grouped, report


def create_visualizations(joined: pd.DataFrame, grouped: pd.DataFrame) -> dict[str, str]:
    """Write exactly two useful offline Plotly figures."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    timeseries = make_subplots(specs=[[{"secondary_y": True}]])
    timeseries.add_trace(go.Scatter(x=joined["date"], y=joined["demand"], mode="lines", name="Daily taxi demand", line={"color": "#1f77b4"}), secondary_y=False)
    timeseries.add_trace(go.Bar(x=joined["date"], y=joined["precipitation_mm"], name="Precipitation (mm)", marker_color="#5dade2", opacity=0.45), secondary_y=True)
    timeseries.update_layout(title="Daily taxi demand and Central Park precipitation (2024)", template="plotly_white", barmode="overlay")
    timeseries.update_yaxes(title_text="Eligible pickup trips", secondary_y=False)
    timeseries.update_yaxes(title_text="Precipitation (mm)", secondary_y=True)
    path = FIGURE_DIR / "demand_weather_timeseries.json"
    timeseries.write_json(path)
    paths["demand_weather_timeseries"] = str(path)

    bars = go.Figure()
    order = ["Weekday", "Weekend"]
    for rainy, label, color in [(False, "Non-rainy", "#1f77b4"), (True, "Rainy", "#d62728")]:
        subset = grouped[grouped["rainy_day"] == rainy].set_index("day_type").reindex(order).reset_index()
        bars.add_trace(go.Bar(x=subset["day_type"], y=subset["average_demand"], name=label, marker_color=color, customdata=subset[["days", "average_temperature_c", "average_precipitation_mm"]], hovertemplate="%{x}<br>Average demand %{y:,.0f}<br>Days %{customdata[0]}<br>Mean temperature %{customdata[1]:.1f}°C<br>Mean precipitation %{customdata[2]:.1f} mm<extra>" + label + "</extra>"))
    bars.update_layout(title="Average taxi demand by rain status and day type", xaxis_title="Day type", yaxis_title="Average eligible pickup trips", barmode="group", template="plotly_white")
    path = FIGURE_DIR / "demand_by_rain_and_day_type.json"
    bars.write_json(path)
    paths["demand_by_rain_and_day_type"] = str(path)
    return paths


def run_sprint7(*, force_download: bool = False) -> dict[str, Any]:
    """Fetch/reuse NOAA weather, join Sprint 5 demand, analyze, and save artifacts."""
    started = time.perf_counter()
    started_at_utc = datetime.now(UTC).isoformat()
    start_budget = sprint2.assert_resource_budget(reserve_bytes=OUTPUT_RESERVE_BYTES, context="Sprint 7 startup")
    WEATHER_DIR.mkdir(parents=True, exist_ok=True)
    demand = load_taxi_demand()
    records, source_metadata = fetch_noaa_daily_summaries(force=force_download)
    weather = normalize_weather_records(records)
    joined, coverage = join_demand_weather(demand, weather)
    grouped, analysis = analyze_weather_relationship(joined)
    weather.to_csv(WEATHER_CSV_PATH, index=False)
    joined.to_csv(JOINED_PATH, index=False)
    grouped.to_csv(GROUP_SUMMARY_PATH, index=False)
    visualizations = create_visualizations(joined, grouped)
    report: dict[str, Any] = {
        "pipeline": "sprint7_weather",
        "source": source_metadata,
        "coverage": coverage,
        "weather_observation_count": int(len(weather)),
        "taxi_demand_total": int(demand["demand"].sum()),
        "weather_date_range": {"start": str(weather["date"].min().date()), "end": str(weather["date"].max().date())},
        "analysis": analysis,
        "visualizations": visualizations,
        "limitations": [
            "Central Park is one NYC station and may not represent every borough or neighborhood.",
            "Daily mean temperature is derived as the arithmetic mean of TMAX and TMIN because TAVG was not returned in this request.",
            "Rain is defined as PRCP greater than 0 mm; intensity, snow, wind, and within-day timing are not modeled.",
            "Associations are descriptive and do not establish causal weather effects on taxi demand.",
        ],
        "artifacts": {
            "weather_csv": str(WEATHER_CSV_PATH),
            "joined_csv": str(JOINED_PATH),
            "group_summary_csv": str(GROUP_SUMMARY_PATH),
            "raw_noaa_json": str(NOAA_RAW_PATH),
        },
        "resource_usage": {},
        "status": "PASS",
    }
    end_budget = sprint2.resource_budget_snapshot()
    report["resource_usage"] = {
        "wall_time_seconds": float(time.perf_counter() - started),
        "max_rss_mb_process": _max_rss_mb(),
        "start_resource_budget": start_budget,
        "end_resource_budget": end_budget,
        "duckdb_memory_limit": sprint2.MAX_DUCKDB_MEMORY,
        "duckdb_temp_directory_limit": sprint2.MAX_DUCKDB_TEMP_SIZE,
        "temporary_directory_bytes": int(sprint2.directory_size_bytes(sprint2.TEMP_DIR)),
    }
    _write_json(WEATHER_REPORT_PATH, report)
    _write_json(EXECUTION_REPORT_PATH, {"pipeline": "sprint7_weather", "started_at_utc": started_at_utc, "finished_at_utc": datetime.now(UTC).isoformat(), **report["resource_usage"], "artifacts": report["artifacts"]})
    return {"report": report, "joined": joined, "grouped": grouped}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the weather enrichment workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force-download", action="store_true", help="Refresh the NOAA response instead of using the local cache")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    summary = run_sprint7(force_download=args.force_download)
    report = summary["report"]
    print(f"Weather observations: {report['weather_observation_count']}")
    print(f"Join coverage: {report['coverage']['join_coverage_pct']:.1f}%")
    print(f"Weather report: {WEATHER_REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
