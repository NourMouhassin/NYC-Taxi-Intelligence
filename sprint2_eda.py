"""Bounded-memory Sprint 2 EDA, cleaning, and feature-engineering pipeline.

The module keeps the official monthly Parquet files immutable.  DuckDB scans
those files without concatenating the 41M-row dataset into one Pandas frame,
and writes one compressed, monthly feature partition that retains the raw
columns plus derived features and analysis-specific quality flags.

This sprint intentionally stops before the final analytical questions,
machine learning, forecasting, spatial clustering, weather enrichment, and
dashboard work.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import resource
import shutil
import time
import uuid
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import duckdb
import geopandas as gpd
os.environ.setdefault("MPLCONFIGDIR", str(Path("/private/tmp/nyc-taxi-matplotlib-cache")))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import seaborn as sns

from download_data import (
    DOCS_DIR,
    PROJECT_ROOT,
    RAW_DIR,
    RESULTS_DIR,
    sha256_file,
)


LOGGER = logging.getLogger("nyc_taxi_sprint2")

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FEATURE_DIR = PROCESSED_DIR / "yellow_features"
TEMP_DIR = PROCESSED_DIR / ".duckdb_tmp"
EDA_DIR = RESULTS_DIR / "eda"
FEATURE_STORE_MANIFEST = RESULTS_DIR / "feature_store_manifest.json"
PROCESSED_DATASET_MANIFEST = RESULTS_DIR / "processed_dataset_manifest.json"
EXECUTION_REPORT = RESULTS_DIR / "sprint2_execution_report.json"
VIEW_DATABASE = PROCESSED_DIR / "analysis_views.duckdb"

YEAR = 2024
SAMPLE_SIZE = 250_000
SAMPLE_SEED = 2024
MILES_TO_KM = 1.60934
MAX_REASONABLE_DISTANCE_MILES = 100.0
MAX_REASONABLE_DURATION_MINUTES = 180.0
MAX_REASONABLE_SPEED_KMH = 120.0
MAX_PROJECT_DISK_BYTES = 15 * 1024**3
MAX_DUCKDB_MEMORY = "3GB"
MAX_DUCKDB_TEMP_BYTES = 5 * 1024**3
MAX_DUCKDB_TEMP_SIZE = "5GB"

RAW_COLUMNS = [
    "VendorID",
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "passenger_count",
    "trip_distance",
    "RatecodeID",
    "store_and_fwd_flag",
    "PULocationID",
    "DOLocationID",
    "payment_type",
    "fare_amount",
    "extra",
    "mta_tax",
    "tip_amount",
    "tolls_amount",
    "improvement_surcharge",
    "total_amount",
    "congestion_surcharge",
    "Airport_fee",
]

NUMERICAL_COLUMNS = [
    "passenger_count",
    "trip_distance",
    "RatecodeID",
    "PULocationID",
    "DOLocationID",
    "payment_type",
    "fare_amount",
    "extra",
    "mta_tax",
    "tip_amount",
    "tolls_amount",
    "improvement_surcharge",
    "total_amount",
    "congestion_surcharge",
    "Airport_fee",
    "trip_duration_minutes",
    "trip_distance_km",
    "average_speed_kmh",
    "fare_per_mile",
    "tip_percentage",
]

CATEGORICAL_COLUMNS = [
    "VendorID",
    "RatecodeID",
    "store_and_fwd_flag",
    "PULocationID",
    "DOLocationID",
    "payment_type",
    "pickup_borough",
    "dropoff_borough",
]

ESSENTIAL_COLUMNS = [
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "PULocationID",
    "DOLocationID",
    "trip_distance",
    "fare_amount",
    "total_amount",
]

CLEANING_RULES = [
    {
        "flag": "pickup_outside_2024",
        "rule_name": "pickup_outside_2024",
        "description": "Pickup timestamp is missing or outside the nominal 2024 calendar year.",
        "justification": "Exclude from calendar-year demand analyses; preserve for raw audit and source investigation.",
        "applicable_analysis": "year-bounded demand, revenue, fare prediction, and temporal plots",
    },
    {
        "flag": "missing_essential_fields",
        "rule_name": "missing_essential_fields",
        "description": "At least one essential timestamp, location, distance, fare, or total field is missing.",
        "justification": "Exclude only from analyses that require the missing field; do not globally delete the row.",
        "applicable_analysis": "analysis-specific; especially fare and spatial joins",
    },
    {
        "flag": "dropoff_before_pickup",
        "rule_name": "dropoff_before_pickup",
        "description": "Dropoff timestamp precedes pickup timestamp.",
        "justification": "Exclude from duration and fare-prediction eligibility because duration is not physically valid.",
        "applicable_analysis": "duration and fare prediction",
    },
    {
        "flag": "nonpositive_distance",
        "rule_name": "nonpositive_distance",
        "description": "Trip distance is zero or negative.",
        "justification": "Flag rather than globally remove; zero distance can represent a legitimate pickup or an aborted trip.",
        "applicable_analysis": "distance-based speed and fare prediction eligibility",
    },
    {
        "flag": "nonpositive_duration",
        "rule_name": "nonpositive_duration",
        "description": "Calculated trip duration is zero or negative.",
        "justification": "Exclude from duration and speed metrics while preserving the original row.",
        "applicable_analysis": "duration, speed, and fare prediction eligibility",
    },
    {
        "flag": "negative_fare",
        "rule_name": "negative_fare",
        "description": "Fare amount is negative.",
        "justification": "Treat as a refund, reversal, or correction candidate; retain for revenue-quality analysis rather than silently deleting it.",
        "applicable_analysis": "refund/reversal and revenue-quality analysis",
    },
    {
        "flag": "implausible_distance",
        "rule_name": "implausible_distance",
        "description": f"Trip distance exceeds {MAX_REASONABLE_DISTANCE_MILES:g} miles.",
        "justification": "Use as a conservative analysis flag for NYC taxi trips; threshold is not a claim that every long trip is invalid.",
        "applicable_analysis": "distance, speed, and fare prediction eligibility",
    },
    {
        "flag": "implausible_duration",
        "rule_name": "implausible_duration",
        "description": f"Positive trip duration exceeds {MAX_REASONABLE_DURATION_MINUTES:g} minutes.",
        "justification": "Use as a conservative outlier flag for trip-level modeling; retain the row for audit.",
        "applicable_analysis": "duration and fare prediction eligibility",
    },
    {
        "flag": "implausible_speed",
        "rule_name": "implausible_speed",
        "description": f"Calculated average speed exceeds {MAX_REASONABLE_SPEED_KMH:g} km/h or is negative.",
        "justification": "Exclude from speed-sensitive modeling while keeping the valid source fields available.",
        "applicable_analysis": "speed and fare prediction eligibility",
    },
    {
        "flag": "invalid_passenger_count",
        "rule_name": "invalid_passenger_count",
        "description": "Non-null passenger count is zero, negative, or greater than eight.",
        "justification": "Flag implausible reported values; missing passenger counts are reported separately and are not treated as invalid.",
        "applicable_analysis": "passenger distributions and models using passenger count",
    },
    {
        "flag": "unknown_pickup_zone",
        "rule_name": "unknown_pickup_zone",
        "description": "Pickup LocationID is not present in the official lookup table.",
        "justification": "Exclude from borough and lookup-based spatial analysis only.",
        "applicable_analysis": "borough volumes and spatial views",
    },
    {
        "flag": "unknown_dropoff_zone",
        "rule_name": "unknown_dropoff_zone",
        "description": "Dropoff LocationID is not present in the official lookup table.",
        "justification": "Exclude from borough and lookup-based spatial analysis only.",
        "applicable_analysis": "borough volumes and spatial views",
    },
]

LEAKAGE_COLUMNS = {
    "trip_duration_minutes",
    "trip_distance_km",
    "average_speed_kmh",
    "fare_per_mile",
    "tip_amount",
    "tip_percentage",
    "total_amount",
}

FAR_PREDICTION_INPUT_COLUMNS = [
    "VendorID",
    "pickup_date",
    "pickup_hour",
    "pickup_weekday",
    "pickup_month",
    "is_weekend",
    "PULocationID",
    "DOLocationID",
    "pickup_borough",
    "dropoff_borough",
    "passenger_count",
]


def _json_default(value: Any) -> Any:
    """Convert common NumPy/Pandas/date values to JSON-safe values."""
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if pd.isna(value):
        return None
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp for reproducible reports."""
    return datetime.now(UTC)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write a JSON report to *path*; input is a mapping and output is a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n", encoding="utf-8")


def _sql_identifier(name: str) -> str:
    """Quote a DuckDB identifier and return the SQL-safe string."""
    return '"' + name.replace('"', '""') + '"'


def _sql_string(value: str) -> str:
    """Quote a SQL string literal and escape embedded apostrophes."""
    return "'" + value.replace("'", "''") + "'"


def _raw_trip_paths(raw_dir: Path = RAW_DIR) -> list[Path]:
    """Validate the twelve monthly raw inputs and return their paths."""
    paths = sorted(raw_dir.glob(f"yellow_tripdata_{YEAR}-*.parquet"))
    expected = [raw_dir / f"yellow_tripdata_{YEAR}-{month:02d}.parquet" for month in range(1, 13)]
    if paths != expected:
        missing = [str(path) for path in expected if not path.exists()]
        raise FileNotFoundError(f"Expected twelve monthly raw files; missing: {missing}")
    return paths


def _read_parquet_relation(paths: Sequence[Path]) -> str:
    """Build a DuckDB ``read_parquet`` relation expression for input paths."""
    values = ", ".join(_sql_string(str(path.resolve())) for path in paths)
    return f"read_parquet([{values}], union_by_name=false)"


def configure_connection(connection: duckdb.DuckDBPyConnection, temp_dir: Path = TEMP_DIR) -> None:
    """Configure conservative DuckDB resource usage and spill-to-disk."""
    temp_dir.mkdir(parents=True, exist_ok=True)
    connection.execute("SET threads=2")
    connection.execute(f"SET memory_limit={_sql_string(MAX_DUCKDB_MEMORY)}")
    connection.execute(f"SET max_temp_directory_size={_sql_string(MAX_DUCKDB_TEMP_SIZE)}")
    connection.execute(f"SET temp_directory={_sql_string(str(temp_dir.resolve()))}")
    connection.execute("SET preserve_insertion_order=false")


def connect_duckdb(
    database: str = ":memory:",
    *,
    temp_dir: Path = TEMP_DIR,
) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB connection, configure resource limits, and return it."""
    connection = duckdb.connect(database)
    configure_connection(connection, temp_dir=temp_dir)
    return connection


def directory_size_bytes(path: Path) -> int:
    """Return the logical size of all files below a project directory."""
    total = 0
    if not path.exists():
        return 0
    for root, _, filenames in os.walk(path):
        for filename in filenames:
            file_path = Path(root) / filename
            try:
                total += file_path.stat().st_size
            except OSError:
                continue
    return total


def resource_budget_snapshot(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Capture project usage and filesystem headroom for the resource contract."""
    usage = directory_size_bytes(project_root)
    filesystem = shutil.disk_usage(project_root)
    return {
        "project_disk_usage_bytes": usage,
        "project_disk_usage_gib": usage / 1024**3,
        "project_disk_budget_bytes": MAX_PROJECT_DISK_BYTES,
        "project_disk_budget_gib": MAX_PROJECT_DISK_BYTES / 1024**3,
        "filesystem_free_bytes": filesystem.free,
        "filesystem_free_gib": filesystem.free / 1024**3,
        "duckdb_memory_limit": MAX_DUCKDB_MEMORY,
        "duckdb_temp_directory_limit_bytes": MAX_DUCKDB_TEMP_BYTES,
        "duckdb_temp_directory_limit": MAX_DUCKDB_TEMP_SIZE,
    }


def assert_resource_budget(
    *,
    reserve_bytes: int = 0,
    project_root: Path = PROJECT_ROOT,
    context: str = "pipeline",
) -> dict[str, Any]:
    """Stop before a write if the project or filesystem budget is unsafe."""
    snapshot = resource_budget_snapshot(project_root)
    projected = snapshot["project_disk_usage_bytes"] + reserve_bytes
    if projected > MAX_PROJECT_DISK_BYTES:
        raise RuntimeError(
            f"Resource budget exceeded before {context}: current project usage "
            f"{snapshot['project_disk_usage_gib']:.3f} GiB plus reserved "
            f"{reserve_bytes / 1024**3:.3f} GiB would exceed the 15 GiB project limit."
        )
    if reserve_bytes > snapshot["filesystem_free_bytes"]:
        raise RuntimeError(
            f"Insufficient filesystem headroom before {context}: reserved "
            f"{reserve_bytes / 1024**3:.3f} GiB exceeds available "
            f"{snapshot['filesystem_free_gib']:.3f} GiB."
        )
    return snapshot


def cleanup_pipeline_temporary_files(temp_dir: Path) -> dict[str, Any]:
    """Remove only temporary files created by this pipeline after success."""
    removed_bytes = 0
    removed_paths: list[str] = []
    if temp_dir.exists():
        for child in sorted(temp_dir.rglob("*"), reverse=True):
            if child.is_file() or child.is_symlink():
                try:
                    removed_bytes += child.stat().st_size
                except OSError:
                    pass
                child.unlink(missing_ok=True)
                removed_paths.append(str(child))
        for child in sorted(temp_dir.rglob("*"), reverse=True):
            if child.is_dir():
                try:
                    child.rmdir()
                except OSError:
                    pass
        try:
            temp_dir.rmdir()
        except OSError:
            pass
    return {
        "temporary_directory": str(temp_dir),
        "removed_paths": removed_paths,
        "removed_bytes": removed_bytes,
        "removed_gib": removed_bytes / 1024**3,
    }


def is_valid_pickup_2024(value: Any) -> bool:
    """Return whether a timestamp belongs to the nominal 2024 calendar year."""
    timestamp = pd.to_datetime(value, errors="coerce")
    return bool(pd.notna(timestamp) and timestamp >= pd.Timestamp("2024-01-01") and timestamp < pd.Timestamp("2025-01-01"))


def duration_minutes(pickup: Any, dropoff: Any) -> float:
    """Calculate duration in minutes, returning NaN for missing timestamps."""
    pickup_ts = pd.to_datetime(pickup, errors="coerce")
    dropoff_ts = pd.to_datetime(dropoff, errors="coerce")
    if pd.isna(pickup_ts) or pd.isna(dropoff_ts):
        return float("nan")
    return float((dropoff_ts - pickup_ts).total_seconds() / 60.0)


def miles_to_km(miles: Any) -> float:
    """Convert miles to kilometres while preserving missing values."""
    if pd.isna(miles):
        return float("nan")
    return float(miles) * MILES_TO_KM


def safe_divide(numerator: Any, denominator: Any) -> float:
    """Divide without emitting an infinity for missing or zero denominators."""
    if pd.isna(numerator) or pd.isna(denominator) or float(denominator) == 0:
        return float("nan")
    return float(numerator) / float(denominator)


def average_speed_kmh(distance_km: Any, duration_min: Any) -> float:
    """Calculate average speed in km/h only for positive durations."""
    if pd.isna(distance_km) or pd.isna(duration_min) or float(duration_min) <= 0:
        return float("nan")
    return safe_divide(float(distance_km) * 60.0, duration_min)


def derive_analysis_flags(
    row: Mapping[str, Any],
    *,
    known_zone_ids: Iterable[int],
    spatial_zone_ids: Iterable[int],
) -> dict[str, bool]:
    """Derive the row-level anomaly and eligibility flags used by the pipeline.

    This small pure-Python contract is intentionally used by offline tests;
    the production pipeline applies the equivalent expressions in DuckDB.
    """
    known = set(int(value) for value in known_zone_ids)
    spatial = set(int(value) for value in spatial_zone_ids)
    pickup = pd.to_datetime(row.get("tpep_pickup_datetime"), errors="coerce")
    dropoff = pd.to_datetime(row.get("tpep_dropoff_datetime"), errors="coerce")
    distance = row.get("trip_distance")
    fare = row.get("fare_amount")
    total = row.get("total_amount")
    passenger = row.get("passenger_count")
    pu_zone = row.get("PULocationID")
    do_zone = row.get("DOLocationID")
    duration = duration_minutes(pickup, dropoff)
    distance_km = miles_to_km(distance)
    speed = average_speed_kmh(distance_km, duration)
    pickup_outside = not is_valid_pickup_2024(pickup)
    dropoff_before = bool(pd.notna(pickup) and pd.notna(dropoff) and dropoff < pickup)
    missing_essential = any(pd.isna(row.get(column)) for column in ESSENTIAL_COLUMNS)
    nonpositive_distance = bool(pd.notna(distance) and float(distance) <= 0)
    nonpositive_duration = bool(pd.notna(duration) and duration <= 0)
    negative_fare = bool(pd.notna(fare) and float(fare) < 0)
    zero_fare = bool(pd.notna(fare) and float(fare) == 0)
    invalid_passenger = bool(pd.notna(passenger) and (float(passenger) <= 0 or float(passenger) > 8))
    unknown_pu = bool(pd.notna(pu_zone) and int(pu_zone) not in known)
    unknown_do = bool(pd.notna(do_zone) and int(do_zone) not in known)
    flags = {
        "pickup_outside_2024": pickup_outside,
        "missing_essential_fields": missing_essential,
        "dropoff_before_pickup": dropoff_before,
        "nonpositive_distance": nonpositive_distance,
        "nonpositive_duration": nonpositive_duration,
        "negative_fare": negative_fare,
        "zero_fare": zero_fare,
        "implausible_distance": bool(pd.notna(distance) and float(distance) > MAX_REASONABLE_DISTANCE_MILES),
        "implausible_duration": bool(pd.notna(duration) and float(duration) > MAX_REASONABLE_DURATION_MINUTES),
        "implausible_speed": bool(pd.notna(speed) and (speed < 0 or speed > MAX_REASONABLE_SPEED_KMH)),
        "invalid_passenger_count": invalid_passenger,
        "missing_passenger_count": bool(pd.isna(passenger)),
        "unknown_pickup_zone": unknown_pu,
        "unknown_dropoff_zone": unknown_do,
        "pickup_spatial_covered": bool(pd.notna(pu_zone) and int(pu_zone) in spatial),
        "dropoff_spatial_covered": bool(pd.notna(do_zone) and int(do_zone) in spatial),
        "is_refund_or_reversal": bool(negative_fare or (pd.notna(total) and float(total) < 0)),
    }
    flags["valid_pickup_2024"] = not pickup_outside
    flags["demand_eligible"] = bool(flags["valid_pickup_2024"] and pd.notna(pu_zone) and not unknown_pu)
    flags["revenue_eligible"] = bool(flags["valid_pickup_2024"] and pd.notna(fare) and pd.notna(total))
    flags["spatial_eligible"] = bool(
        flags["valid_pickup_2024"] and flags["pickup_spatial_covered"] and flags["dropoff_spatial_covered"]
    )
    flags["fare_prediction_eligible"] = bool(
        flags["valid_pickup_2024"]
        and not dropoff_before
        and pd.notna(distance)
        and float(distance) > 0
        and pd.notna(duration)
        and duration > 0
        and pd.notna(fare)
        and float(fare) >= 0
        and pd.notna(speed)
        and float(distance) <= MAX_REASONABLE_DISTANCE_MILES
        and duration <= MAX_REASONABLE_DURATION_MINUTES
        and speed <= MAX_REASONABLE_SPEED_KMH
    )
    return flags


def join_zone_lookup(frame: pd.DataFrame, lookup: pd.DataFrame) -> pd.DataFrame:
    """Join pickup and dropoff borough labels in a bounded Pandas fixture frame."""
    required = {"LocationID", "Borough", "Zone", "service_zone"}
    missing = required.difference(lookup.columns)
    if missing:
        raise ValueError(f"Lookup is missing columns: {sorted(missing)}")
    result = frame.copy()
    for prefix, column in (("pickup", "PULocationID"), ("dropoff", "DOLocationID")):
        labels = lookup[["LocationID", "Borough", "Zone", "service_zone"]].rename(
            columns={
                "LocationID": column,
                "Borough": f"{prefix}_borough",
                "Zone": f"{prefix}_zone",
                "service_zone": f"{prefix}_service_zone",
            }
        )
        result = result.merge(labels, on=column, how="left", validate="many_to_one")
    return result


def fare_prediction_feature_columns() -> list[str]:
    """Return the default pre-trip feature set with post-trip leakage excluded."""
    return list(FAR_PREDICTION_INPUT_COLUMNS)


def build_cleaning_audit(
    total_records: int,
    independent_counts: Mapping[str, int],
    sequential_remaining: Mapping[str, int],
) -> pd.DataFrame:
    """Build the documented audit table from independent and sequential counts."""
    records: list[dict[str, Any]] = []
    for rule in CLEANING_RULES:
        affected = int(independent_counts.get(rule["flag"], 0))
        remaining = int(sequential_remaining.get(rule["flag"], total_records))
        records.append(
            {
                "rule_name": rule["rule_name"],
                "description": rule["description"],
                "affected_records_independent": affected,
                "affected_percentage_independent": (affected / total_records * 100.0) if total_records else 0.0,
                "records_remaining_after_sequential_rule": remaining,
                "justification": rule["justification"],
                "applicable_analysis": rule["applicable_analysis"],
                "raw_rows_preserved": True,
            }
        )
    return pd.DataFrame(records)


def _source_fingerprints(paths: Sequence[Path]) -> dict[str, str]:
    """Read acquisition checksums where available, avoiding a second full hash."""
    manifest_path = RESULTS_DIR / "data_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        records = manifest.get("monthly_trip_records", [])
        by_name = {record.get("filename"): record.get("sha256") for record in records}
        if all(path.name in by_name and by_name[path.name] for path in paths):
            return {path.name: str(by_name[path.name]) for path in paths}
    except (OSError, json.JSONDecodeError, TypeError):
        pass
    return {path.name: sha256_file(path) for path in paths}


def _spatial_location_ids(raw_dir: Path = RAW_DIR) -> set[int]:
    """Read valid spatial IDs from the official extracted shapefile."""
    candidates = sorted((raw_dir / "taxi_zones").rglob("*.shp"))
    if not candidates:
        raise FileNotFoundError("No extracted official taxi-zone shapefile was found")
    geometry = gpd.read_file(candidates[0])
    if "LocationID" not in geometry.columns:
        raise ValueError("Official geometry does not contain LocationID")
    geometry = geometry[geometry.geometry.notna() & geometry.geometry.is_valid]
    return {int(value) for value in geometry["LocationID"].dropna().unique()}


def _register_reference_tables(connection: duckdb.DuckDBPyConnection, raw_dir: Path = RAW_DIR) -> tuple[set[int], set[int]]:
    """Register lookup and valid-geometry tables; return both ID sets."""
    lookup_path = raw_dir / "taxi_zone_lookup.csv"
    lookup = pd.read_csv(lookup_path)
    required = {"LocationID", "Borough", "Zone", "service_zone"}
    if not required.issubset(lookup.columns):
        raise ValueError(f"Lookup table is missing columns: {sorted(required.difference(lookup.columns))}")
    lookup["LocationID"] = pd.to_numeric(lookup["LocationID"], errors="raise").astype("int64")
    spatial_ids = _spatial_location_ids(raw_dir)
    spatial_frame = pd.DataFrame({"LocationID": sorted(spatial_ids)}).astype({"LocationID": "int64"})
    connection.register("taxi_zone_lookup", lookup)
    connection.register("spatial_location_ids", spatial_frame)
    return set(int(value) for value in lookup["LocationID"]), spatial_ids


def _feature_query(path: Path, source_month: int) -> str:
    """Return the SQL that creates one month of engineered feature columns."""
    raw = f"read_parquet({_sql_string(str(path.resolve()))}, union_by_name=false)"
    return f"""
        WITH joined AS (
            SELECT
                t.*,
                {source_month}::INTEGER AS source_month,
                pu."Borough" AS pickup_borough,
                pu."Zone" AS pickup_zone,
                pu.service_zone AS pickup_service_zone,
                dropoff_lookup."Borough" AS dropoff_borough,
                dropoff_lookup."Zone" AS dropoff_zone,
                dropoff_lookup.service_zone AS dropoff_service_zone,
                psi."LocationID" IS NOT NULL AS pickup_spatial_covered,
                dsi."LocationID" IS NOT NULL AS dropoff_spatial_covered
            FROM {raw} AS t
            LEFT JOIN taxi_zone_lookup AS pu ON t."PULocationID" = pu."LocationID"
            LEFT JOIN taxi_zone_lookup AS dropoff_lookup ON t."DOLocationID" = dropoff_lookup."LocationID"
            LEFT JOIN spatial_location_ids AS psi ON t."PULocationID" = psi."LocationID"
            LEFT JOIN spatial_location_ids AS dsi ON t."DOLocationID" = dsi."LocationID"
        ),
        metrics AS (
            SELECT
                joined.*,
                CAST(tpep_pickup_datetime AS DATE) AS pickup_date,
                CAST(EXTRACT(HOUR FROM tpep_pickup_datetime) AS INTEGER) AS pickup_hour,
                CAST(EXTRACT(ISODOW FROM tpep_pickup_datetime) AS INTEGER) AS pickup_weekday,
                CAST(EXTRACT(MONTH FROM tpep_pickup_datetime) AS INTEGER) AS pickup_month,
                CAST(EXTRACT(ISODOW FROM tpep_pickup_datetime) IN (6, 7) AS BOOLEAN) AS is_weekend,
                date_diff('second', tpep_pickup_datetime, tpep_dropoff_datetime) / 60.0 AS trip_duration_minutes,
                trip_distance * {MILES_TO_KM} AS trip_distance_km
            FROM joined
        ),
        rates AS (
            SELECT
                metrics.*,
                CASE
                    WHEN trip_duration_minutes > 0 THEN trip_distance_km / (trip_duration_minutes / 60.0)
                    ELSE NULL
                END AS average_speed_kmh,
                CASE WHEN trip_distance > 0 THEN fare_amount / trip_distance ELSE NULL END AS fare_per_mile,
                CASE WHEN fare_amount > 0 THEN tip_amount / fare_amount * 100.0 ELSE NULL END AS tip_percentage
            FROM metrics
        ),
        flags AS (
            SELECT
                rates.*,
                (
                    tpep_pickup_datetime IS NULL
                    OR tpep_pickup_datetime < TIMESTAMP '2024-01-01'
                    OR tpep_pickup_datetime >= TIMESTAMP '2025-01-01'
                ) AS pickup_outside_2024,
                (
                    tpep_pickup_datetime IS NULL
                    OR tpep_dropoff_datetime IS NULL
                    OR "PULocationID" IS NULL
                    OR "DOLocationID" IS NULL
                    OR trip_distance IS NULL
                    OR fare_amount IS NULL
                    OR total_amount IS NULL
                ) AS missing_essential_fields,
                (
                    tpep_pickup_datetime IS NOT NULL
                    AND tpep_dropoff_datetime IS NOT NULL
                    AND tpep_dropoff_datetime < tpep_pickup_datetime
                ) AS dropoff_before_pickup,
                (trip_distance IS NOT NULL AND trip_distance <= 0) AS nonpositive_distance,
                (trip_duration_minutes IS NOT NULL AND trip_duration_minutes <= 0) AS nonpositive_duration,
                (fare_amount IS NOT NULL AND fare_amount < 0) AS negative_fare,
                (fare_amount IS NOT NULL AND fare_amount = 0) AS zero_fare,
                (trip_distance IS NOT NULL AND trip_distance > {MAX_REASONABLE_DISTANCE_MILES}) AS implausible_distance,
                (trip_duration_minutes IS NOT NULL AND trip_duration_minutes > {MAX_REASONABLE_DURATION_MINUTES}) AS implausible_duration,
                (
                    average_speed_kmh IS NOT NULL
                    AND (average_speed_kmh < 0 OR average_speed_kmh > {MAX_REASONABLE_SPEED_KMH})
                ) AS implausible_speed,
                (
                    passenger_count IS NOT NULL
                    AND (passenger_count <= 0 OR passenger_count > 8)
                ) AS invalid_passenger_count,
                (passenger_count IS NULL) AS missing_passenger_count,
                ("PULocationID" IS NOT NULL AND pickup_zone IS NULL) AS unknown_pickup_zone,
                ("DOLocationID" IS NOT NULL AND dropoff_zone IS NULL) AS unknown_dropoff_zone,
                (fare_amount IS NOT NULL AND fare_amount < 0) OR (total_amount IS NOT NULL AND total_amount < 0) AS is_refund_or_reversal,
                (store_and_fwd_flag IS NOT NULL AND store_and_fwd_flag NOT IN ('Y', 'N')) AS inconsistent_store_and_fwd_flag,
                (payment_type IS NOT NULL AND payment_type NOT BETWEEN 1 AND 6) AS inconsistent_payment_type,
                (VendorID IS NOT NULL AND VendorID NOT IN (1, 2, 6, 7)) AS inconsistent_vendor_id,
                (RatecodeID IS NOT NULL AND RatecodeID NOT IN (1, 2, 3, 4, 5, 6, 99)) AS inconsistent_ratecode
            FROM rates
        )
        SELECT
            flags.*,
            NOT pickup_outside_2024 AS valid_pickup_2024,
            (
                NOT pickup_outside_2024
                AND "PULocationID" IS NOT NULL
                AND NOT unknown_pickup_zone
            ) AS demand_eligible,
            (
                NOT pickup_outside_2024
                AND fare_amount IS NOT NULL
                AND total_amount IS NOT NULL
            ) AS revenue_eligible,
            (
                NOT pickup_outside_2024
                AND pickup_spatial_covered
                AND dropoff_spatial_covered
            ) AS spatial_eligible,
            (
                NOT pickup_outside_2024
                AND NOT dropoff_before_pickup
                AND trip_distance IS NOT NULL
                AND trip_distance > 0
                AND trip_duration_minutes IS NOT NULL
                AND trip_duration_minutes > 0
                AND fare_amount IS NOT NULL
                AND fare_amount >= 0
                AND average_speed_kmh IS NOT NULL
                AND trip_distance <= {MAX_REASONABLE_DISTANCE_MILES}
                AND trip_duration_minutes <= {MAX_REASONABLE_DURATION_MINUTES}
                AND average_speed_kmh <= {MAX_REASONABLE_SPEED_KMH}
            ) AS fare_prediction_eligible
        FROM flags
    """


def _feature_cache_valid(paths: Sequence[Path], source_fingerprints: Mapping[str, str]) -> bool:
    """Check whether cached feature partitions match the raw-file fingerprints."""
    if not FEATURE_STORE_MANIFEST.exists() or any(not path.exists() for path in paths):
        return False
    try:
        manifest = json.loads(FEATURE_STORE_MANIFEST.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return manifest.get("source_sha256") == dict(source_fingerprints) and manifest.get("feature_schema_version") == 2


def create_feature_store(
    connection: duckdb.DuckDBPyConnection,
    *,
    raw_paths: Sequence[Path] | None = None,
    force: bool = False,
) -> tuple[list[Path], dict[str, Any]]:
    """Create or reuse one compressed monthly feature partition per raw file."""
    raw_paths = list(raw_paths or _raw_trip_paths())
    output_paths = [FEATURE_DIR / f"yellow_tripdata_{YEAR}-{month:02d}_features.parquet" for month in range(1, 13)]
    fingerprints = _source_fingerprints(raw_paths)
    if not force and _feature_cache_valid(output_paths, fingerprints):
        manifest = json.loads(FEATURE_STORE_MANIFEST.read_text(encoding="utf-8"))
        return output_paths, manifest

    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for month, (raw_path, output_path) in enumerate(zip(raw_paths, output_paths), start=1):
        # Reserve a conservative upper bound for the compressed output and
        # the configured DuckDB spill cap before starting each write.
        assert_resource_budget(
            reserve_bytes=raw_path.stat().st_size * 3 + MAX_DUCKDB_TEMP_BYTES,
            context=f"feature partition {month:02d}",
        )
        temp_path = output_path.with_suffix(output_path.suffix + ".part")
        temp_path.unlink(missing_ok=True)
        LOGGER.info("Creating feature partition for month %02d", month)
        query = _feature_query(raw_path, month)
        copy_sql = (
            f"COPY ({query}) TO {_sql_string(str(temp_path.resolve()))} "
            "(FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)"
        )
        connection.execute(copy_sql)
        os.replace(temp_path, output_path)
        assert_resource_budget(context=f"feature partition {month:02d} completion")
        parquet_file = pq.ParquetFile(output_path)
        records.append(
            {
                "month": month,
                "source_filename": raw_path.name,
                "output_filename": output_path.name,
                "row_count": int(parquet_file.metadata.num_rows),
                "size_bytes": output_path.stat().st_size,
                "source_sha256": fingerprints[raw_path.name],
                "compression": "ZSTD",
                "row_group_count": int(parquet_file.metadata.num_row_groups),
            }
        )
    manifest = {
        "feature_schema_version": 2,
        "created_at_utc": _utc_now().isoformat(),
        "source_sha256": fingerprints,
        "feature_files": records,
        "raw_columns_preserved": RAW_COLUMNS,
        "analysis_flags": [rule["flag"] for rule in CLEANING_RULES]
        + [
            "zero_fare",
            "missing_passenger_count",
            "pickup_spatial_covered",
            "dropoff_spatial_covered",
            "is_refund_or_reversal",
            "valid_pickup_2024",
            "demand_eligible",
            "revenue_eligible",
            "spatial_eligible",
            "fare_prediction_eligible",
        ],
        "thresholds": {
            "max_reasonable_distance_miles": MAX_REASONABLE_DISTANCE_MILES,
            "max_reasonable_duration_minutes": MAX_REASONABLE_DURATION_MINUTES,
            "max_reasonable_speed_kmh": MAX_REASONABLE_SPEED_KMH,
        },
    }
    _write_json(FEATURE_STORE_MANIFEST, manifest)
    return output_paths, manifest


def _create_views(connection: duckdb.DuckDBPyConnection, feature_paths: Sequence[Path]) -> None:
    """Create bounded DuckDB analysis views over cached feature partitions."""
    relation = _read_parquet_relation(feature_paths)
    connection.execute(f"CREATE OR REPLACE TEMP VIEW all_trips AS SELECT * FROM {relation}")
    connection.execute(
        """
        CREATE OR REPLACE TEMP VIEW demand_trips AS
        SELECT pickup_date, pickup_hour, pickup_weekday, pickup_month, is_weekend,
               PULocationID, pickup_borough, demand_eligible
        FROM all_trips
        WHERE demand_eligible
        """
    )
    connection.execute(
        """
        CREATE OR REPLACE TEMP VIEW revenue_trips AS
        SELECT pickup_date, pickup_hour, pickup_weekday, pickup_month,
               PULocationID, DOLocationID, pickup_borough, dropoff_borough,
               fare_amount, tip_amount, total_amount, is_refund_or_reversal,
               revenue_eligible
        FROM all_trips
        WHERE revenue_eligible
        """
    )
    model_columns = ", ".join(_sql_identifier(column) for column in FAR_PREDICTION_INPUT_COLUMNS)
    connection.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW fare_prediction_trips AS
        SELECT {model_columns}, fare_amount AS target_fare_amount, fare_prediction_eligible
        FROM all_trips
        WHERE fare_prediction_eligible
        """
    )
    connection.execute(
        """
        CREATE OR REPLACE TEMP VIEW spatial_trips AS
        SELECT pickup_date, pickup_hour, pickup_weekday, PULocationID, DOLocationID,
               pickup_borough, dropoff_borough, trip_distance_km, spatial_eligible
        FROM all_trips
        WHERE spatial_eligible
        """
    )


def _persist_analysis_views(feature_paths: Sequence[Path], *, temp_dir: Path = TEMP_DIR) -> None:
    """Persist reusable analysis views in the local DuckDB database."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    relation = _read_parquet_relation(feature_paths)
    database = connect_duckdb(str(VIEW_DATABASE), temp_dir=temp_dir / "views")
    try:
        database.execute(f"CREATE OR REPLACE VIEW all_trips AS SELECT * FROM {relation}")
        database.execute(
            """
            CREATE OR REPLACE VIEW demand_trips AS
            SELECT pickup_date, pickup_hour, pickup_weekday, pickup_month, is_weekend,
                   PULocationID, pickup_borough, demand_eligible
            FROM all_trips WHERE demand_eligible
            """
        )
        database.execute(
            """
            CREATE OR REPLACE VIEW revenue_trips AS
            SELECT pickup_date, pickup_hour, pickup_weekday, pickup_month,
                   PULocationID, DOLocationID, pickup_borough, dropoff_borough,
                   fare_amount, tip_amount, total_amount, is_refund_or_reversal,
                   revenue_eligible
            FROM all_trips WHERE revenue_eligible
            """
        )
        model_columns = ", ".join(_sql_identifier(column) for column in FAR_PREDICTION_INPUT_COLUMNS)
        database.execute(
            f"""
            CREATE OR REPLACE VIEW fare_prediction_trips AS
            SELECT {model_columns}, fare_amount AS target_fare_amount, fare_prediction_eligible
            FROM all_trips WHERE fare_prediction_eligible
            """
        )
        database.execute(
            """
            CREATE OR REPLACE VIEW spatial_trips AS
            SELECT pickup_date, pickup_hour, pickup_weekday, PULocationID, DOLocationID,
                   pickup_borough, dropoff_borough, trip_distance_km, spatial_eligible
            FROM all_trips WHERE spatial_eligible
            """
        )
    finally:
        database.close()


def _column_profile(connection: duckdb.DuckDBPyConnection, total_rows: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Profile raw columns and missingness; return two compact DataFrames."""
    exact_distinct = set(CATEGORICAL_COLUMNS)
    expressions: list[str] = []
    for column in RAW_COLUMNS:
        identifier = _sql_identifier(column)
        alias = column.replace("\"", "")
        expressions.extend(
            [
                f"COUNT({identifier}) AS {_sql_identifier('nonnull__' + alias)}",
                f"MIN({identifier}) AS {_sql_identifier('min__' + alias)}",
                f"MAX({identifier}) AS {_sql_identifier('max__' + alias)}",
            ]
        )
        if column in exact_distinct:
            expressions.append(f"COUNT(DISTINCT {identifier}) AS {_sql_identifier('distinct__' + alias)}")
        else:
            expressions.append(f"APPROX_COUNT_DISTINCT({identifier}) AS {_sql_identifier('distinct__' + alias)}")
    row = connection.execute("SELECT " + ", ".join(expressions) + " FROM all_trips").fetchone()
    columns = [item[0] for item in connection.description]
    values = dict(zip(columns, row))
    schema = pq.ParquetFile(_raw_trip_paths()[0]).schema_arrow
    type_by_name = {field.name: str(field.type) for field in schema}
    profile_records: list[dict[str, Any]] = []
    missing_records: list[dict[str, Any]] = []
    for column in RAW_COLUMNS:
        alias = column.replace('"', "")
        nonnull = int(values[f"nonnull__{alias}"] or 0)
        missing = total_rows - nonnull
        method = "exact" if column in exact_distinct else "approximate_hyperloglog"
        distinct = values[f"distinct__{alias}"]
        profile_records.append(
            {
                "column": column,
                "dtype": type_by_name.get(column, "unknown"),
                "row_count": total_rows,
                "non_null_count": nonnull,
                "missing_count": missing,
                "missing_percentage": (missing / total_rows * 100.0) if total_rows else 0.0,
                "distinct_count": int(distinct) if distinct is not None else None,
                "distinct_count_method": method,
                "min_value": values[f"min__{alias}"],
                "max_value": values[f"max__{alias}"],
            }
        )
        missing_records.append(
            {
                "column": column,
                "row_count": total_rows,
                "missing_count": missing,
                "missing_percentage": (missing / total_rows * 100.0) if total_rows else 0.0,
                "non_missing_count": nonnull,
                "count_method": "exact DuckDB COUNT(column)",
            }
        )
    return pd.DataFrame(profile_records), pd.DataFrame(missing_records)


def _numerical_summary(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Compute exact moments and approximate quantiles for numeric columns."""
    expressions: list[str] = []
    for column in NUMERICAL_COLUMNS:
        identifier = _sql_identifier(column)
        alias = column.replace("\"", "")
        expressions.extend(
            [
                f"COUNT({identifier}) AS {_sql_identifier('n__' + alias)}",
                f"AVG(CAST({identifier} AS DOUBLE)) AS {_sql_identifier('mean__' + alias)}",
                f"STDDEV_SAMP(CAST({identifier} AS DOUBLE)) AS {_sql_identifier('std__' + alias)}",
                f"MIN(CAST({identifier} AS DOUBLE)) AS {_sql_identifier('min__' + alias)}",
                f"MAX(CAST({identifier} AS DOUBLE)) AS {_sql_identifier('max__' + alias)}",
                f"APPROX_QUANTILE(CAST({identifier} AS DOUBLE), 0.01) AS {_sql_identifier('q01__' + alias)}",
                f"APPROX_QUANTILE(CAST({identifier} AS DOUBLE), 0.25) AS {_sql_identifier('q25__' + alias)}",
                f"APPROX_QUANTILE(CAST({identifier} AS DOUBLE), 0.50) AS {_sql_identifier('q50__' + alias)}",
                f"APPROX_QUANTILE(CAST({identifier} AS DOUBLE), 0.75) AS {_sql_identifier('q75__' + alias)}",
                f"APPROX_QUANTILE(CAST({identifier} AS DOUBLE), 0.99) AS {_sql_identifier('q99__' + alias)}",
            ]
        )
    row = connection.execute("SELECT " + ", ".join(expressions) + " FROM all_trips").fetchone()
    names = [item[0] for item in connection.description]
    values = dict(zip(names, row))
    records = []
    total_rows = int(connection.execute("SELECT COUNT(*) FROM all_trips").fetchone()[0])
    for column in NUMERICAL_COLUMNS:
        alias = column.replace('"', "")
        n = int(values[f"n__{alias}"] or 0)
        records.append(
            {
                "column": column,
                "row_count": total_rows,
                "non_null_count": n,
                "missing_count": total_rows - n,
                "mean_exact": values[f"mean__{alias}"],
                "std_dev_exact": values[f"std__{alias}"],
                "min_exact": values[f"min__{alias}"],
                "q01_approx": values[f"q01__{alias}"],
                "q25_approx": values[f"q25__{alias}"],
                "median_q50_approx": values[f"q50__{alias}"],
                "q75_approx": values[f"q75__{alias}"],
                "q99_approx": values[f"q99__{alias}"],
                "max_exact": values[f"max__{alias}"],
                "mean_std_method": "exact DuckDB aggregate",
                "quantile_method": "approximate DuckDB APPROX_QUANTILE",
            }
        )
    return pd.DataFrame(records)


def _categorical_summary(connection: duckdb.DuckDBPyConnection, total_rows: int) -> pd.DataFrame:
    """Compute exact grouped frequencies for categorical raw columns."""
    records: list[dict[str, Any]] = []
    for column in CATEGORICAL_COLUMNS:
        identifier = _sql_identifier(column)
        frame = connection.execute(
            f"SELECT CAST({identifier} AS VARCHAR) AS category_value, COUNT(*) AS frequency "
            f"FROM all_trips GROUP BY {identifier} ORDER BY frequency DESC, category_value"
        ).fetchdf()
        for rank, row in enumerate(frame.itertuples(index=False), start=1):
            records.append(
                {
                    "column": column,
                    "category_value": row.category_value if row.category_value is not None else "<MISSING>",
                    "frequency": int(row.frequency),
                    "percentage_of_rows": (int(row.frequency) / total_rows * 100.0) if total_rows else 0.0,
                    "rank_within_column": rank,
                    "count_method": "exact DuckDB GROUP BY",
                }
            )
    return pd.DataFrame(records)


def _flag_counts(connection: duckdb.DuckDBPyConnection, total_rows: int) -> tuple[dict[str, int], dict[str, int]]:
    """Return independent and sequential counts for documented cleaning flags."""
    rule_flags = [rule["flag"] for rule in CLEANING_RULES]
    independent_sql = ", ".join(
        f"SUM(CASE WHEN {_sql_identifier(flag)} THEN 1 ELSE 0 END) AS {_sql_identifier('ind__' + flag)}"
        for flag in rule_flags
    )
    sequential_expressions: list[str] = []
    cumulative: list[str] = []
    for flag in rule_flags:
        cumulative.append(f"NOT {_sql_identifier(flag)}")
        condition = " AND ".join(cumulative)
        sequential_expressions.append(
            f"SUM(CASE WHEN {condition} THEN 1 ELSE 0 END) AS {_sql_identifier('seq__' + flag)}"
        )
    row = connection.execute(
        f"SELECT {independent_sql}, {', '.join(sequential_expressions)} FROM all_trips"
    ).fetchone()
    names = [item[0] for item in connection.description]
    values = dict(zip(names, row))
    independent = {flag: int(values[f"ind__{flag}"] or 0) for flag in rule_flags}
    sequential = {flag: int(values[f"seq__{flag}"] or 0) for flag in rule_flags}
    return independent, sequential


def _write_feature_availability() -> pd.DataFrame:
    """Create and save the feature timing/availability documentation table."""
    records = [
        ("pickup_date", "at pickup / timestamp observed", True, "Derived calendar date; no timezone conversion is assumed."),
        ("pickup_hour", "at pickup / timestamp observed", True, "Derived from the local timestamp stored by TLC."),
        ("pickup_weekday", "at pickup / timestamp observed", True, "ISO weekday from the stored local timestamp."),
        ("pickup_month", "at pickup / timestamp observed", True, "Calendar month from the stored local timestamp."),
        ("is_weekend", "at pickup / timestamp observed", True, "Derived from ISO weekday."),
        ("VendorID", "dispatch / pickup", True, "Available as an operational/vendor identifier."),
        ("PULocationID", "pickup / dispatch", True, "Pickup zone is a valid pre-trip feature when known."),
        ("pickup_borough", "pickup / dispatch", True, "Lookup-derived pickup label."),
        ("DOLocationID", "conditional: destination known before pickup", False, "Conservatively excluded by default because destination timing is not guaranteed."),
        ("dropoff_borough", "conditional: destination known before pickup", False, "Conservatively excluded by default for leakage prevention."),
        ("passenger_count", "at pickup / during trip", False, "Driver-reported value; allowed in a separate during-trip model only."),
        ("RatecodeID", "trip / billing", False, "Final billing classification; not a default pre-trip input."),
        ("trip_duration_minutes", "post-trip", False, "Outcome-derived; leakage for pre-trip fare prediction."),
        ("trip_distance_km", "post-trip", False, "Outcome-derived; leakage for pre-trip fare prediction."),
        ("average_speed_kmh", "post-trip", False, "Derived from post-trip distance and duration."),
        ("fare_amount", "post-trip target", False, "Prediction target, never a pre-trip input."),
        ("tip_amount", "post-trip", False, "Post-trip outcome."),
        ("tip_percentage", "post-trip", False, "Derived from post-trip fare and tip."),
        ("total_amount", "post-trip", False, "Post-trip outcome."),
        ("fare_per_mile", "post-trip", False, "Descriptive metric only; not a pre-trip feature."),
    ]
    return pd.DataFrame(
        records,
        columns=["feature", "availability_stage", "allowed_for_default_pre_trip_model", "leakage_or_availability_note"],
    )


def build_reports(
    connection: duckdb.DuckDBPyConnection,
    feature_paths: Sequence[Path],
    feature_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Generate profiling, cleaning, feature-availability, and quality reports."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    total_rows = int(connection.execute("SELECT COUNT(*) FROM all_trips").fetchone()[0])
    profile, missing = _column_profile(connection, total_rows)
    numerical = _numerical_summary(connection)
    categorical = _categorical_summary(connection, total_rows)
    profile.to_csv(RESULTS_DIR / "raw_data_profile.csv", index=False)
    missing.to_csv(RESULTS_DIR / "missing_values.csv", index=False)
    numerical.to_csv(RESULTS_DIR / "numerical_summary.csv", index=False)
    categorical.to_csv(RESULTS_DIR / "categorical_summary.csv", index=False)

    independent_counts, sequential_counts = _flag_counts(connection, total_rows)
    cleaning_audit = build_cleaning_audit(total_rows, independent_counts, sequential_counts)
    cleaning_audit.to_csv(RESULTS_DIR / "cleaning_audit.csv", index=False)
    availability = _write_feature_availability()
    availability.to_csv(RESULTS_DIR / "feature_availability.csv", index=False)

    monthly = connection.execute(
        """
        SELECT source_month AS source_file_month, COUNT(*) AS row_count,
               SUM(CASE WHEN valid_pickup_2024 THEN 1 ELSE 0 END) AS valid_pickup_2024_rows
        FROM all_trips GROUP BY source_month ORDER BY source_month
        """
    ).fetchdf()
    date_range = connection.execute(
        """
        SELECT
            MIN(tpep_pickup_datetime) AS min_pickup_datetime,
            MAX(tpep_pickup_datetime) AS max_pickup_datetime,
            MIN(tpep_dropoff_datetime) AS min_dropoff_datetime,
            MAX(tpep_dropoff_datetime) AS max_dropoff_datetime,
            MIN(CASE WHEN valid_pickup_2024 THEN tpep_pickup_datetime END) AS min_valid_pickup_datetime,
            MAX(CASE WHEN valid_pickup_2024 THEN tpep_pickup_datetime END) AS max_valid_pickup_datetime
        FROM all_trips
        """
    ).fetchone()
    duplicate_hash = int(
        connection.execute(
            """
            SELECT COUNT(*) - COUNT(DISTINCT hash(
                VendorID, tpep_pickup_datetime, tpep_dropoff_datetime, passenger_count,
                trip_distance, RatecodeID, store_and_fwd_flag, PULocationID, DOLocationID,
                payment_type, fare_amount, extra, mta_tax, tip_amount, tolls_amount,
                improvement_surcharge, total_amount, congestion_surcharge, Airport_fee
            )) FROM all_trips
            """
        ).fetchone()[0]
        or 0
    )
    spatial = connection.execute(
        """
        SELECT
            SUM(CASE WHEN PULocationID IS NOT NULL THEN 1 ELSE 0 END) AS non_null_pickup_ids,
            SUM(CASE WHEN DOLocationID IS NOT NULL THEN 1 ELSE 0 END) AS non_null_dropoff_ids,
            SUM(CASE WHEN pickup_zone IS NOT NULL THEN 1 ELSE 0 END) AS pickup_lookup_matches,
            SUM(CASE WHEN dropoff_zone IS NOT NULL THEN 1 ELSE 0 END) AS dropoff_lookup_matches,
            SUM(CASE WHEN pickup_spatial_covered THEN 1 ELSE 0 END) AS pickup_geometry_matches,
            SUM(CASE WHEN dropoff_spatial_covered THEN 1 ELSE 0 END) AS dropoff_geometry_matches,
            SUM(CASE WHEN spatial_eligible THEN 1 ELSE 0 END) AS spatial_eligible_rows
        FROM all_trips
        """
    ).fetchone()
    spatial_names = [item[0] for item in connection.description]
    spatial_values = dict(zip(spatial_names, spatial))
    inconsistent = connection.execute(
        """
        SELECT
            SUM(CASE WHEN inconsistent_store_and_fwd_flag THEN 1 ELSE 0 END) AS inconsistent_store_and_fwd_flag,
            SUM(CASE WHEN inconsistent_payment_type THEN 1 ELSE 0 END) AS inconsistent_payment_type,
            SUM(CASE WHEN inconsistent_vendor_id THEN 1 ELSE 0 END) AS inconsistent_vendor_id,
            SUM(CASE WHEN inconsistent_ratecode THEN 1 ELSE 0 END) AS inconsistent_ratecode,
            SUM(CASE WHEN is_refund_or_reversal THEN 1 ELSE 0 END) AS refund_or_reversal_candidates,
            SUM(CASE WHEN fare_amount = 0 THEN 1 ELSE 0 END) AS zero_fare_rows
        FROM all_trips
        """
    ).fetchone()
    inconsistent_names = [item[0] for item in connection.description]
    inconsistent_values = dict(zip(inconsistent_names, inconsistent))
    eligibility = connection.execute(
        """
        SELECT
            SUM(CASE WHEN valid_pickup_2024 THEN 1 ELSE 0 END) AS valid_pickup_2024,
            SUM(CASE WHEN demand_eligible THEN 1 ELSE 0 END) AS demand_eligible,
            SUM(CASE WHEN revenue_eligible THEN 1 ELSE 0 END) AS revenue_eligible,
            SUM(CASE WHEN fare_prediction_eligible THEN 1 ELSE 0 END) AS fare_prediction_eligible,
            SUM(CASE WHEN spatial_eligible THEN 1 ELSE 0 END) AS spatial_eligible
        FROM all_trips
        """
    ).fetchone()
    eligibility_names = [item[0] for item in connection.description]
    eligibility_values = dict(zip(eligibility_names, eligibility))
    cleaning_records = json.loads(cleaning_audit.to_json(orient="records", date_format="iso"))
    report = {
        "report_name": "Sprint 2 raw data profile and quality report",
        "generated_at_utc": _utc_now().isoformat(),
        "raw_data": {
            "row_count_exact": total_rows,
            "column_count": len(RAW_COLUMNS),
            "columns": RAW_COLUMNS,
            "monthly_counts_exact": json.loads(monthly.to_json(orient="records")),
            "temporal_coverage_exact": dict(zip(["min_pickup_datetime", "max_pickup_datetime", "min_dropoff_datetime", "max_dropoff_datetime", "min_valid_pickup_datetime", "max_valid_pickup_datetime"], date_range)),
            "profile_source": "raw columns retained in monthly compressed feature partitions; row counts cross-checked against raw Parquet metadata",
            "raw_files_unchanged": True,
        },
        "missing_values": {
            "method": "exact DuckDB COUNT(column) over all raw rows",
            "file": "results/missing_values.csv",
        },
        "distinct_counts": {
            "exact_columns": sorted(CATEGORICAL_COLUMNS),
            "approximate_columns": sorted(set(RAW_COLUMNS).difference(CATEGORICAL_COLUMNS)),
            "method": "exact COUNT(DISTINCT) for low-cardinality categorical/location fields; APPROX_COUNT_DISTINCT for other raw fields",
        },
        "numerical_summary": {
            "file": "results/numerical_summary.csv",
            "means_std_min_max": "exact DuckDB aggregates",
            "quantiles": "approximate DuckDB APPROX_QUANTILE",
        },
        "categorical_summary": {
            "file": "results/categorical_summary.csv",
            "method": "exact DuckDB GROUP BY frequencies",
        },
        "anomaly_counts_independent": independent_counts,
        "cleaning_audit": {
            "file": "results/cleaning_audit.csv",
            "counts_are_overlapping": True,
            "sequential_remaining_is_audit_only": True,
            "records": cleaning_records,
        },
        "duplicate_check": {
            "potential_duplicate_rows": duplicate_hash,
            "method": "COUNT(*) minus COUNT(DISTINCT 64-bit DuckDB hash across all raw columns); collision risk is practically negligible but flagged as potential",
        },
        "categorical_consistency": {key: int(value or 0) for key, value in inconsistent_values.items()},
        "refund_reversal_policy": "Negative fare or total amounts are retained and flagged as refund/reversal candidates; they are not silently removed.",
        "spatial_join_coverage": {key: int(value or 0) for key, value in spatial_values.items()},
        "eligibility_row_counts": {key: int(value or 0) for key, value in eligibility_values.items()},
        "thresholds": {
            "max_reasonable_distance_miles": MAX_REASONABLE_DISTANCE_MILES,
            "max_reasonable_duration_minutes": MAX_REASONABLE_DURATION_MINUTES,
            "max_reasonable_speed_kmh": MAX_REASONABLE_SPEED_KMH,
        },
        "feature_availability": {
            "file": "results/feature_availability.csv",
            "leakage_columns_excluded_from_default_pre_trip_fare_view": sorted(LEAKAGE_COLUMNS),
            "default_fare_prediction_inputs": FAR_PREDICTION_INPUT_COLUMNS,
        },
        "feature_store": {
            "manifest": str(FEATURE_STORE_MANIFEST),
            "processed_files": [str(path) for path in feature_paths],
            "source_feature_manifest": feature_manifest,
        },
        "limitations": [
            "TLC timestamps are treated as the local timestamps supplied by the source; no unsupported timezone conversion is applied.",
            "Pickup dates outside 2024 are preserved because they are present in the official files; year-bounded eligibility flags isolate them.",
            "The speed, distance, and duration thresholds are conservative analysis rules, not proof that every flagged observation is erroneous.",
            "No final analytical queries, predictive models, forecasts, spatial clustering, external enrichment, or dashboard are implemented in Sprint 2.",
        ],
    }
    _write_json(RESULTS_DIR / "data_quality_report.json", report)
    processed_manifest = _build_processed_manifest(connection, feature_paths, feature_manifest)
    _write_json(PROCESSED_DATASET_MANIFEST, processed_manifest)
    return report


def _build_processed_manifest(
    connection: duckdb.DuckDBPyConnection,
    feature_paths: Sequence[Path],
    feature_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the processed-view manifest with exact row counts and schemas."""
    views = {
        "demand_trips": "valid_pickup_2024 AND pickup zone exists in official lookup",
        "revenue_trips": "valid_pickup_2024 AND fare_amount and total_amount are non-null",
        "fare_prediction_trips": "fare_prediction_eligible; target is fare_amount and post-trip duration/distance/tip/total are not inputs",
        "spatial_trips": "valid_pickup_2024 AND pickup/dropoff IDs have valid official geometry",
    }
    counts = {}
    for name in views:
        counts[name] = int(connection.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0])
    columns = {}
    for name in views:
        columns[name] = [item[0] for item in connection.execute(f"SELECT * FROM {name} LIMIT 0").description]
    return {
        "created_at_utc": _utc_now().isoformat(),
        "feature_store_manifest": str(FEATURE_STORE_MANIFEST),
        "feature_store_files": [str(path) for path in feature_paths],
        "views": views,
        "view_row_counts_exact": counts,
        "view_columns": columns,
        "analysis_views_database": str(VIEW_DATABASE),
        "feature_store_is_canonical": True,
        "raw_rows_are_not_deleted": True,
        "thresholds": {
            "max_reasonable_distance_miles": MAX_REASONABLE_DISTANCE_MILES,
            "max_reasonable_duration_minutes": MAX_REASONABLE_DURATION_MINUTES,
            "max_reasonable_speed_kmh": MAX_REASONABLE_SPEED_KMH,
        },
        "source_feature_manifest_version": feature_manifest.get("feature_schema_version"),
    }


def _representative_sample(connection: duckdb.DuckDBPyConnection, sample_size: int = SAMPLE_SIZE) -> pd.DataFrame:
    """Return a fixed-seed bounded DuckDB reservoir sample as a DataFrame."""
    return connection.execute(
        f"SELECT * FROM all_trips USING SAMPLE reservoir({sample_size} ROWS) REPEATABLE ({SAMPLE_SEED})"
    ).fetchdf()


def _save_figure(fig: plt.Figure, filename: str) -> Path:
    """Save one Matplotlib figure under the EDA results directory."""
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    path = EDA_DIR / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def create_visualizations(connection: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Create the required professional figures from full aggregates or a fixed sample."""
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    sample = _representative_sample(connection)
    figure_paths: list[Path] = []

    missing = pd.read_csv(RESULTS_DIR / "missing_values.csv").sort_values("missing_percentage", ascending=False)
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(data=missing, x="missing_percentage", y="column", color="#4C78A8", ax=ax)
    ax.set_title("Missing values by raw column")
    ax.set_xlabel("Missing records (%)")
    ax.set_ylabel("Raw column")
    figure_paths.append(_save_figure(fig, "missing_values_by_column.png"))

    monthly = connection.execute(
        "SELECT source_month, COUNT(*) AS row_count FROM all_trips GROUP BY source_month ORDER BY source_month"
    ).fetchdf()
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=monthly, x="source_month", y="row_count", color="#59A14F", ax=ax)
    ax.set_title("Yellow Taxi trip volume by source month")
    ax.set_xlabel("Source file month (2024)")
    ax.set_ylabel("Trips (count)")
    ax.yaxis.set_major_formatter(lambda value, _: f"{value / 1_000_000:.1f}M")
    figure_paths.append(_save_figure(fig, "monthly_trip_volumes.png"))

    distribution_specs = [
        ("trip_distance", "Trip distance distribution", "Distance (miles)", "trip_distance_distribution.png", 0.0),
        ("fare_amount", "Fare amount distribution", "Fare amount (USD)", "fare_amount_distribution.png", None),
        ("trip_duration_minutes", "Trip duration distribution", "Duration (minutes)", "trip_duration_distribution.png", 0.0),
        ("passenger_count", "Passenger count distribution", "Passengers (count)", "passenger_count_distribution.png", 0.0),
    ]
    for column, title, xlabel, filename, lower_bound in distribution_specs:
        values = pd.to_numeric(sample[column], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if lower_bound is not None:
            values = values[values >= lower_bound]
        upper = values.quantile(0.99) if len(values) else None
        plot_values = values[values <= upper] if upper is not None else values
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.histplot(plot_values, bins=60, stat="density", color="#F28E2B", ax=ax)
        suffix = f"; n={len(values):,}, x-axis clipped at sample 99th percentile" if upper is not None else f"; n={len(values):,}"
        ax.set_title(title + suffix)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")
        figure_paths.append(_save_figure(fig, filename))

    payment = connection.execute(
        """
        SELECT COALESCE(CAST(payment_type AS VARCHAR), '<MISSING>') AS payment_type,
               COUNT(*) AS trip_count
        FROM all_trips GROUP BY payment_type ORDER BY trip_count DESC
        """
    ).fetchdf()
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=payment, x="payment_type", y="trip_count", color="#B279A2", ax=ax)
    ax.set_title("Payment type distribution across all raw rows")
    ax.set_xlabel("TLC payment type code")
    ax.set_ylabel("Trips (count)")
    figure_paths.append(_save_figure(fig, "payment_type_distribution.png"))

    correlation_columns = [
        "passenger_count",
        "trip_distance",
        "trip_duration_minutes",
        "fare_amount",
        "tip_amount",
        "total_amount",
    ]
    correlation = sample[correlation_columns].apply(pd.to_numeric, errors="coerce").corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(correlation, annot=True, fmt=".2f", cmap="vlag", center=0, square=True, ax=ax)
    ax.set_title(f"Numerical correlation heatmap (deterministic sample, n={len(sample):,})")
    figure_paths.append(_save_figure(fig, "numerical_correlation_heatmap.png"))

    heatmap = connection.execute(
        """
        SELECT pickup_weekday, pickup_hour, COUNT(*) AS trip_count
        FROM all_trips
        WHERE valid_pickup_2024 AND pickup_weekday IS NOT NULL AND pickup_hour IS NOT NULL
        GROUP BY pickup_weekday, pickup_hour
        """
    ).fetchdf()
    heatmap_pivot = heatmap.pivot(index="pickup_weekday", columns="pickup_hour", values="trip_count").reindex(index=range(1, 8), columns=range(24)).fillna(0)
    fig, ax = plt.subplots(figsize=(13, 5))
    sns.heatmap(heatmap_pivot / 1_000, cmap="YlOrRd", ax=ax, cbar_kws={"label": "Trips (thousands)"})
    ax.set_title("Valid 2024 pickup volume by ISO weekday and local pickup hour")
    ax.set_xlabel("Pickup hour (local timestamp, 0–23)")
    ax.set_ylabel("ISO weekday (1=Monday, 7=Sunday)")
    figure_paths.append(_save_figure(fig, "volume_by_hour_and_weekday.png"))

    borough = connection.execute(
        """
        SELECT 'Pickup' AS trip_end, COALESCE(pickup_borough, '<MISSING>') AS borough, COUNT(*) AS trip_count
        FROM all_trips WHERE valid_pickup_2024 GROUP BY pickup_borough
        UNION ALL
        SELECT 'Dropoff' AS trip_end, COALESCE(dropoff_borough, '<MISSING>') AS borough, COUNT(*) AS trip_count
        FROM all_trips WHERE valid_pickup_2024 GROUP BY dropoff_borough
        """
    ).fetchdf()
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(data=borough, x="borough", y="trip_count", hue="trip_end", ax=ax)
    ax.set_title("Valid 2024 pickup and dropoff volumes by official borough label")
    ax.set_xlabel("TLC lookup borough")
    ax.set_ylabel("Trips (count)")
    ax.tick_params(axis="x", rotation=35)
    ax.legend(title="Trip endpoint")
    figure_paths.append(_save_figure(fig, "pickup_dropoff_borough_volumes.png"))

    return {
        "figure_paths": [str(path) for path in figure_paths],
        "sample_size_requested": SAMPLE_SIZE,
        "sample_size_actual": int(len(sample)),
        "sample_method": "DuckDB reservoir sample with fixed seed 2024",
        "full_data_aggregations": [
            "monthly trip volumes",
            "payment type distribution",
            "pickup hour and ISO weekday volumes",
            "pickup and dropoff borough volumes",
            "missing-value counts",
        ],
    }


def _max_rss_mb() -> float:
    """Return this process peak resident memory in megabytes."""
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if platform.system() == "Darwin":
        return raw / (1024.0 * 1024.0)
    return raw / 1024.0


def run_sprint2(*, force: bool = False) -> dict[str, Any]:
    """Run Sprint 2 end to end and return the generated artifact summary."""
    started = time.perf_counter()
    stage_seconds: dict[str, float] = {}
    raw_paths = _raw_trip_paths()
    start_budget = assert_resource_budget(context="Sprint 2 startup")
    run_temp_dir = TEMP_DIR / f"run-{os.getpid()}-{uuid.uuid4().hex}"
    connection = connect_duckdb(temp_dir=run_temp_dir)
    successful = False
    cleanup = {"temporary_directory": str(run_temp_dir), "removed_paths": [], "removed_bytes": 0, "removed_gib": 0.0}
    try:
        _register_reference_tables(connection)
        stage_start = time.perf_counter()
        feature_paths, feature_manifest = create_feature_store(connection, raw_paths=raw_paths, force=force)
        stage_seconds["feature_store"] = time.perf_counter() - stage_start
        stage_start = time.perf_counter()
        _create_views(connection, feature_paths)
        _persist_analysis_views(feature_paths, temp_dir=run_temp_dir)
        reports = build_reports(connection, feature_paths, feature_manifest)
        stage_seconds["reports"] = time.perf_counter() - stage_start
        stage_start = time.perf_counter()
        visualizations = create_visualizations(connection)
        stage_seconds["visualizations"] = time.perf_counter() - stage_start
        successful = True
    finally:
        connection.close()
        if successful:
            cleanup = cleanup_pipeline_temporary_files(run_temp_dir)
    end_budget = resource_budget_snapshot()
    execution = {
        "pipeline": "sprint2_eda",
        "started_at_utc": _utc_now().isoformat(),
        "finished_at_utc": _utc_now().isoformat(),
        "wall_time_seconds": time.perf_counter() - started,
        "stage_seconds": stage_seconds,
        "max_rss_mb_process": _max_rss_mb(),
        "start_resource_budget": start_budget,
        "end_resource_budget": end_budget,
        "temporary_cleanup": cleanup,
        "duckdb_memory_limit": MAX_DUCKDB_MEMORY,
        "duckdb_temp_directory_limit": MAX_DUCKDB_TEMP_SIZE,
        "duckdb_threads": 2,
        "duckdb_temp_directory": str(run_temp_dir),
        "raw_files": [str(path) for path in raw_paths],
        "raw_files_unchanged": True,
        "feature_files": [str(path) for path in feature_paths],
        "report_files": [
            str(RESULTS_DIR / "raw_data_profile.csv"),
            str(RESULTS_DIR / "missing_values.csv"),
            str(RESULTS_DIR / "numerical_summary.csv"),
            str(RESULTS_DIR / "categorical_summary.csv"),
            str(RESULTS_DIR / "cleaning_audit.csv"),
            str(RESULTS_DIR / "feature_availability.csv"),
            str(RESULTS_DIR / "data_quality_report.json"),
            str(PROCESSED_DATASET_MANIFEST),
        ],
        "visualizations": visualizations,
    }
    _write_json(EXECUTION_REPORT, execution)
    return {"reports": reports, "visualizations": visualizations, "execution": execution}


def main(argv: Sequence[str] | None = None) -> int:
    """Run Sprint 2 from the command line and return a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Rebuild cached feature partitions")
    args = parser.parse_args(argv)
    summary = run_sprint2(force=args.force)
    print(json.dumps({"execution": summary["execution"], "visualizations": summary["visualizations"]}, indent=2, default=_json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
