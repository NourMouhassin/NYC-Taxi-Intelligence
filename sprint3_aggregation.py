"""Bounded-memory business analytics and GROUP BY aggregations for Sprint 3.

The module reads the canonical Sprint 2 feature partitions through the
persisted DuckDB views.  It returns only small grouped result sets to Python;
the 41M-row trip table is never materialized as a Pandas DataFrame.  Raw
Parquet files and the Sprint 2 feature store remain immutable.

The KPI convention is deliberately explicit:

* ``valid_pickup_2024`` is the citywide temporal denominator.  It preserves
  valid trips whose pickup ID is not in the lookup table.
* ``demand_eligible`` is the Sprint 2 known-pickup-zone flag.  It is used for
  known pickup-zone analysis and its difference from the citywide denominator
  is reported as unknown spatial coverage.
* ``revenue_eligible`` is the Sprint 2 amount-complete flag.  Negative fares
  and totals are retained as refund/reversal candidates and are included in
  recorded net transaction amounts.
* A recorded transaction amount is a TLC ``total_amount`` field.  It is not a
  claim about driver income, driver take-home pay, platform revenue, or profit.

This sprint intentionally stops before machine learning, forecasting, spatial
clustering, weather enrichment, and the final dashboard.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import resource
import time
import uuid
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import duckdb
import geopandas as gpd
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

import sprint2_eda as sprint2
from download_data import RAW_DIR, RESULTS_DIR


LOGGER = logging.getLogger("nyc_taxi_sprint3")

AGGREGATION_DIR = RESULTS_DIR / "aggregation"
FIGURE_DIR = AGGREGATION_DIR / "figures"
AGGREGATION_REPORT = AGGREGATION_DIR / "aggregation_report.json"
EXECUTION_REPORT = RESULTS_DIR / "sprint3_execution_report.json"
GEOMETRY_PATH = RAW_DIR / "taxi_zones" / "taxi_zones" / "taxi_zones.shp"
MIN_TOP_AVG_FARE_TRIPS = 1_000
OUTPUT_RESERVE_BYTES = 256 * 1024**2
CENTRAL_MANHATTAN_ZONE_NAMES = {
    "Midtown Center",
    "Midtown East",
    "Midtown North",
    "Times Sq/Theatre District",
    "Penn Station/Madison Sq West",
    "Murray Hill",
}


INDICATOR_DEFINITIONS: dict[str, dict[str, str]] = {
    "total_eligible_trips": {
        "business_meaning": "Trips with a pickup timestamp in the nominal 2024 calendar used in citywide demand totals.",
        "formula": "COUNT(*) WHERE valid_pickup_2024; zone-level known coverage additionally uses demand_eligible.",
        "units": "trips",
        "eligibility": "Sprint 2 valid_pickup_2024; no spatial lookup is required for the citywide denominator.",
        "denominator": "None for the count; demand shares use all valid_pickup_2024 trips.",
        "interpretation": "Recorded trip volume in the acquired 2024 calendar window.",
        "limitations": "It measures records, not unique passengers, rides requested, or unobserved taxi activity.",
    },
    "gross_recorded_positive_transaction_amount": {
        "business_meaning": "Positive recorded customer transaction amounts before negative adjustments.",
        "formula": "SUM(total_amount) for revenue_eligible rows where total_amount > 0.",
        "units": "USD recorded total_amount",
        "eligibility": "Sprint 2 revenue_eligible; positive totals only for this component.",
        "denominator": "None; it is an additive amount.",
        "interpretation": "The positive side of recorded transaction totals in the source files.",
        "limitations": "It is not driver income, driver take-home pay, platform revenue, or profit; source corrections may be present.",
    },
    "negative_transaction_adjustments": {
        "business_meaning": "Refund, reversal, or correction amounts recorded as negative total_amount values.",
        "formula": "SUM(total_amount) for revenue_eligible rows where total_amount < 0.",
        "units": "USD recorded total_amount; normally negative",
        "eligibility": "Sprint 2 revenue_eligible; negative totals are retained, never silently dropped.",
        "denominator": "None; it is an additive amount.",
        "interpretation": "The recorded negative adjustment component of the net amount.",
        "limitations": "A negative fare with a positive total is still a flagged refund/reversal candidate but is not a negative total adjustment.",
    },
    "net_recorded_transaction_amount": {
        "business_meaning": "Recorded positive amounts after recorded negative total adjustments.",
        "formula": "gross_recorded_positive_transaction_amount + negative_transaction_adjustments = SUM(total_amount).",
        "units": "USD recorded total_amount",
        "eligibility": "Sprint 2 revenue_eligible; includes negative totals.",
        "denominator": "None for the amount; revenue share divides by citywide net recorded amount.",
        "interpretation": "The closest source-field measure of recorded transaction value available here.",
        "limitations": "It is not actual driver income or profit and does not establish causality or profitability.",
    },
    "average_fare": {
        "business_meaning": "Mean recorded fare_amount per revenue-eligible trip.",
        "formula": "AVG(fare_amount) over revenue_eligible rows.",
        "units": "USD per trip",
        "eligibility": "Sprint 2 revenue_eligible; negative fares remain included in the descriptive average.",
        "denominator": "Count of non-null fare_amount values among revenue_eligible rows.",
        "interpretation": "Typical recorded base fare amount for the selected group.",
        "limitations": "It is sensitive to refunds, unusual records, rate structure, and mix of trip types; it is not profit or driver pay.",
    },
    "average_total_amount_per_eligible_trip": {
        "business_meaning": "Mean recorded total transaction amount per revenue-eligible trip.",
        "formula": "AVG(total_amount) over revenue_eligible rows.",
        "units": "USD per trip",
        "eligibility": "Sprint 2 revenue_eligible; negative totals remain included.",
        "denominator": "Count of non-null total_amount values among revenue_eligible rows.",
        "interpretation": "Average recorded customer-facing total in the source field.",
        "limitations": "It is not actual driver income, profit, or margin and may include taxes, tolls, fees, tips, and corrections.",
    },
    "average_trip_distance": {
        "business_meaning": "Mean meter-reported trip distance for valid 2024 pickups.",
        "formula": "AVG(trip_distance) over valid_pickup_2024 rows with non-null distance.",
        "units": "miles per trip",
        "eligibility": "Sprint 2 valid_pickup_2024; zero or non-positive values are retained and separately flagged.",
        "denominator": "Non-null trip_distance values in the group.",
        "interpretation": "Average recorded distance, including the source's short or zero-distance records.",
        "limitations": "It is meter-reported and not a reconstructed road-network distance.",
    },
    "average_trip_duration": {
        "business_meaning": "Mean positive pickup-to-dropoff duration.",
        "formula": "AVG(trip_duration_minutes) where trip_duration_minutes > 0 over valid_pickup_2024 rows.",
        "units": "minutes per trip",
        "eligibility": "Sprint 2 valid_pickup_2024 plus positive derived duration; reversed and zero-duration records are excluded from this indicator only.",
        "denominator": "Positive trip_duration_minutes values in the group.",
        "interpretation": "Average recorded elapsed trip duration.",
        "limitations": "It is not travel time free of waiting, congestion, or timestamp error; no timezone conversion is added.",
    },
    "demand_share": {
        "business_meaning": "The group's share of all valid 2024 pickup records.",
        "formula": "Group valid_pickup_2024 trip count / citywide valid_pickup_2024 trip count.",
        "units": "proportion and percentage",
        "eligibility": "Citywide valid_pickup_2024; unknown spatial IDs stay in the denominator and an explicit unknown group.",
        "denominator": "All valid_pickup_2024 trips.",
        "interpretation": "Descriptive concentration of recorded demand across space or time.",
        "limitations": "It is not market share, unmet demand, causal preference, or a measure of service quality.",
    },
    "revenue_share": {
        "business_meaning": "The group's share of net recorded transaction amount.",
        "formula": "Group net recorded transaction amount / citywide net recorded transaction amount.",
        "units": "proportion and percentage",
        "eligibility": "Sprint 2 revenue_eligible; negative totals remain in the numerator and denominator.",
        "denominator": "Citywide net recorded transaction amount.",
        "interpretation": "Descriptive concentration of recorded transaction value.",
        "limitations": "It is not a share of driver income, profit, or the total NYC transportation market; negative adjustments can produce negative group shares.",
    },
}


def _json_default(value: Any) -> Any:
    """Convert common date and NumPy scalar values to JSON-safe values."""
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    if value is pd.NA:
        return None
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write an indented UTF-8 JSON artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default, allow_nan=False) + "\n", encoding="utf-8")


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Return a JSON-safe record list without retaining a large source table."""
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def _sql_identifier(name: str) -> str:
    """Quote a DuckDB identifier."""
    return '"' + name.replace('"', '""') + '"'


def _sql_string(value: str) -> str:
    """Quote a DuckDB string literal."""
    return "'" + value.replace("'", "''") + "'"


def _max_rss_mb() -> float:
    """Return process peak resident memory in megabytes."""
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if platform.system() == "Darwin":
        return raw / (1024.0 * 1024.0)
    return raw / 1024.0


def _ensure_all_trips(connection: duckdb.DuckDBPyConnection) -> None:
    """Ensure a connection has the canonical all_trips view."""
    views = {row[0] for row in connection.execute("SHOW TABLES").fetchall()}
    if "all_trips" in views:
        return
    feature_paths = sorted(sprint2.FEATURE_DIR.glob(f"yellow_tripdata_{sprint2.YEAR}-*_features.parquet"))
    if len(feature_paths) != 12:
        raise FileNotFoundError("Sprint 2 feature partitions are incomplete; run sprint2_eda.py first.")
    relation = sprint2._read_parquet_relation(feature_paths)
    connection.execute(f"CREATE OR REPLACE TEMP VIEW all_trips AS SELECT * FROM {relation}")


def _zone_dimension(role: str) -> tuple[str, str, str, str]:
    """Return ID, name, borough, and known-demand expressions for a zone role."""
    if role == "pickup":
        return (
            '"PULocationID"',
            'pickup_zone',
            'pickup_borough',
            'demand_eligible',
        )
    if role == "dropoff":
        return (
            '"DOLocationID"',
            'dropoff_zone',
            'dropoff_borough',
            '("DOLocationID" IS NOT NULL AND dropoff_zone IS NOT NULL)',
        )
    raise ValueError("role must be 'pickup' or 'dropoff'")


def _add_share_columns(frame: pd.DataFrame, *, amount_denominator: float | None = None) -> pd.DataFrame:
    """Add citywide and known-group demand/revenue shares to a grouped frame."""
    result = frame.copy()
    total_trips = float(result["eligible_trip_count"].sum())
    known_mask = result["known_spatial"].astype(bool)
    known_trips = float(result.loc[known_mask, "eligible_trip_count"].sum())
    if amount_denominator is None:
        amount_denominator = float(result["net_recorded_transaction_amount"].sum())
    known_amount = float(result.loc[known_mask, "net_recorded_transaction_amount"].sum())
    result["demand_share"] = result["eligible_trip_count"] / total_trips if total_trips else 0.0
    result["known_spatial_demand_share"] = 0.0
    if known_trips:
        result.loc[known_mask, "known_spatial_demand_share"] = result.loc[known_mask, "eligible_trip_count"] / known_trips
    result["revenue_share"] = result["net_recorded_transaction_amount"] / amount_denominator if amount_denominator else 0.0
    result["known_spatial_revenue_share"] = 0.0
    if known_amount:
        result.loc[known_mask, "known_spatial_revenue_share"] = result.loc[known_mask, "net_recorded_transaction_amount"] / known_amount
    return result


def aggregate_zone_kpis(connection: duckdb.DuckDBPyConnection, role: str = "pickup") -> pd.DataFrame:
    """Aggregate commercial KPIs by pickup or dropoff taxi zone.

    Parameters
    ----------
    connection:
        DuckDB connection containing the Sprint 2 ``all_trips`` view.
    role:
        ``pickup`` or ``dropoff`` zone dimension.

    Returns
    -------
    pandas.DataFrame
        One lightweight row per known zone plus one explicit unknown-spatial
        row.  Citywide-valid trip counts and amount sums include the unknown
        group; known-spatial counts are reported separately.
    """
    zone_id, zone_name, borough, known_demand = _zone_dimension(role)
    known = f"({zone_id} IS NOT NULL AND {zone_name} IS NOT NULL)"
    query = f"""
        WITH base AS (
            SELECT
                CASE WHEN {known} THEN CAST({zone_id} AS INTEGER) ELSE -1 END AS zone_id,
                CASE WHEN {known} THEN {zone_name} ELSE 'Unknown spatial ID' END AS zone_name,
                CASE WHEN {known} THEN COALESCE({borough}, 'Unknown') ELSE 'Unknown' END AS borough,
                {known} AS known_spatial,
                ({known_demand}) AS known_demand,
                revenue_eligible,
                fare_amount,
                total_amount,
                trip_distance,
                trip_duration_minutes,
                is_refund_or_reversal
            FROM all_trips
            WHERE valid_pickup_2024
        )
        SELECT
            '{role}' AS zone_role,
            zone_id,
            zone_name,
            borough,
            known_spatial,
            COUNT(*) AS eligible_trip_count,
            COUNT(*) FILTER (WHERE known_demand) AS known_spatial_demand_trip_count,
            COUNT(*) FILTER (WHERE revenue_eligible) AS revenue_eligible_trip_count,
            SUM(CASE WHEN revenue_eligible AND total_amount > 0 THEN total_amount ELSE 0 END) AS gross_positive_recorded_amount,
            SUM(CASE WHEN revenue_eligible AND total_amount < 0 THEN total_amount ELSE 0 END) AS negative_transaction_adjustments,
            SUM(CASE WHEN revenue_eligible THEN total_amount ELSE 0 END) AS net_recorded_transaction_amount,
            AVG(fare_amount) FILTER (WHERE revenue_eligible AND fare_amount IS NOT NULL) AS average_fare,
            AVG(total_amount) FILTER (WHERE revenue_eligible AND total_amount IS NOT NULL) AS average_total_amount_per_eligible_trip,
            AVG(trip_distance) FILTER (WHERE trip_distance IS NOT NULL) AS average_trip_distance_miles,
            AVG(trip_duration_minutes) FILTER (WHERE trip_duration_minutes > 0) AS average_trip_duration_minutes,
            COUNT(*) FILTER (WHERE revenue_eligible AND total_amount < 0) AS negative_transaction_count,
            COUNT(*) FILTER (WHERE revenue_eligible AND is_refund_or_reversal) AS refund_or_reversal_candidate_count
        FROM base
        GROUP BY zone_id, zone_name, borough, known_spatial
        ORDER BY known_spatial DESC, eligible_trip_count DESC, zone_id
    """
    frame = connection.execute(query).fetchdf()
    return _add_share_columns(frame)


def aggregate_borough_kpis(connection: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Aggregate the same KPI set by pickup and dropoff borough."""
    pieces: list[pd.DataFrame] = []
    for role, borough_column in (("pickup", "pickup_borough"), ("dropoff", "dropoff_borough")):
        query = f"""
            WITH base AS (
                SELECT
                    CASE WHEN {borough_column} IS NULL THEN 'Unknown' ELSE {borough_column} END AS borough,
                    ({borough_column} IS NOT NULL) AS known_spatial,
                    revenue_eligible,
                    fare_amount,
                    total_amount,
                    trip_distance,
                    trip_duration_minutes,
                    is_refund_or_reversal
                FROM all_trips
                WHERE valid_pickup_2024
            )
            SELECT
                '{role}' AS zone_role,
                borough,
                known_spatial,
                COUNT(*) AS eligible_trip_count,
                COUNT(*) FILTER (WHERE known_spatial) AS known_spatial_demand_trip_count,
                COUNT(*) FILTER (WHERE revenue_eligible) AS revenue_eligible_trip_count,
                SUM(CASE WHEN revenue_eligible AND total_amount > 0 THEN total_amount ELSE 0 END) AS gross_positive_recorded_amount,
                SUM(CASE WHEN revenue_eligible AND total_amount < 0 THEN total_amount ELSE 0 END) AS negative_transaction_adjustments,
                SUM(CASE WHEN revenue_eligible THEN total_amount ELSE 0 END) AS net_recorded_transaction_amount,
                AVG(fare_amount) FILTER (WHERE revenue_eligible AND fare_amount IS NOT NULL) AS average_fare,
                AVG(total_amount) FILTER (WHERE revenue_eligible AND total_amount IS NOT NULL) AS average_total_amount_per_eligible_trip,
                AVG(trip_distance) FILTER (WHERE trip_distance IS NOT NULL) AS average_trip_distance_miles,
                AVG(trip_duration_minutes) FILTER (WHERE trip_duration_minutes > 0) AS average_trip_duration_minutes,
                COUNT(*) FILTER (WHERE revenue_eligible AND total_amount < 0) AS negative_transaction_count,
                COUNT(*) FILTER (WHERE revenue_eligible AND is_refund_or_reversal) AS refund_or_reversal_candidate_count
            FROM base
            GROUP BY borough, known_spatial
            ORDER BY known_spatial DESC, eligible_trip_count DESC
        """
        pieces.append(connection.execute(query).fetchdf())
    frame = pd.concat(pieces, ignore_index=True)
    return _add_share_columns(frame)


def _add_time_shares(frame: pd.DataFrame, amount_denominator: float, trip_denominator: float) -> pd.DataFrame:
    """Add citywide demand and net recorded revenue shares to a time table."""
    result = frame.copy()
    result["demand_share"] = result["eligible_trip_count"] / trip_denominator if trip_denominator else 0.0
    result["revenue_share"] = result["net_recorded_transaction_amount"] / amount_denominator if amount_denominator else 0.0
    return result


def _citywide_denominators(connection: duckdb.DuckDBPyConnection) -> dict[str, float]:
    """Return exact citywide count and amount denominators from DuckDB."""
    row = connection.execute(
        """
        SELECT
            COUNT(*) FILTER (WHERE valid_pickup_2024) AS eligible_trip_count,
            COUNT(*) FILTER (WHERE demand_eligible) AS demand_eligible_trip_count,
            COUNT(*) FILTER (WHERE revenue_eligible) AS revenue_eligible_trip_count,
            COUNT(*) FILTER (WHERE fare_prediction_eligible) AS fare_prediction_eligible_trip_count,
            COUNT(*) FILTER (WHERE spatial_eligible) AS spatial_eligible_trip_count,
            COUNT(*) FILTER (WHERE valid_pickup_2024 AND pickup_spatial_covered) AS pickup_geometry_match_trip_count,
            COUNT(*) FILTER (WHERE valid_pickup_2024 AND dropoff_spatial_covered) AS dropoff_geometry_match_trip_count,
            COUNT(*) FILTER (WHERE valid_pickup_2024 AND pickup_zone IS NULL) AS unknown_pickup_zone_trip_count,
            COUNT(*) FILTER (WHERE valid_pickup_2024 AND dropoff_zone IS NULL) AS unknown_dropoff_zone_trip_count,
            SUM(total_amount) FILTER (WHERE revenue_eligible) AS net_recorded_transaction_amount,
            SUM(total_amount) FILTER (WHERE revenue_eligible AND total_amount > 0) AS gross_positive_recorded_amount,
            SUM(total_amount) FILTER (WHERE revenue_eligible AND total_amount < 0) AS negative_transaction_adjustments,
            COUNT(*) FILTER (WHERE revenue_eligible AND is_refund_or_reversal) AS refund_or_reversal_candidate_count
        FROM all_trips
        """
    ).fetchone()
    columns = [
        "eligible_trip_count",
        "demand_eligible_trip_count",
        "revenue_eligible_trip_count",
        "fare_prediction_eligible_trip_count",
        "spatial_eligible_trip_count",
        "pickup_geometry_match_trip_count",
        "dropoff_geometry_match_trip_count",
        "unknown_pickup_zone_trip_count",
        "unknown_dropoff_zone_trip_count",
        "net_recorded_transaction_amount",
        "gross_positive_recorded_amount",
        "negative_transaction_adjustments",
        "refund_or_reversal_candidate_count",
    ]
    return {key: (0.0 if value is None else float(value)) for key, value in zip(columns, row)}


def aggregate_monthly_kpis(connection: duckdb.DuckDBPyConnection, denominators: Mapping[str, float] | None = None) -> pd.DataFrame:
    """Aggregate demand and recorded transaction KPIs by pickup month."""
    denominators = denominators or _citywide_denominators(connection)
    frame = connection.execute(
        """
        SELECT
            pickup_month AS month,
            COUNT(*) AS eligible_trip_count,
            COUNT(*) FILTER (WHERE revenue_eligible) AS revenue_eligible_trip_count,
            SUM(CASE WHEN revenue_eligible AND total_amount > 0 THEN total_amount ELSE 0 END) AS gross_positive_recorded_amount,
            SUM(CASE WHEN revenue_eligible AND total_amount < 0 THEN total_amount ELSE 0 END) AS negative_transaction_adjustments,
            SUM(CASE WHEN revenue_eligible THEN total_amount ELSE 0 END) AS net_recorded_transaction_amount,
            AVG(fare_amount) FILTER (WHERE revenue_eligible AND fare_amount IS NOT NULL) AS average_fare,
            AVG(total_amount) FILTER (WHERE revenue_eligible AND total_amount IS NOT NULL) AS average_total_amount_per_eligible_trip,
            AVG(trip_distance) FILTER (WHERE trip_distance IS NOT NULL) AS average_trip_distance_miles,
            AVG(trip_duration_minutes) FILTER (WHERE trip_duration_minutes > 0) AS average_trip_duration_minutes,
            COUNT(*) FILTER (WHERE revenue_eligible AND total_amount < 0) AS negative_transaction_count,
            COUNT(*) FILTER (WHERE revenue_eligible AND is_refund_or_reversal) AS refund_or_reversal_candidate_count
        FROM all_trips
        WHERE valid_pickup_2024
        GROUP BY pickup_month
        ORDER BY pickup_month
        """
    ).fetchdf()
    frame["month_name"] = frame["month"].map(lambda value: pd.Timestamp(2024, int(value), 1).strftime("%B"))
    return _add_time_shares(frame, denominators["net_recorded_transaction_amount"], denominators["eligible_trip_count"])


def aggregate_hourly_kpis(connection: duckdb.DuckDBPyConnection, denominators: Mapping[str, float] | None = None) -> pd.DataFrame:
    """Aggregate demand and recorded transaction KPIs by weekday and hour."""
    denominators = denominators or _citywide_denominators(connection)
    frame = connection.execute(
        """
        SELECT
            pickup_weekday,
            pickup_hour,
            is_weekend,
            COUNT(*) AS eligible_trip_count,
            COUNT(*) FILTER (WHERE revenue_eligible) AS revenue_eligible_trip_count,
            SUM(CASE WHEN revenue_eligible AND total_amount > 0 THEN total_amount ELSE 0 END) AS gross_positive_recorded_amount,
            SUM(CASE WHEN revenue_eligible AND total_amount < 0 THEN total_amount ELSE 0 END) AS negative_transaction_adjustments,
            SUM(CASE WHEN revenue_eligible THEN total_amount ELSE 0 END) AS net_recorded_transaction_amount,
            AVG(fare_amount) FILTER (WHERE revenue_eligible AND fare_amount IS NOT NULL) AS average_fare,
            AVG(total_amount) FILTER (WHERE revenue_eligible AND total_amount IS NOT NULL) AS average_total_amount_per_eligible_trip,
            AVG(trip_distance) FILTER (WHERE trip_distance IS NOT NULL) AS average_trip_distance_miles,
            AVG(trip_duration_minutes) FILTER (WHERE trip_duration_minutes > 0) AS average_trip_duration_minutes,
            COUNT(*) FILTER (WHERE revenue_eligible AND total_amount < 0) AS negative_transaction_count,
            COUNT(*) FILTER (WHERE revenue_eligible AND is_refund_or_reversal) AS refund_or_reversal_candidate_count
        FROM all_trips
        WHERE valid_pickup_2024
        GROUP BY pickup_weekday, pickup_hour, is_weekend
        ORDER BY pickup_weekday, pickup_hour
        """
    ).fetchdf()
    weekday_names = {1: "Monday", 2: "Tuesday", 3: "Wednesday", 4: "Thursday", 5: "Friday", 6: "Saturday", 7: "Sunday"}
    frame["weekday_name"] = frame["pickup_weekday"].map(weekday_names)
    return _add_time_shares(frame, denominators["net_recorded_transaction_amount"], denominators["eligible_trip_count"])


def aggregate_origin_destination_kpis(
    connection: duckdb.DuckDBPyConnection,
    denominators: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Aggregate all valid origin-destination zone pairs, retaining unknown IDs."""
    denominators = denominators or _citywide_denominators(connection)
    frame = connection.execute(
        """
        WITH base AS (
            SELECT
                CASE WHEN PULocationID IS NOT NULL AND pickup_zone IS NOT NULL THEN CAST(PULocationID AS INTEGER) ELSE -1 END AS pickup_zone_id,
                CASE WHEN PULocationID IS NOT NULL AND pickup_zone IS NOT NULL THEN pickup_zone ELSE 'Unknown spatial ID' END AS pickup_zone_name,
                CASE WHEN DOLocationID IS NOT NULL AND dropoff_zone IS NOT NULL THEN CAST(DOLocationID AS INTEGER) ELSE -1 END AS dropoff_zone_id,
                CASE WHEN DOLocationID IS NOT NULL AND dropoff_zone IS NOT NULL THEN dropoff_zone ELSE 'Unknown spatial ID' END AS dropoff_zone_name,
                (PULocationID IS NOT NULL AND pickup_zone IS NOT NULL AND DOLocationID IS NOT NULL AND dropoff_zone IS NOT NULL) AS known_pair,
                revenue_eligible,
                fare_amount,
                total_amount,
                trip_distance,
                trip_duration_minutes,
                is_refund_or_reversal
            FROM all_trips
            WHERE valid_pickup_2024
        )
        SELECT
            pickup_zone_id,
            pickup_zone_name,
            dropoff_zone_id,
            dropoff_zone_name,
            known_pair,
            COUNT(*) AS eligible_trip_count,
            COUNT(*) FILTER (WHERE revenue_eligible) AS revenue_eligible_trip_count,
            SUM(CASE WHEN revenue_eligible AND total_amount > 0 THEN total_amount ELSE 0 END) AS gross_positive_recorded_amount,
            SUM(CASE WHEN revenue_eligible AND total_amount < 0 THEN total_amount ELSE 0 END) AS negative_transaction_adjustments,
            SUM(CASE WHEN revenue_eligible THEN total_amount ELSE 0 END) AS net_recorded_transaction_amount,
            AVG(fare_amount) FILTER (WHERE revenue_eligible AND fare_amount IS NOT NULL) AS average_fare,
            AVG(total_amount) FILTER (WHERE revenue_eligible AND total_amount IS NOT NULL) AS average_total_amount_per_eligible_trip,
            AVG(trip_distance) FILTER (WHERE trip_distance IS NOT NULL) AS average_trip_distance_miles,
            AVG(trip_duration_minutes) FILTER (WHERE trip_duration_minutes > 0) AS average_trip_duration_minutes,
            COUNT(*) FILTER (WHERE revenue_eligible AND total_amount < 0) AS negative_transaction_count,
            COUNT(*) FILTER (WHERE revenue_eligible AND is_refund_or_reversal) AS refund_or_reversal_candidate_count
        FROM base
        GROUP BY pickup_zone_id, pickup_zone_name, dropoff_zone_id, dropoff_zone_name, known_pair
        ORDER BY known_pair DESC, eligible_trip_count DESC, pickup_zone_id, dropoff_zone_id
        """
    ).fetchdf()
    frame["demand_share"] = frame["eligible_trip_count"] / denominators["eligible_trip_count"] if denominators["eligible_trip_count"] else 0.0
    frame["revenue_share"] = frame["net_recorded_transaction_amount"] / denominators["net_recorded_transaction_amount"] if denominators["net_recorded_transaction_amount"] else 0.0
    return frame


def compute_reconciliation(
    denominators: Mapping[str, float],
    pickup_zone_kpis: pd.DataFrame,
    dropoff_zone_kpis: pd.DataFrame,
    borough_kpis: pd.DataFrame,
    origin_destination_kpis: pd.DataFrame,
) -> dict[str, Any]:
    """Reconcile grouped counts, shares, and transaction amounts to citywide totals."""
    pickup_known = pickup_zone_kpis[pickup_zone_kpis["known_spatial"]]
    dropoff_known = dropoff_zone_kpis[dropoff_zone_kpis["known_spatial"]]
    pickup_unknown = pickup_zone_kpis[~pickup_zone_kpis["known_spatial"]]
    dropoff_unknown = dropoff_zone_kpis[~dropoff_zone_kpis["known_spatial"]]
    pickup_citywide = float(pickup_zone_kpis["eligible_trip_count"].sum())
    pickup_revenue_count = float(pickup_zone_kpis["revenue_eligible_trip_count"].sum())
    pickup_net = float(pickup_zone_kpis["net_recorded_transaction_amount"].sum())
    pickup_gross = float(pickup_zone_kpis["gross_positive_recorded_amount"].sum())
    pickup_negative = float(pickup_zone_kpis["negative_transaction_adjustments"].sum())
    known_pair = origin_destination_kpis[origin_destination_kpis["known_pair"]]
    borough_known = borough_kpis[borough_kpis["known_spatial"]]

    def close(left: float, right: float, tolerance: float = 0.01) -> bool:
        """Compare two reconciliation values within an absolute tolerance."""
        return abs(left - right) <= tolerance

    citywide = denominators["eligible_trip_count"]
    net = denominators["net_recorded_transaction_amount"]
    return {
        "citywide_eligible_trip_count": int(citywide),
        "citywide_revenue_eligible_trip_count": int(denominators["revenue_eligible_trip_count"]),
        "known_pickup_zone_trip_count": int(pickup_known["eligible_trip_count"].sum()),
        "unknown_pickup_zone_trip_count": int(pickup_unknown["eligible_trip_count"].sum()),
        "known_dropoff_zone_trip_count": int(dropoff_known["eligible_trip_count"].sum()),
        "unknown_dropoff_zone_trip_count": int(dropoff_unknown["eligible_trip_count"].sum()),
        "pickup_zone_count_reconciles_to_citywide": close(pickup_citywide, citywide),
        "pickup_zone_known_plus_unknown_reconciles": close(float(pickup_known["eligible_trip_count"].sum() + pickup_unknown["eligible_trip_count"].sum()), citywide),
        "dropoff_zone_known_plus_unknown_reconciles": close(float(dropoff_known["eligible_trip_count"].sum() + dropoff_unknown["eligible_trip_count"].sum()), citywide),
        "pickup_zone_revenue_count_reconciles": close(pickup_revenue_count, denominators["revenue_eligible_trip_count"]),
        "pickup_zone_net_amount_reconciles": close(pickup_net, net),
        "pickup_zone_gross_plus_negative_equals_net": close(pickup_gross + pickup_negative, pickup_net),
        "pickup_zone_demand_share_sum": float(pickup_zone_kpis["demand_share"].sum()),
        "pickup_zone_revenue_share_sum": float(pickup_zone_kpis["revenue_share"].sum()),
        "known_pickup_zone_demand_share": float(pickup_known["demand_share"].sum() / 1.0),
        "known_pickup_zone_revenue_share": float(pickup_known["revenue_share"].sum()),
        "known_pair_trip_count": int(known_pair["eligible_trip_count"].sum()),
        "unknown_pair_trip_count": int(origin_destination_kpis.loc[~origin_destination_kpis["known_pair"], "eligible_trip_count"].sum()),
        "origin_destination_known_plus_unknown_reconciles": close(float(origin_destination_kpis["eligible_trip_count"].sum()), citywide),
        "known_pickup_borough_trip_count": int(borough_known.loc[borough_known["zone_role"] == "pickup", "eligible_trip_count"].sum()),
        "known_dropoff_borough_trip_count": int(borough_known.loc[borough_known["zone_role"] == "dropoff", "eligible_trip_count"].sum()),
        "geometry_eligible_trip_count": int(denominators["spatial_eligible_trip_count"]),
        "pickup_geometry_match_trip_count": int(denominators["pickup_geometry_match_trip_count"]),
        "dropoff_geometry_match_trip_count": int(denominators["dropoff_geometry_match_trip_count"]),
        "fare_prediction_eligible_trip_count": int(denominators["fare_prediction_eligible_trip_count"]),
        "demand_share_reconciles": close(float(pickup_zone_kpis["demand_share"].sum()), 1.0, 1e-9),
        "revenue_share_reconciles": close(float(pickup_zone_kpis["revenue_share"].sum()), 1.0, 1e-9),
        "citywide_net_recorded_transaction_amount": net,
        "citywide_gross_positive_recorded_amount": denominators["gross_positive_recorded_amount"],
        "citywide_negative_transaction_adjustments": denominators["negative_transaction_adjustments"],
    }


def top_results(
    pickup_zone_kpis: pd.DataFrame,
    origin_destination_kpis: pd.DataFrame,
    hourly_kpis: pd.DataFrame,
    monthly_kpis: pd.DataFrame,
) -> dict[str, Any]:
    """Calculate requested rankings and peak-period summaries from grouped frames."""
    known_zones = pickup_zone_kpis[(pickup_zone_kpis["known_spatial"]) & (pickup_zone_kpis["zone_id"] > 0)]
    top_demand = known_zones.sort_values("eligible_trip_count", ascending=False).head(10)
    top_revenue = known_zones.sort_values("net_recorded_transaction_amount", ascending=False).head(10)
    top_average_fare = known_zones[
        known_zones["revenue_eligible_trip_count"] >= MIN_TOP_AVG_FARE_TRIPS
    ].sort_values("average_fare", ascending=False).head(10)
    known_pairs = origin_destination_kpis[origin_destination_kpis["known_pair"]]
    top_pairs = known_pairs.sort_values("eligible_trip_count", ascending=False).head(10)
    hour_totals = hourly_kpis.groupby("pickup_hour", as_index=False)["eligible_trip_count"].sum().sort_values(
        "eligible_trip_count", ascending=False
    )
    weekday_totals = hourly_kpis.groupby(["pickup_weekday", "weekday_name"], as_index=False)["eligible_trip_count"].sum().sort_values(
        "eligible_trip_count", ascending=False
    )
    weekend_totals = hourly_kpis.groupby("is_weekend", as_index=False)["eligible_trip_count"].sum().sort_values(
        "eligible_trip_count", ascending=False
    )
    top10_demand_share = float(top_demand["demand_share"].sum())
    top10_known_share = float(top_demand["known_spatial_demand_share"].sum())
    peak_month = monthly_kpis.sort_values("eligible_trip_count", ascending=False).head(1)
    return {
        "minimum_trip_count_for_top_average_fare": MIN_TOP_AVG_FARE_TRIPS,
        "top_10_pickup_zones_by_demand": _records(top_demand),
        "top_10_pickup_zones_by_recorded_revenue": _records(top_revenue),
        "top_10_pickup_zones_by_average_fare": _records(top_average_fare),
        "top_10_origin_destination_pairs": _records(top_pairs),
        "peak_hours_by_total_demand": _records(hour_totals.head(5)),
        "peak_weekdays_by_total_demand": _records(weekday_totals.head(7)),
        "weekday_weekend_demand": _records(weekend_totals),
        "peak_month_by_total_demand": _records(peak_month),
        "top_10_cumulative_demand_share_citywide": top10_demand_share,
        "top_10_cumulative_demand_share_known_pickup_zones": top10_known_share,
        "top_10_zones_capture_percent_citywide": top10_demand_share * 100.0,
        "top_10_zones_capture_percent_known_pickup_zones": top10_known_share * 100.0,
    }


def build_business_findings(
    pickup_zone_kpis: pd.DataFrame,
    monthly_kpis: pd.DataFrame,
    hourly_kpis: pd.DataFrame,
    rankings: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute reproducible descriptive findings used by the notebook and report."""
    known = pickup_zone_kpis[pickup_zone_kpis["known_spatial"]].copy()
    demand_names = {row["zone_id"] for row in rankings["top_10_pickup_zones_by_demand"]}
    revenue_names = {row["zone_id"] for row in rankings["top_10_pickup_zones_by_recorded_revenue"]}
    airport = known[known["zone_name"].str.contains("Airport", case=False, na=False)]
    central = known[known["zone_name"].isin(CENTRAL_MANHATTAN_ZONE_NAMES)]

    def weighted_average(frame: pd.DataFrame, value_column: str, weight_column: str) -> float | None:
        """Calculate a weighted mean or return None when weights are empty."""
        weights = frame[weight_column].sum()
        if not weights:
            return None
        return float((frame[value_column] * frame[weight_column]).sum() / weights)

    weekday = sum(row["eligible_trip_count"] for row in rankings["weekday_weekend_demand"] if not row["is_weekend"])
    weekend = sum(row["eligible_trip_count"] for row in rankings["weekday_weekend_demand"] if row["is_weekend"])
    return {
        "demand_revenue_top10_overlap_count": len(demand_names & revenue_names),
        "demand_revenue_top10_overlap_zone_ids": sorted(demand_names & revenue_names),
        "airport_zone_proxy": "All known pickup zones whose official lookup label contains 'Airport'.",
        "airport_zone_count": int(len(airport)),
        "airport_trip_count": int(airport["eligible_trip_count"].sum()),
        "airport_demand_share": float(airport["demand_share"].sum()),
        "airport_net_recorded_amount": float(airport["net_recorded_transaction_amount"].sum()),
        "airport_average_total_amount_weighted": weighted_average(airport, "average_total_amount_per_eligible_trip", "revenue_eligible_trip_count"),
        "airport_average_trip_distance_weighted": weighted_average(airport, "average_trip_distance_miles", "eligible_trip_count"),
        "central_manhattan_proxy_zone_names": sorted(CENTRAL_MANHATTAN_ZONE_NAMES),
        "central_manhattan_trip_count": int(central["eligible_trip_count"].sum()),
        "central_manhattan_demand_share": float(central["demand_share"].sum()),
        "central_manhattan_net_recorded_amount": float(central["net_recorded_transaction_amount"].sum()),
        "central_manhattan_average_total_amount_weighted": weighted_average(central, "average_total_amount_per_eligible_trip", "revenue_eligible_trip_count"),
        "central_manhattan_average_trip_distance_weighted": weighted_average(central, "average_trip_distance_miles", "eligible_trip_count"),
        "weekday_trip_count": int(weekday),
        "weekend_trip_count": int(weekend),
        "weekday_demand_share": float(weekday / (weekday + weekend)) if weekday + weekend else 0.0,
        "weekend_demand_share": float(weekend / (weekday + weekend)) if weekday + weekend else 0.0,
        "highest_demand_month": _records(monthly_kpis.nlargest(1, "eligible_trip_count")),
        "lowest_demand_month": _records(monthly_kpis.nsmallest(1, "eligible_trip_count")),
        "highest_demand_hour": _records(hourly_kpis.groupby("pickup_hour", as_index=False)["eligible_trip_count"].sum().nlargest(1, "eligible_trip_count")),
    }


def build_demand_concentration(pickup_zone_kpis: pd.DataFrame) -> pd.DataFrame:
    """Create a ranked known-pickup-zone concentration curve."""
    known = pickup_zone_kpis[(pickup_zone_kpis["known_spatial"]) & (pickup_zone_kpis["zone_id"] > 0)].copy()
    known = known.sort_values(["eligible_trip_count", "zone_id"], ascending=[False, True]).reset_index(drop=True)
    known.insert(0, "demand_rank", range(1, len(known) + 1))
    known["cumulative_demand_share_citywide"] = known["demand_share"].cumsum()
    known["cumulative_demand_share_known_pickup_zones"] = known["known_spatial_demand_share"].cumsum()
    return known[
        [
            "demand_rank",
            "zone_id",
            "zone_name",
            "borough",
            "eligible_trip_count",
            "demand_share",
            "known_spatial_demand_share",
            "cumulative_demand_share_citywide",
            "cumulative_demand_share_known_pickup_zones",
        ]
    ]


def _save_figure(figure: go.Figure, filename: str) -> Path:
    """Save a compact Plotly JSON figure specification for dashboard reuse."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / filename
    pio.write_json(figure, path, pretty=False)
    return path


def _bar_figure(frame: pd.DataFrame, value_column: str, title: str, x_title: str, filename: str) -> Path:
    """Build and save a horizontal Plotly ranking chart."""
    ordered = frame.sort_values(value_column, ascending=True)
    labels = ordered["zone_name"].astype(str)
    figure = go.Figure(
        go.Bar(
            x=ordered[value_column],
            y=labels,
            orientation="h",
            marker_color="#1f77b4",
            customdata=ordered[["zone_id", "borough", "eligible_trip_count"]],
            hovertemplate="%{y}<br>Value: %{x:,.2f}<br>Zone ID: %{customdata[0]}<br>Borough: %{customdata[1]}<br>Trips: %{customdata[2]:,}<extra></extra>",
        )
    )
    figure.update_layout(title=title, xaxis_title=x_title, yaxis_title="Pickup zone", template="plotly_white", margin={"l": 180, "r": 30, "t": 70, "b": 60})
    return _save_figure(figure, filename)


def _choropleth_figure(zone_frame: pd.DataFrame, metric: str, title: str, colorbar_title: str, filename: str, geometry_path: Path) -> Path:
    """Build and save an offline Plotly choropleth from official taxi geometries."""
    geometry = gpd.read_file(geometry_path)
    if geometry.crs is None:
        raise ValueError("Taxi-zone geometry has no CRS; refusing to create a potentially mislocated map.")
    geometry = geometry.to_crs("EPSG:4326")
    geometry["LocationID"] = geometry["LocationID"].astype(int)
    known = zone_frame[(zone_frame["known_spatial"]) & (zone_frame["zone_id"] > 0)].copy()
    known["zone_id"] = known["zone_id"].astype(int)
    geojson = json.loads(geometry[["LocationID", "geometry"]].to_json())
    figure = go.Figure(
        go.Choropleth(
            geojson=geojson,
            locations=known["zone_id"],
            z=known[metric],
            featureidkey="properties.LocationID",
            text=known["zone_name"],
            customdata=known[["zone_id", "zone_name", "borough", "eligible_trip_count"]],
            colorscale="Viridis",
            colorbar={"title": colorbar_title},
            hovertemplate="%{text}<br>Zone ID: %{customdata[0]}<br>Borough: %{customdata[2]}<br>Value: %{z:,.2f}<br>Trips: %{customdata[3]:,}<extra></extra>",
        )
    )
    figure.update_geos(fitbounds="locations", visible=False, projection_type="mercator")
    figure.update_layout(title=title, template="plotly_white", margin={"l": 10, "r": 10, "t": 70, "b": 10})
    return _save_figure(figure, filename)


def create_visualizations(
    pickup_zone_kpis: pd.DataFrame,
    monthly_kpis: pd.DataFrame,
    hourly_kpis: pd.DataFrame,
    origin_destination_kpis: pd.DataFrame,
    *,
    geometry_path: Path = GEOMETRY_PATH,
) -> dict[str, str]:
    """Create the eight requested Plotly visualization specifications."""
    known_zones = pickup_zone_kpis[(pickup_zone_kpis["known_spatial"]) & (pickup_zone_kpis["zone_id"] > 0)]
    top_demand = known_zones.nlargest(10, "eligible_trip_count")
    top_revenue = known_zones.nlargest(10, "net_recorded_transaction_amount")
    known_pairs = origin_destination_kpis[origin_destination_kpis["known_pair"]]
    top_pairs = known_pairs.nlargest(10, "eligible_trip_count").copy()

    paths = {
        "top_10_pickup_zones_by_trip_volume": str(_bar_figure(top_demand, "eligible_trip_count", "Top 10 Pickup Zones by Trip Volume", "Eligible trips", "top10_pickup_zones_by_trip_volume.json")),
        "top_10_pickup_zones_by_recorded_revenue": str(_bar_figure(top_revenue, "net_recorded_transaction_amount", "Top 10 Pickup Zones by Net Recorded Transaction Amount", "Net recorded USD", "top10_pickup_zones_by_recorded_revenue.json")),
        "pickup_demand_choropleth": str(_choropleth_figure(pickup_zone_kpis, "eligible_trip_count", "Pickup Demand by Taxi Zone", "Eligible trips", "pickup_demand_choropleth.json", geometry_path)),
        "pickup_revenue_choropleth": str(_choropleth_figure(pickup_zone_kpis, "net_recorded_transaction_amount", "Net Recorded Transaction Amount by Pickup Zone", "Net recorded USD", "pickup_revenue_choropleth.json", geometry_path)),
        "demand_vs_revenue_per_trip": "",
        "hour_by_weekday_demand_heatmap": "",
        "monthly_demand_and_revenue_trends": "",
        "top_origin_destination_pairs": "",
    }

    revenue_per_trip = known_zones.copy()
    revenue_per_trip["recorded_revenue_per_revenue_trip"] = revenue_per_trip["net_recorded_transaction_amount"] / revenue_per_trip["revenue_eligible_trip_count"].where(revenue_per_trip["revenue_eligible_trip_count"] != 0)
    scatter = go.Figure(
        go.Scatter(
            x=revenue_per_trip["eligible_trip_count"],
            y=revenue_per_trip["recorded_revenue_per_revenue_trip"],
            mode="markers",
            marker={"size": 9, "color": revenue_per_trip["average_fare"], "colorscale": "Viridis", "showscale": True, "colorbar": {"title": "Average fare USD"}},
            text=revenue_per_trip["zone_name"],
            customdata=revenue_per_trip[["zone_id", "borough"]],
            hovertemplate="%{text}<br>Demand: %{x:,}<br>Net revenue per revenue trip: $%{y:.2f}<br>Zone ID: %{customdata[0]}<br>Borough: %{customdata[1]}<extra></extra>",
        )
    )
    scatter.update_layout(title="Pickup-Zone Demand versus Net Recorded Revenue per Revenue-Eligible Trip", xaxis_title="Eligible trips", yaxis_title="Net recorded USD per revenue-eligible trip", template="plotly_white")
    paths["demand_vs_revenue_per_trip"] = str(_save_figure(scatter, "demand_vs_revenue_per_trip.json"))

    heatmap = hourly_kpis.pivot(index="weekday_name", columns="pickup_hour", values="eligible_trip_count").reindex(
        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    )
    heatmap_figure = go.Figure(go.Heatmap(z=heatmap.values, x=list(heatmap.columns), y=list(heatmap.index), colorscale="YlOrRd", colorbar={"title": "Trips"}, hovertemplate="%{y}, hour %{x}: %{z:,} trips<extra></extra>"))
    heatmap_figure.update_layout(title="Hourly Pickup Demand by Day of Week", xaxis_title="Pickup hour", yaxis_title="Pickup weekday", template="plotly_white")
    paths["hour_by_weekday_demand_heatmap"] = str(_save_figure(heatmap_figure, "hour_by_weekday_demand_heatmap.json"))

    monthly_figure = go.Figure()
    monthly_figure.add_trace(go.Scatter(x=monthly_kpis["month_name"], y=monthly_kpis["eligible_trip_count"], mode="lines+markers", name="Eligible trips", yaxis="y"))
    monthly_figure.add_trace(go.Scatter(x=monthly_kpis["month_name"], y=monthly_kpis["net_recorded_transaction_amount"], mode="lines+markers", name="Net recorded USD", yaxis="y2"))
    monthly_figure.update_layout(title="Monthly Demand and Net Recorded Transaction Amount", xaxis_title="Pickup month", yaxis={"title": "Eligible trips"}, yaxis2={"title": "Net recorded USD", "overlaying": "y", "side": "right"}, template="plotly_white")
    paths["monthly_demand_and_revenue_trends"] = str(_save_figure(monthly_figure, "monthly_demand_and_revenue_trends.json"))

    pair_plot = top_pairs.sort_values("eligible_trip_count", ascending=True)
    pair_labels = pair_plot["pickup_zone_name"] + " → " + pair_plot["dropoff_zone_name"]
    pair_figure = go.Figure(go.Bar(x=pair_plot["eligible_trip_count"], y=pair_labels, orientation="h", marker_color="#ff7f0e", hovertemplate="%{y}<br>Trips: %{x:,}<extra></extra>"))
    pair_figure.update_layout(title="Top Origin-Destination Pairs by Trip Volume", xaxis_title="Eligible trips", yaxis_title="Origin → destination", template="plotly_white", margin={"l": 260, "r": 30, "t": 70, "b": 60})
    paths["top_origin_destination_pairs"] = str(_save_figure(pair_figure, "top_origin_destination_pairs.json"))
    return paths


def _write_csv(frame: pd.DataFrame, filename: str) -> Path:
    """Write a small grouped table under results/aggregation."""
    AGGREGATION_DIR.mkdir(parents=True, exist_ok=True)
    path = AGGREGATION_DIR / filename
    frame.to_csv(path, index=False)
    return path


def run_sprint3(*, ensure_sprint2: bool = True, geometry_path: Path = GEOMETRY_PATH) -> dict[str, Any]:
    """Run Sprint 3 aggregation, reconciliation, reporting, and visualization generation."""
    started = time.perf_counter()
    started_at = datetime.now(UTC)
    stages: dict[str, float] = {}
    raw_paths = sprint2._raw_trip_paths()
    raw_fingerprints_before = sprint2._source_fingerprints(raw_paths)
    start_budget = sprint2.assert_resource_budget(
        reserve_bytes=sprint2.MAX_DUCKDB_TEMP_BYTES + OUTPUT_RESERVE_BYTES,
        context="Sprint 3 startup",
    )
    if ensure_sprint2 and not sprint2.VIEW_DATABASE.exists():
        LOGGER.info("Sprint 2 persisted views are absent; creating the cached feature/view layer first.")
        sprint2.run_sprint2()
    if not sprint2.VIEW_DATABASE.exists():
        raise FileNotFoundError("Sprint 2 analysis_views.duckdb is absent.")

    run_temp_dir = sprint2.TEMP_DIR / f"sprint3-run-{os.getpid()}-{uuid.uuid4().hex}"
    connection = sprint2.connect_duckdb(str(sprint2.VIEW_DATABASE), temp_dir=run_temp_dir)
    successful = False
    cleanup: dict[str, Any] = {"temporary_directory": str(run_temp_dir), "removed_paths": [], "removed_bytes": 0, "removed_gib": 0.0}
    try:
        _ensure_all_trips(connection)
        stages["preflight"] = time.perf_counter() - started
        denominators = _citywide_denominators(connection)
        stages["denominators"] = time.perf_counter() - started - stages["preflight"]
        pickup_zone_kpis = aggregate_zone_kpis(connection, "pickup")
        dropoff_zone_kpis = aggregate_zone_kpis(connection, "dropoff")
        borough_kpis = aggregate_borough_kpis(connection)
        monthly_kpis = aggregate_monthly_kpis(connection, denominators)
        hourly_kpis = aggregate_hourly_kpis(connection, denominators)
        origin_destination_kpis = aggregate_origin_destination_kpis(connection, denominators)
        stages["aggregations"] = time.perf_counter() - started - sum(stages.values())
        concentration = build_demand_concentration(pickup_zone_kpis)
        reconciliation = compute_reconciliation(denominators, pickup_zone_kpis, dropoff_zone_kpis, borough_kpis, origin_destination_kpis)
        rankings = top_results(pickup_zone_kpis, origin_destination_kpis, hourly_kpis, monthly_kpis)
        findings = build_business_findings(pickup_zone_kpis, monthly_kpis, hourly_kpis, rankings)
        csv_paths = {
            "zone_kpis": str(_write_csv(pd.concat([pickup_zone_kpis, dropoff_zone_kpis], ignore_index=True), "zone_kpis.csv")),
            "borough_kpis": str(_write_csv(borough_kpis, "borough_kpis.csv")),
            "monthly_kpis": str(_write_csv(monthly_kpis, "monthly_kpis.csv")),
            "hourly_kpis": str(_write_csv(hourly_kpis, "hourly_kpis.csv")),
            "origin_destination_kpis": str(_write_csv(origin_destination_kpis, "origin_destination_kpis.csv")),
            "demand_concentration": str(_write_csv(concentration, "demand_concentration.csv")),
        }
        report = {
            "pipeline": "sprint3_aggregation",
            "research_question": "Which NYC taxi zones generate the highest demand and recorded revenue, and how does their commercial performance vary across space and time?",
            "group_by_operations": [
                "pickup taxi zone",
                "dropoff taxi zone",
                "pickup and dropoff borough",
                "pickup month",
                "pickup ISO day of week",
                "pickup hour of day",
                "weekday versus weekend",
                "pickup and dropoff zone pair",
            ],
            "indicator_definitions": INDICATOR_DEFINITIONS,
            "eligibility_counts": {key: int(value) for key, value in denominators.items() if key.endswith("count")},
            "unknown_spatial_impact": {
                "unknown_pickup_zone_trips": int(denominators["unknown_pickup_zone_trip_count"]),
                "unknown_pickup_zone_share": denominators["unknown_pickup_zone_trip_count"] / denominators["eligible_trip_count"] if denominators["eligible_trip_count"] else 0.0,
                "unknown_dropoff_zone_trips": int(denominators["unknown_dropoff_zone_trip_count"]),
                "unknown_dropoff_zone_share": denominators["unknown_dropoff_zone_trip_count"] / denominators["eligible_trip_count"] if denominators["eligible_trip_count"] else 0.0,
                "unknown_pickup_net_recorded_amount": float(pickup_zone_kpis.loc[~pickup_zone_kpis["known_spatial"], "net_recorded_transaction_amount"].sum()),
                "unknown_pickup_revenue_share": float(pickup_zone_kpis.loc[~pickup_zone_kpis["known_spatial"], "revenue_share"].sum()),
            },
            "rankings_and_peaks": rankings,
            "business_findings": findings,
            "reconciliation": reconciliation,
            "csv_paths": csv_paths,
            "visualization_paths": {},
            "geometry": {
                "source": str(geometry_path),
                "source_crs": str(gpd.read_file(geometry_path).crs),
                "map_crs": "EPSG:4326",
                "polygon_count": int(len(gpd.read_file(geometry_path))),
            },
            "limitations": [
                "Recorded total_amount is not driver income or profit.",
                "Unknown spatial IDs are retained in citywide totals and explicit unknown groups, but cannot be assigned to a named taxi-zone polygon.",
                "The data is descriptive and observational; rankings do not establish causal drivers of demand or revenue.",
                "Pickup timestamps are interpreted as supplied by TLC; no unsupported timezone or daylight-saving adjustment is introduced.",
                "Average fare rankings require at least 1,000 revenue-eligible trips to reduce small-sample instability; this threshold is a reporting choice, not a statistical guarantee.",
            ],
        }
        figure_paths = create_visualizations(pickup_zone_kpis, monthly_kpis, hourly_kpis, origin_destination_kpis, geometry_path=geometry_path)
        report["visualization_paths"] = figure_paths
        _write_json(AGGREGATION_REPORT, report)
        stages["outputs"] = time.perf_counter() - started - sum(stages.values())
        successful = True
    finally:
        connection.close()
        if successful:
            cleanup = sprint2.cleanup_pipeline_temporary_files(run_temp_dir)

    raw_fingerprints_after = sprint2._source_fingerprints(raw_paths)
    end_budget = sprint2.resource_budget_snapshot()
    execution = {
        "pipeline": "sprint3_aggregation",
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "wall_time_seconds": time.perf_counter() - started,
        "stage_seconds": stages,
        "max_rss_mb_process": _max_rss_mb(),
        "start_resource_budget": start_budget,
        "end_resource_budget": end_budget,
        "duckdb_memory_limit": sprint2.MAX_DUCKDB_MEMORY,
        "duckdb_temp_directory_limit": sprint2.MAX_DUCKDB_TEMP_SIZE,
        "duckdb_threads": 2,
        "temporary_cleanup": cleanup,
        "raw_files_unchanged": raw_fingerprints_before == raw_fingerprints_after,
        "raw_sha256_before": raw_fingerprints_before,
        "raw_sha256_after": raw_fingerprints_after,
        "aggregation_report": str(AGGREGATION_REPORT),
    }
    _write_json(EXECUTION_REPORT, execution)
    report["execution"] = execution
    return {
        "denominators": denominators,
        "pickup_zone_kpis": pickup_zone_kpis,
        "dropoff_zone_kpis": dropoff_zone_kpis,
        "borough_kpis": borough_kpis,
        "monthly_kpis": monthly_kpis,
        "hourly_kpis": hourly_kpis,
        "origin_destination_kpis": origin_destination_kpis,
        "demand_concentration": concentration,
        "rankings": rankings,
        "reconciliation": reconciliation,
        "report": report,
        "execution": execution,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run Sprint 3 from the command line and print a compact JSON summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-ensure-sprint2", action="store_true", help="Fail instead of creating missing Sprint 2 views.")
    args = parser.parse_args(argv)
    summary = run_sprint3(ensure_sprint2=not args.no_ensure_sprint2)
    print(json.dumps({"execution": summary["execution"], "reconciliation": summary["reconciliation"], "rankings": summary["rankings"]}, indent=2, default=_json_default, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
