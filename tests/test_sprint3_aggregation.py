"""Synthetic contract tests for Sprint 3 grouped analytics.

The tests use a few rows only.  They validate SQL aggregation semantics and
never replace the full-data execution or its empirical results.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

import sprint3_aggregation as agg


def _fixture_frame() -> pd.DataFrame:
    rows = [
        {
            "PULocationID": 1,
            "DOLocationID": 2,
            "pickup_zone": "Zone A",
            "dropoff_zone": "Zone B",
            "pickup_borough": "Manhattan",
            "dropoff_borough": "Queens",
            "valid_pickup_2024": True,
            "demand_eligible": True,
            "revenue_eligible": True,
            "fare_prediction_eligible": True,
            "spatial_eligible": True,
            "pickup_month": 1,
            "pickup_weekday": 1,
            "pickup_hour": 10,
            "is_weekend": False,
            "fare_amount": 10.0,
            "total_amount": 12.0,
            "trip_distance": 2.0,
            "trip_duration_minutes": 30.0,
            "is_refund_or_reversal": False,
        },
        {
            "PULocationID": 1,
            "DOLocationID": 2,
            "pickup_zone": "Zone A",
            "dropoff_zone": "Zone B",
            "pickup_borough": "Manhattan",
            "dropoff_borough": "Queens",
            "valid_pickup_2024": True,
            "demand_eligible": True,
            "revenue_eligible": True,
            "fare_prediction_eligible": True,
            "spatial_eligible": True,
            "pickup_month": 1,
            "pickup_weekday": 1,
            "pickup_hour": 11,
            "is_weekend": False,
            "fare_amount": 20.0,
            "total_amount": 22.0,
            "trip_distance": 4.0,
            "trip_duration_minutes": 60.0,
            "is_refund_or_reversal": False,
        },
        {
            "PULocationID": 999,
            "DOLocationID": 2,
            "pickup_zone": None,
            "dropoff_zone": "Zone B",
            "pickup_borough": None,
            "dropoff_borough": "Queens",
            "valid_pickup_2024": True,
            "demand_eligible": False,
            "revenue_eligible": True,
            "fare_prediction_eligible": False,
            "spatial_eligible": False,
            "pickup_month": 1,
            "pickup_weekday": 1,
            "pickup_hour": 12,
            "is_weekend": False,
            "fare_amount": 5.0,
            "total_amount": -5.0,
            "trip_distance": 1.0,
            "trip_duration_minutes": 10.0,
            "is_refund_or_reversal": True,
        },
        {
            "PULocationID": 2,
            "DOLocationID": 999,
            "pickup_zone": "Zone B",
            "dropoff_zone": None,
            "pickup_borough": "Queens",
            "dropoff_borough": None,
            "valid_pickup_2024": True,
            "demand_eligible": True,
            "revenue_eligible": False,
            "fare_prediction_eligible": False,
            "spatial_eligible": False,
            "pickup_month": 1,
            "pickup_weekday": 6,
            "pickup_hour": 13,
            "is_weekend": True,
            "fare_amount": None,
            "total_amount": None,
            "trip_distance": 0.0,
            "trip_duration_minutes": 0.0,
            "is_refund_or_reversal": False,
        },
        {
            "PULocationID": 1,
            "DOLocationID": 2,
            "pickup_zone": "Zone A",
            "dropoff_zone": "Zone B",
            "pickup_borough": "Manhattan",
            "dropoff_borough": "Queens",
            "valid_pickup_2024": False,
            "demand_eligible": False,
            "revenue_eligible": False,
            "fare_prediction_eligible": False,
            "spatial_eligible": False,
            "pickup_month": 12,
            "pickup_weekday": 7,
            "pickup_hour": 23,
            "is_weekend": True,
            "fare_amount": 99.0,
            "total_amount": 99.0,
            "trip_distance": 9.0,
            "trip_duration_minutes": 90.0,
            "is_refund_or_reversal": False,
        },
    ]
    frame = pd.DataFrame(rows)
    frame["pickup_spatial_covered"] = frame["pickup_zone"].notna()
    frame["dropoff_spatial_covered"] = frame["dropoff_zone"].notna()
    return frame


def _connection(tmp_path: Path) -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect()
    connection.execute("SET threads=1")
    connection.register("all_trips", _fixture_frame())
    return connection


def test_zone_aggregation_filters_invalid_pickups_and_keeps_unknown_group(tmp_path: Path) -> None:
    connection = _connection(tmp_path)
    try:
        frame = agg.aggregate_zone_kpis(connection, "pickup")
    finally:
        connection.close()
    assert int(frame["eligible_trip_count"].sum()) == 4
    assert int(frame.loc[frame["known_spatial"], "eligible_trip_count"].sum()) == 3
    unknown = frame.loc[~frame["known_spatial"]].iloc[0]
    assert unknown["zone_name"] == "Unknown spatial ID"
    assert int(unknown["eligible_trip_count"]) == 1
    assert int(frame["revenue_eligible_trip_count"].sum()) == 3


def test_weighted_average_and_negative_transaction_handling(tmp_path: Path) -> None:
    connection = _connection(tmp_path)
    try:
        frame = agg.aggregate_zone_kpis(connection, "pickup")
        denominators = agg._citywide_denominators(connection)
    finally:
        connection.close()
    known = frame[frame["known_spatial"]]
    # The citywide mean is weighted by 3 revenue trips, not the mean of zone means.
    weighted = (known["average_fare"] * known["revenue_eligible_trip_count"]).sum() + 5.0
    assert weighted / 3.0 == 35.0 / 3.0
    assert denominators["gross_positive_recorded_amount"] == 34.0
    assert denominators["negative_transaction_adjustments"] == -5.0
    assert denominators["net_recorded_transaction_amount"] == 29.0


def test_reconciliation_and_share_sums_include_unknown_spatial_rows(tmp_path: Path) -> None:
    connection = _connection(tmp_path)
    try:
        denominators = agg._citywide_denominators(connection)
        pickup = agg.aggregate_zone_kpis(connection, "pickup")
        dropoff = agg.aggregate_zone_kpis(connection, "dropoff")
        borough = agg.aggregate_borough_kpis(connection)
        pairs = agg.aggregate_origin_destination_kpis(connection, denominators)
    finally:
        connection.close()
    result = agg.compute_reconciliation(denominators, pickup, dropoff, borough, pairs)
    assert result["pickup_zone_count_reconciles_to_citywide"]
    assert result["pickup_zone_net_amount_reconciles"]
    assert result["pickup_zone_gross_plus_negative_equals_net"]
    assert result["demand_share_reconciles"]
    assert result["revenue_share_reconciles"]
    assert result["unknown_pickup_zone_trip_count"] == 1
    assert result["origin_destination_known_plus_unknown_reconciles"]


def test_ranking_and_peak_period_correctness(tmp_path: Path) -> None:
    connection = _connection(tmp_path)
    try:
        denominators = agg._citywide_denominators(connection)
        pickup = agg.aggregate_zone_kpis(connection, "pickup")
        pairs = agg.aggregate_origin_destination_kpis(connection, denominators)
        hourly = agg.aggregate_hourly_kpis(connection, denominators)
        monthly = agg.aggregate_monthly_kpis(connection, denominators)
    finally:
        connection.close()
    ranking = agg.top_results(pickup, pairs, hourly, monthly)
    assert ranking["top_10_pickup_zones_by_demand"][0]["zone_name"] == "Zone A"
    assert ranking["top_10_origin_destination_pairs"][0]["pickup_zone_name"] == "Zone A"
    assert ranking["peak_hours_by_total_demand"][0]["pickup_hour"] == 10
    assert ranking["top_10_cumulative_demand_share_citywide"] == 0.75


def test_geographic_join_contract_and_division_by_zero(tmp_path: Path) -> None:
    connection = _connection(tmp_path)
    try:
        frame = agg.aggregate_zone_kpis(connection, "pickup")
    finally:
        connection.close()
    assert set(frame.loc[frame["known_spatial"], "zone_id"]) == {1, 2}
    zero = frame.iloc[:1].copy()
    zero["eligible_trip_count"] = 0
    zero["revenue_eligible_trip_count"] = 0
    zero["net_recorded_transaction_amount"] = 0.0
    zero["known_spatial"] = True
    zero = agg._add_share_columns(zero)
    assert zero["demand_share"].iloc[0] == 0.0
    assert zero["revenue_share"].iloc[0] == 0.0


def test_indicator_definitions_cover_required_business_contract() -> None:
    required = {
        "total_eligible_trips",
        "gross_recorded_positive_transaction_amount",
        "negative_transaction_adjustments",
        "net_recorded_transaction_amount",
        "average_fare",
        "average_total_amount_per_eligible_trip",
        "average_trip_distance",
        "average_trip_duration",
        "demand_share",
        "revenue_share",
    }
    assert required == set(agg.INDICATOR_DEFINITIONS)
    for definition in agg.INDICATOR_DEFINITIONS.values():
        assert {"business_meaning", "formula", "units", "eligibility", "denominator", "interpretation", "limitations"}.issubset(definition)
