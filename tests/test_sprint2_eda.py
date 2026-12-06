"""Offline unit tests for the Sprint 2 transformation contracts.

These tests use tiny synthetic fixtures.  They do not use or alter the
official 41M-row data and are not presented as empirical findings.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import sprint2_eda as eda


def _base_row(**overrides):
    row = {
        "VendorID": 1,
        "tpep_pickup_datetime": "2024-01-01 10:00:00",
        "tpep_dropoff_datetime": "2024-01-01 10:30:00",
        "passenger_count": 1,
        "trip_distance": 2.0,
        "RatecodeID": 1,
        "store_and_fwd_flag": "N",
        "PULocationID": 1,
        "DOLocationID": 2,
        "payment_type": 1,
        "fare_amount": 10.0,
        "tip_amount": 2.0,
        "total_amount": 12.0,
    }
    row.update(overrides)
    return row


def test_date_filter_duration_distance_and_speed_contracts() -> None:
    assert eda.is_valid_pickup_2024("2024-06-01")
    assert not eda.is_valid_pickup_2024("2025-01-01")
    assert not eda.is_valid_pickup_2024(None)
    assert eda.duration_minutes("2024-01-01 00:00", "2024-01-01 00:15") == 15.0
    assert eda.miles_to_km(1.0) == eda.MILES_TO_KM
    assert eda.average_speed_kmh(15.0, 30.0) == 30.0


def test_missing_values_and_safe_division() -> None:
    assert pd.isna(eda.safe_divide(1, 0))
    assert pd.isna(eda.safe_divide(None, 1))
    assert pd.isna(eda.duration_minutes(None, "2024-01-01"))
    assert pd.isna(eda.average_speed_kmh(1.0, 0.0))
    flags = eda.derive_analysis_flags(
        _base_row(passenger_count=None, trip_distance=0.0),
        known_zone_ids={1, 2},
        spatial_zone_ids={1, 2},
    )
    assert flags["missing_passenger_count"]
    assert flags["nonpositive_distance"]
    assert not flags["invalid_passenger_count"]


def test_analysis_flags_capture_anomalies_without_global_deletion() -> None:
    flags = eda.derive_analysis_flags(
        _base_row(
            tpep_pickup_datetime="2025-01-01",
            tpep_dropoff_datetime="2024-01-01 09:00:00",
            trip_distance=150.0,
            fare_amount=-5.0,
            total_amount=-5.0,
            passenger_count=9,
            PULocationID=999,
        ),
        known_zone_ids={1, 2},
        spatial_zone_ids={1, 2},
    )
    assert flags["pickup_outside_2024"]
    assert flags["dropoff_before_pickup"]
    assert flags["implausible_distance"]
    assert flags["negative_fare"]
    assert flags["is_refund_or_reversal"]
    assert flags["invalid_passenger_count"]
    assert flags["unknown_pickup_zone"]
    assert not flags["fare_prediction_eligible"]


def test_geographic_lookup_join_is_many_to_one() -> None:
    frame = pd.DataFrame([_base_row()])
    lookup = pd.DataFrame(
        [
            [1, "Manhattan", "Zone 1", "Boro Zone"],
            [2, "Queens", "Zone 2", "Boro Zone"],
        ],
        columns=["LocationID", "Borough", "Zone", "service_zone"],
    )
    joined = eda.join_zone_lookup(frame, lookup)
    assert joined.loc[0, "pickup_borough"] == "Manhattan"
    assert joined.loc[0, "dropoff_borough"] == "Queens"


def test_fare_prediction_inputs_exclude_post_trip_leakage() -> None:
    inputs = set(eda.fare_prediction_feature_columns())
    assert not inputs.intersection(eda.LEAKAGE_COLUMNS)
    assert "fare_amount" not in inputs
    assert "trip_duration_minutes" not in inputs
    assert "trip_distance_km" not in inputs
    assert "tip_amount" not in inputs
    assert "total_amount" not in inputs


def test_cleaning_audit_distinguishes_independent_and_sequential_counts() -> None:
    independent = {rule["flag"]: 0 for rule in eda.CLEANING_RULES}
    independent["negative_fare"] = 3
    sequential = {rule["flag"]: 10 for rule in eda.CLEANING_RULES}
    sequential["negative_fare"] = 7
    audit = eda.build_cleaning_audit(10, independent, sequential)
    negative = audit.loc[audit["rule_name"] == "negative_fare"].iloc[0]
    assert negative["affected_records_independent"] == 3
    assert negative["records_remaining_after_sequential_rule"] == 7
    assert bool(negative["raw_rows_preserved"])


def test_resource_contract_has_explicit_disk_memory_and_spill_limits(tmp_path: Path) -> None:
    marker = tmp_path / "small-file.bin"
    marker.write_bytes(b"fixture")
    snapshot = eda.assert_resource_budget(project_root=tmp_path)
    assert snapshot["project_disk_budget_gib"] == 15.0
    assert snapshot["duckdb_memory_limit"] == "3GB"
    assert snapshot["duckdb_temp_directory_limit"] == "5GB"
    with pytest.raises(RuntimeError, match="15 GiB project limit"):
        eda.assert_resource_budget(
            project_root=tmp_path,
            reserve_bytes=eda.MAX_PROJECT_DISK_BYTES,
            context="synthetic budget test",
        )


def test_processed_schema_contains_raw_fields_features_and_flags(tmp_path: Path) -> None:
    frame = pd.DataFrame([_base_row()])
    frame["tpep_pickup_datetime"] = pd.to_datetime(frame["tpep_pickup_datetime"])
    frame["tpep_dropoff_datetime"] = pd.to_datetime(frame["tpep_dropoff_datetime"])
    raw_path = tmp_path / "synthetic.parquet"
    frame.to_parquet(raw_path, index=False)
    con = eda.connect_duckdb()
    spatial = pd.DataFrame({"LocationID": [1, 2]}).astype({"LocationID": "int64"})
    lookup = pd.DataFrame(
        [[1, "Manhattan", "Zone 1", "Boro Zone"], [2, "Queens", "Zone 2", "Boro Zone"]],
        columns=["LocationID", "Borough", "Zone", "service_zone"],
    )
    con.register("taxi_zone_lookup", lookup)
    con.register("spatial_location_ids", spatial)
    try:
        result = con.execute(f"SELECT * FROM ({eda._feature_query(raw_path, 1)})").fetchdf()
    finally:
        con.close()
    expected = {
        *eda.RAW_COLUMNS[:5],
        "pickup_date",
        "pickup_hour",
        "pickup_weekday",
        "pickup_month",
        "is_weekend",
        "trip_duration_minutes",
        "trip_distance_km",
        "average_speed_kmh",
        "pickup_borough",
        "dropoff_borough",
        "fare_prediction_eligible",
        "demand_eligible",
        "spatial_eligible",
    }
    assert expected.issubset(result.columns)
    assert len(result) == 1
