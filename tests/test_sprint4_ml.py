"""Offline contract tests for the Sprint 4 leakage-safe ML workflow."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import duckdb

import sprint4_ml as ml


def _sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "tpep_pickup_datetime": pd.to_datetime(["2024-01-01 10:00", "2024-10-01 11:00"]),
            "VendorID": [1, 2],
            "PULocationID": [1, 2],
            "DOLocationID": [2, 1],
            "pickup_borough": ["Manhattan", "Queens"],
            "dropoff_borough": ["Queens", "Manhattan"],
            "pickup_zone": ["Zone 1", "Airport"],
            "dropoff_zone": ["Zone 2", "Zone 1"],
            "pickup_month": [1, 10],
            "pickup_hour": [10, 11],
            "pickup_weekday": [1, 2],
            "is_weekend": [False, False],
            "fare_amount": [10.0, 20.0],
            "source_month": [1, 10],
        }
    )


def test_feature_whitelist_is_exact_and_ordered() -> None:
    assert ml.feature_whitelist() == ml.FEATURE_WHITELIST
    ml.validate_feature_whitelist(ml.FEATURE_WHITELIST)


def test_prohibited_feature_exclusion_is_enforced() -> None:
    with pytest.raises(ValueError, match="Prohibited"):
        ml.validate_feature_whitelist(ml.FEATURE_WHITELIST[:-1] + ["trip_distance"])
    with pytest.raises(ValueError, match="whitelist mismatch"):
        ml.validate_feature_whitelist(ml.FEATURE_WHITELIST[:-1])


def test_chronological_split_integrity() -> None:
    assert ml.split_for_timestamp("2024-01-01") == "train"
    assert ml.split_for_timestamp("2024-09-30 23:59:59") == "train"
    assert ml.split_for_timestamp("2024-10-01") == "validation"
    assert ml.split_for_timestamp("2024-10-31 23:59:59") == "validation"
    assert ml.split_for_timestamp("2024-11-01") == "test"
    assert ml.split_for_timestamp("2024-12-31 23:59:59") == "test"
    assert ml.split_for_timestamp("2025-01-01") is None


def test_monthly_quota_allocation_is_exact_and_deterministic() -> None:
    populations = {1: 100, 2: 200, 3: 700}
    first = ml.allocate_monthly_quotas(populations, 101)
    second = ml.allocate_monthly_quotas(populations, 101)
    assert first == second
    assert sum(first.values()) == 101
    assert all(first[month] <= populations[month] for month in populations)


def test_deterministic_sampling_reuses_same_rows() -> None:
    frame = pd.DataFrame({"value": np.arange(100)})
    assert ml.deterministic_sample_frame(frame, 20, seed=7).equals(ml.deterministic_sample_frame(frame, 20, seed=7))


def test_centroid_distance_calculation_uses_projected_meters() -> None:
    assert ml.centroid_distance_km(0.0, 0.0, 3_000.0, 4_000.0) == pytest.approx(5.0)
    distances = ml.centroid_distance_km([0.0, np.nan], [0.0, 0.0], [3_000.0, 3_000.0], [4_000.0, 4_000.0])
    assert distances[0] == pytest.approx(5.0)
    assert np.isnan(distances[1])


def test_model_features_include_distance_and_cyclic_encodings() -> None:
    frame = _sample_frame()
    centroids = pd.DataFrame(
        {"LocationID": [1, 2], "centroid_x_m": [0.0, 3_000.0], "centroid_y_m": [0.0, 4_000.0]}
    )
    enriched = ml.add_model_features(frame, centroids)
    assert enriched.loc[0, "centroid_distance_km"] == pytest.approx(5.0)
    assert {"pickup_hour_sin", "pickup_hour_cos", "centroid_distance_km"}.issubset(enriched.columns)


def test_preprocessing_is_fit_on_training_only_and_handles_unknown_categories() -> None:
    frame = _sample_frame()
    centroids = pd.DataFrame(
        {"LocationID": [1, 2], "centroid_x_m": [0.0, 3_000.0], "centroid_y_m": [0.0, 4_000.0]}
    )
    enriched = ml.add_model_features(frame, centroids)
    X, y = ml.prepare_model_matrix(enriched)
    preprocessor = ml.build_preprocessor()
    train_matrix = preprocessor.fit_transform(X.iloc[[0]])
    validation = X.iloc[[1]].copy()
    validation.loc[:, "PULocationID"] = "unseen-zone"
    validation_matrix = preprocessor.transform(validation)
    assert train_matrix.shape[1] == validation_matrix.shape[1]
    assert y.iloc[0] == 10.0


def test_metric_calculations_and_baseline_improvement() -> None:
    metrics = ml.compute_metrics([10, 20, 30], [12, 18, 30], baseline_mae=4.0)
    assert metrics["mae"] == pytest.approx(4 / 3)
    assert metrics["rmse"] == pytest.approx(np.sqrt(8 / 3))
    assert metrics["median_absolute_error"] == pytest.approx(2.0)
    assert metrics["mean_signed_error"] == pytest.approx(0.0)
    assert metrics["improvement_over_baseline_pct"] == pytest.approx(66.6666667)


def test_prediction_validity_rejects_non_finite_values() -> None:
    assert np.array_equal(ml.validate_predictions([1.0, 2.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="non-finite"):
        ml.validate_predictions([1.0, np.nan])


def test_unknown_category_encoding_is_explicitly_supported() -> None:
    preprocessor = ml.build_preprocessor()
    train = pd.DataFrame({feature: [1.0] for feature in ml.NUMERIC_FEATURES})
    train["PULocationID"] = "1"
    train["DOLocationID"] = "2"
    validation = train.copy()
    validation["PULocationID"] = "not-seen-in-training"
    preprocessor.fit(train[ml.FEATURE_WHITELIST])
    transformed = preprocessor.transform(validation[ml.FEATURE_WHITELIST])
    assert transformed.shape[0] == 1


def test_reproducibility_constants_and_candidate_seed() -> None:
    assert ml.RANDOM_SEED == 2024
    first = ml._model_candidates()
    second = ml._model_candidates()
    assert first == second


def test_hash_sample_query_is_reproducible() -> None:
    frame = pd.DataFrame(
        {
            "tpep_pickup_datetime": pd.date_range("2024-01-01", periods=1000, freq="min"),
            "VendorID": [1, 2] * 500,
            "PULocationID": [1, 2, 3, 4] * 250,
            "DOLocationID": [4, 3, 2, 1] * 250,
            "pickup_borough": ["Manhattan"] * 1000,
            "dropoff_borough": ["Queens"] * 1000,
            "pickup_zone": ["Zone 1"] * 1000,
            "dropoff_zone": ["Zone 2"] * 1000,
            "pickup_month": [1] * 1000,
            "pickup_hour": [10] * 1000,
            "pickup_weekday": [1] * 1000,
            "is_weekend": [False] * 1000,
            "fare_amount": np.linspace(5.0, 25.0, 1000),
            "source_month": [1] * 1000,
            "fare_prediction_eligible": [True] * 1000,
        }
    )
    connection = duckdb.connect()
    connection.register("all_trips", frame)
    query = ml._sample_query("train", 100, seed=ml.RANDOM_SEED, population_count=1000)
    first = connection.execute(query).fetchdf()
    second = connection.execute(query).fetchdf()
    connection.close()
    assert first.equals(second)
