"""Bounded-memory pre-trip taxi fare prediction for Sprint 4.

The module samples the canonical Sprint 2 ``all_trips`` DuckDB view by
chronological partition, engineers only features that can be justified before
departure, and compares a baseline, Ridge, Random Forest, and XGBoost
regressor.  The 41M-row source is never loaded into Pandas.  Only the fixed
training, validation, and test samples are materialized (about 350,000 rows).

The final test set is touched only after validation-based candidate selection.
Raw files and the Sprint 2 feature store remain immutable.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import pickle
import platform
import resource
import time
import uuid
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import duckdb
import geopandas as gpd
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyRegressor
from xgboost import XGBRegressor

import sprint2_eda as sprint2
from download_data import RAW_DIR, RESULTS_DIR, sha256_file


LOGGER = logging.getLogger("nyc_taxi_sprint4")

ML_DIR = RESULTS_DIR / "ml"
FIGURE_DIR = ML_DIR / "figures"
MODEL_METRICS_PATH = ML_DIR / "model_metrics.csv"
MODEL_CONFIGURATIONS_PATH = ML_DIR / "model_configurations.json"
FEATURE_AVAILABILITY_PATH = ML_DIR / "feature_availability.csv"
SAMPLING_REPORT_PATH = ML_DIR / "sampling_report.json"
SUBGROUP_METRICS_PATH = ML_DIR / "subgroup_metrics.csv"
FEATURE_IMPORTANCE_PATH = ML_DIR / "feature_importance.csv"
ML_REPORT_PATH = ML_DIR / "ml_report.json"
SELECTED_MODEL_PATH = ML_DIR / "selected_model.joblib"
EXECUTION_REPORT_PATH = RESULTS_DIR / "sprint4_execution_report.json"
GEOMETRY_PATH = RAW_DIR / "taxi_zones" / "taxi_zones" / "taxi_zones.shp"

YEAR = 2024
RANDOM_SEED = 2024
DUCKDB_THREADS = 2
OUTPUT_RESERVE_BYTES = 512 * 1024**2
SAMPLE_SIZES = {"train": 200_000, "validation": 50_000, "test": 100_000}
SPLIT_BOUNDS = {
    "train": (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-10-01")),
    "validation": (pd.Timestamp("2024-10-01"), pd.Timestamp("2024-11-01")),
    "test": (pd.Timestamp("2024-11-01"), pd.Timestamp("2025-01-01")),
}

# These are the only model inputs.  Location IDs are categorical, never
# continuous numbers.  DOLocationID is a documented proxy for an intended
# destination recorded in the trip data; it is not guaranteed to be known in
# every real dispatch workflow and is therefore an explicit assumption.
CATEGORICAL_FEATURES = ["PULocationID", "DOLocationID"]
NUMERIC_FEATURES = [
    "pickup_hour",
    "pickup_weekday",
    "pickup_month",
    "is_weekend",
    "pickup_hour_sin",
    "pickup_hour_cos",
    "pickup_weekday_sin",
    "pickup_weekday_cos",
    "pickup_month_sin",
    "pickup_month_cos",
    "centroid_distance_km",
]
FEATURE_WHITELIST = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET_COLUMN = "fare_amount"

PROHIBITED_FEATURES = set(sprint2.LEAKAGE_COLUMNS).union(
    {
        "tpep_dropoff_datetime",
        "dropoff_timestamp",
        "trip_distance",
        "trip_duration_minutes",
        "average_speed_kmh",
        "fare_amount",
        "total_amount",
        "tip_amount",
        "tolls_amount",
        "fare_per_mile",
        "tip_percentage",
        "fare_prediction_eligible",
        "valid_pickup_2024",
        "demand_eligible",
        "revenue_eligible",
        "spatial_eligible",
        "RatecodeID",
        "passenger_count",
        "payment_type",
        "extra",
        "mta_tax",
        "improvement_surcharge",
        "congestion_surcharge",
        "Airport_fee",
    }
)

RAW_SAMPLE_COLUMNS = [
    "tpep_pickup_datetime",
    "VendorID",
    "PULocationID",
    "DOLocationID",
    "pickup_borough",
    "dropoff_borough",
    "pickup_zone",
    "dropoff_zone",
    "pickup_month",
    "pickup_hour",
    "pickup_weekday",
    "is_weekend",
    "fare_amount",
    "source_month",
]


def _json_safe(value: Any) -> Any:
    """Recursively convert NumPy/Pandas values and non-finite floats to JSON."""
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
    if pd.isna(value) and not isinstance(value, (str, bytes)):
        return None
    return value


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write a small UTF-8 JSON artifact with non-finite values normalized."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _sql_identifier(name: str) -> str:
    """Quote a DuckDB identifier."""
    return '"' + name.replace('"', '""') + '"'


def _sql_string(value: str) -> str:
    """Quote a DuckDB string literal."""
    return "'" + value.replace("'", "''") + "'"


def _max_rss_mb() -> float:
    """Return this process's peak resident memory in megabytes."""
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if platform.system() == "Darwin":
        return raw / (1024.0 * 1024.0)
    return raw / 1024.0


def feature_whitelist() -> list[str]:
    """Return the exact ordered whitelist used by the model."""
    return list(FEATURE_WHITELIST)


def validate_feature_whitelist(columns: Sequence[str]) -> None:
    """Reject target, post-trip, eligibility, or otherwise prohibited inputs."""
    supplied = list(columns)
    duplicates = sorted({column for column in supplied if supplied.count(column) > 1})
    if duplicates:
        raise ValueError(f"Duplicate model features are not allowed: {duplicates}")
    forbidden = sorted(set(supplied).intersection(PROHIBITED_FEATURES))
    if forbidden:
        raise ValueError(f"Prohibited or leakage-prone model features: {forbidden}")
    if set(supplied) != set(FEATURE_WHITELIST):
        missing = sorted(set(FEATURE_WHITELIST).difference(supplied))
        extra = sorted(set(supplied).difference(FEATURE_WHITELIST))
        raise ValueError(f"Feature whitelist mismatch; missing={missing}, extra={extra}")


def split_for_timestamp(value: Any) -> str | None:
    """Assign a pickup timestamp to the half-open train/validation/test window."""
    timestamp = pd.to_datetime(value, errors="coerce")
    if pd.isna(timestamp):
        return None
    for split_name, (start, end) in SPLIT_BOUNDS.items():
        if start <= timestamp < end:
            return split_name
    return None


def allocate_monthly_quotas(populations: Mapping[int, int], total: int) -> dict[int, int]:
    """Allocate an exact sample size proportionally using largest remainders."""
    clean = {int(month): int(max(0, count)) for month, count in populations.items()}
    population_total = sum(clean.values())
    if total < 0 or total > population_total:
        raise ValueError(f"Requested sample {total} is outside population {population_total}")
    if not population_total:
        return {month: 0 for month in clean}
    raw = {month: count * total / population_total for month, count in clean.items()}
    quotas = {month: min(clean[month], int(math.floor(value))) for month, value in raw.items()}
    remaining = total - sum(quotas.values())
    order = sorted(clean, key=lambda month: (-(raw[month] - math.floor(raw[month])), month))
    for month in order:
        if remaining <= 0:
            break
        if quotas[month] < clean[month]:
            quotas[month] += 1
            remaining -= 1
    if sum(quotas.values()) != total:
        raise RuntimeError("Monthly quota allocation failed to meet the exact requested sample size")
    return quotas


def deterministic_sample_frame(frame: pd.DataFrame, n: int, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Return a reproducible bounded Pandas sample for small test fixtures."""
    if n < 0:
        raise ValueError("n must be non-negative")
    if n > len(frame):
        raise ValueError("n cannot exceed the frame size")
    return frame.sample(n=n, random_state=seed).sort_index().reset_index(drop=True)


def centroid_distance_km(
    pickup_x: Any,
    pickup_y: Any,
    dropoff_x: Any,
    dropoff_y: Any,
) -> Any:
    """Calculate straight-line distance from projected centroid coordinates in km."""
    pu_x = np.asarray(pickup_x, dtype="float64")
    pu_y = np.asarray(pickup_y, dtype="float64")
    do_x = np.asarray(dropoff_x, dtype="float64")
    do_y = np.asarray(dropoff_y, dtype="float64")
    with np.errstate(invalid="ignore"):
        result = np.sqrt((pu_x - do_x) ** 2 + (pu_y - do_y) ** 2) / 1000.0
    if result.ndim == 0:
        return float(result)
    return result


def load_zone_centroids(geometry_path: Path = GEOMETRY_PATH) -> pd.DataFrame:
    """Read official taxi polygons and calculate centroids in EPSG:2263 meters."""
    geometry = gpd.read_file(geometry_path)
    if "LocationID" not in geometry.columns:
        raise ValueError("Official geometry is missing LocationID")
    if geometry.crs is None:
        raise ValueError("Official geometry has no CRS")
    projected = geometry.to_crs("EPSG:2263")
    valid = projected[projected.geometry.notna() & projected.geometry.is_valid].copy()
    centroids = valid.geometry.centroid
    result = pd.DataFrame(
        {
            "LocationID": pd.to_numeric(valid["LocationID"], errors="coerce"),
            "centroid_x_m": centroids.x.astype("float64"),
            "centroid_y_m": centroids.y.astype("float64"),
        }
    ).dropna(subset=["LocationID"])
    result["LocationID"] = result["LocationID"].astype("int64")
    return result.drop_duplicates("LocationID").reset_index(drop=True)


def add_model_features(frame: pd.DataFrame, centroids: pd.DataFrame) -> pd.DataFrame:
    """Build the whitelist features and evaluation metadata for a sample."""
    required = set(RAW_SAMPLE_COLUMNS).difference(frame.columns)
    if required:
        raise ValueError(f"Sample is missing required columns: {sorted(required)}")
    result = frame.copy()
    result["pickup_hour"] = pd.to_numeric(result["pickup_hour"], errors="coerce")
    result["pickup_weekday"] = pd.to_numeric(result["pickup_weekday"], errors="coerce")
    result["pickup_month"] = pd.to_numeric(result["pickup_month"], errors="coerce")
    result["is_weekend"] = pd.to_numeric(result["is_weekend"], errors="coerce").astype("float32")
    result["pickup_hour_sin"] = np.sin(2.0 * np.pi * result["pickup_hour"] / 24.0)
    result["pickup_hour_cos"] = np.cos(2.0 * np.pi * result["pickup_hour"] / 24.0)
    result["pickup_weekday_sin"] = np.sin(2.0 * np.pi * (result["pickup_weekday"] - 1.0) / 7.0)
    result["pickup_weekday_cos"] = np.cos(2.0 * np.pi * (result["pickup_weekday"] - 1.0) / 7.0)
    result["pickup_month_sin"] = np.sin(2.0 * np.pi * (result["pickup_month"] - 1.0) / 12.0)
    result["pickup_month_cos"] = np.cos(2.0 * np.pi * (result["pickup_month"] - 1.0) / 12.0)

    lookup = centroids.set_index("LocationID")
    pu_ids = pd.to_numeric(result["PULocationID"], errors="coerce")
    do_ids = pd.to_numeric(result["DOLocationID"], errors="coerce")
    result["centroid_distance_km"] = centroid_distance_km(
        pu_ids.map(lookup["centroid_x_m"]).to_numpy(),
        pu_ids.map(lookup["centroid_y_m"]).to_numpy(),
        do_ids.map(lookup["centroid_x_m"]).to_numpy(),
        do_ids.map(lookup["centroid_y_m"]).to_numpy(),
    )
    return result


def prepare_model_matrix(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return a typed feature matrix and fare target without adding leakage."""
    validate_feature_whitelist(FEATURE_WHITELIST)
    result = frame.copy()
    for column in CATEGORICAL_FEATURES:
        result[column] = result[column].astype("string")
    for column in NUMERIC_FEATURES:
        result[column] = pd.to_numeric(result[column], errors="coerce").astype("float32")
    features = result[FEATURE_WHITELIST].copy()
    target = pd.to_numeric(result[TARGET_COLUMN], errors="coerce").astype("float64")
    if target.isna().any():
        raise ValueError("Sample contains missing fare targets")
    return features, target


def build_preprocessor() -> ColumnTransformer:
    """Create a sparse, unknown-category-safe preprocessor."""
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ],
        sparse_threshold=0.3,
    )


def fit_training_preprocessor(
    X_train: pd.DataFrame,
    X_validation: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[ColumnTransformer, Any, Any, Any]:
    """Fit preprocessing on training rows only and transform all partitions."""
    preprocessor = build_preprocessor()
    train_matrix = preprocessor.fit_transform(X_train)
    validation_matrix = preprocessor.transform(X_validation)
    test_matrix = preprocessor.transform(X_test)
    return preprocessor, train_matrix, validation_matrix, test_matrix


def validate_predictions(predictions: Any) -> np.ndarray:
    """Return finite float predictions or raise a model validity error."""
    values = np.asarray(predictions, dtype="float64").reshape(-1)
    if not np.isfinite(values).all():
        raise ValueError("Model produced non-finite predictions")
    return values


def compute_metrics(y_true: Any, y_pred: Any, baseline_mae: float | None = None) -> dict[str, float | int | None]:
    """Calculate regression metrics and optional baseline MAE improvement."""
    actual = np.asarray(y_true, dtype="float64").reshape(-1)
    predicted = validate_predictions(y_pred)
    if actual.size != predicted.size or not np.isfinite(actual).all() or actual.size == 0:
        raise ValueError("Metric inputs must have equal, non-empty, finite lengths")
    mae = float(mean_absolute_error(actual, predicted))
    metrics: dict[str, float | int | None] = {
        "sample_count": int(actual.size),
        "mae": mae,
        "rmse": float(math.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)) if actual.size > 1 else None,
        "median_absolute_error": float(median_absolute_error(actual, predicted)),
        "mean_signed_error": float(np.mean(predicted - actual)),
        "improvement_over_baseline_pct": (
            float((baseline_mae - mae) / baseline_mae * 100.0)
            if baseline_mae is not None and baseline_mae > 0
            else None
        ),
    }
    return metrics


def _split_predicate(split_name: str) -> str:
    """Return a SQL predicate for one chronological partition."""
    if split_name not in SPLIT_BOUNDS:
        raise ValueError(f"Unknown split {split_name}")
    start, end = SPLIT_BOUNDS[split_name]
    return (
        f"tpep_pickup_datetime >= TIMESTAMP {_sql_string(start.isoformat())} "
        f"AND tpep_pickup_datetime < TIMESTAMP {_sql_string(end.isoformat())}"
    )


def _population_counts(connection: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Compute exact eligible population counts with SQL-only aggregation."""
    rows = connection.execute(
        """
        SELECT pickup_month, COUNT(*) AS eligible_count
        FROM all_trips
        WHERE fare_prediction_eligible
          AND tpep_pickup_datetime >= TIMESTAMP '2024-01-01'
          AND tpep_pickup_datetime < TIMESTAMP '2025-01-01'
        GROUP BY pickup_month
        ORDER BY pickup_month
        """
    ).fetchall()
    monthly = {int(month): int(count) for month, count in rows}
    split_counts: dict[str, int] = {}
    for split_name in SPLIT_BOUNDS:
        split_counts[split_name] = int(
            connection.execute(
                f"SELECT COUNT(*) FROM all_trips WHERE fare_prediction_eligible AND {_split_predicate(split_name)}"
            ).fetchone()[0]
        )
    return {"total": int(sum(monthly.values())), "by_month": monthly, "by_split": split_counts}


def _sample_query(split_name: str, sample_size: int, seed: int, population_count: int) -> str:
    """Build a deterministic exact-size hash-filtered sampling query."""
    selected = ", ".join(_sql_identifier(column) for column in RAW_SAMPLE_COLUMNS)
    candidate_factor = 2.2
    threshold = min(999_999, max(1, int(math.ceil(sample_size / population_count * candidate_factor * 1_000_000))))
    tie_columns = ", ".join(
        [
            "row_hash",
            '"tpep_pickup_datetime"',
            '"PULocationID"',
            '"DOLocationID"',
            '"fare_amount"',
            '"source_month"',
        ]
    )
    return f"""
        WITH eligible AS (
            SELECT {selected},
                   hash(
                       {int(seed)}, tpep_pickup_datetime, VendorID, PULocationID,
                       DOLocationID, fare_amount, source_month
                   ) AS row_hash
            FROM all_trips
            WHERE fare_prediction_eligible
              AND {_split_predicate(split_name)}
        ), candidates AS (
            SELECT *
            FROM eligible
            WHERE row_hash % 1000000 < {threshold}
        )
        SELECT {selected}
        FROM candidates
        ORDER BY {tie_columns}
        LIMIT {int(sample_size)}
    """


def _sample_partitions(
    connection: duckdb.DuckDBPyConnection,
    population: Mapping[str, Any],
) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
    """Materialize exactly one bounded deterministic hash sample per split."""
    samples: dict[str, pd.DataFrame] = {}
    seeds_by_split: dict[str, int] = {}
    for split_index, split_name in enumerate(SPLIT_BOUNDS):
        seed = RANDOM_SEED + split_index
        seeds_by_split[split_name] = seed
        frame = connection.execute(
            _sample_query(split_name, SAMPLE_SIZES[split_name], seed, int(population["by_split"][split_name]))
        ).fetchdf()
        if len(frame) != SAMPLE_SIZES[split_name]:
            raise RuntimeError(
                f"Deterministic {split_name} sample has {len(frame):,} rows; "
                f"expected {SAMPLE_SIZES[split_name]:,}"
            )
        samples[split_name] = frame
    return samples, seeds_by_split


def _group_counts(connection: duckdb.DuckDBPyConnection, dimension_sql: str) -> pd.DataFrame:
    """Return exact eligible population counts for a small representativeness table."""
    return connection.execute(
        f"""
        SELECT {dimension_sql} AS group_value, COUNT(*) AS population_count
        FROM all_trips
        WHERE fare_prediction_eligible
        GROUP BY {dimension_sql}
        ORDER BY population_count DESC, group_value
        """
    ).fetchdf()


def _sampling_report(
    connection: duckdb.DuckDBPyConnection,
    population: Mapping[str, Any],
    samples: Mapping[str, pd.DataFrame],
    seeds: Mapping[str, int],
) -> dict[str, Any]:
    """Document population coverage and deterministic sample distributions."""
    by_split_month: dict[str, list[dict[str, Any]]] = {}
    for split_name, frame in samples.items():
        grouped = frame.groupby("pickup_month", dropna=False).size().reset_index(name="sample_count")
        records = []
        for row in grouped.to_dict(orient="records"):
            month = int(row["pickup_month"])
            records.append(
                {
                    "month": month,
                    "population_count": int(population["by_month"].get(month, 0)),
                    "sample_count": int(row["sample_count"]),
                }
            )
        by_split_month[split_name] = records

    def sample_distribution(frame: pd.DataFrame, column: str) -> list[dict[str, Any]]:
        """Summarize sample counts for one representativeness dimension."""
        series = frame[column].astype("string").fillna("<MISSING>")
        return [
            {"group_value": str(key), "sample_count": int(value)}
            for key, value in series.value_counts(dropna=False).sort_index().items()
        ]

    population_distributions = {
        "pickup_borough": _group_counts(connection, "COALESCE(pickup_borough, '<MISSING>')").to_dict(orient="records"),
        "fare_range": _group_counts(
            connection,
            "CASE WHEN fare_amount < 10 THEN '<10' WHEN fare_amount < 20 THEN '10-20' "
            "WHEN fare_amount < 40 THEN '20-40' WHEN fare_amount < 60 THEN '40-60' ELSE '60+' END",
        ).to_dict(orient="records"),
        "pickup_zone_top_20": _group_counts(connection, "COALESCE(pickup_zone, '<UNKNOWN_ZONE>')").head(20).to_dict(orient="records"),
    }
    sample_distributions = {}
    for split_name, frame in samples.items():
        sample_distributions[split_name] = {
            "pickup_borough": sample_distribution(frame, "pickup_borough"),
            "fare_range": [
                {"group_value": key, "sample_count": int(value)}
                for key, value in pd.cut(
                    pd.to_numeric(frame["fare_amount"], errors="coerce"),
                    bins=[-np.inf, 10, 20, 40, 60, np.inf],
                    labels=["<10", "10-20", "20-40", "40-60", "60+"],
                    right=False,
                ).value_counts().sort_index().items()
            ],
            "pickup_zone_top_20": sample_distribution(frame, "pickup_zone"),
        }

    return {
        "method": "Exact-size deterministic DuckDB hash-filtered candidate sample within each half-open chronological partition. A fixed hash filter creates about 2.2 times the requested rows, then stable hash ordering and LIMIT select the exact sample; the same materialized sample is reused for every model.",
        "seed": RANDOM_SEED,
        "seed_by_split": dict(seeds),
        "sample_sizes_requested": SAMPLE_SIZES,
        "sample_sizes_actual": {split: int(len(frame)) for split, frame in samples.items()},
        "population": population,
        "population_coverage": {
            split: float(SAMPLE_SIZES[split] / population["by_split"][split])
            for split in SPLIT_BOUNDS
        },
        "population_distributions": _json_safe(population_distributions),
        "sample_distributions": _json_safe(sample_distributions),
        "exact_duplicate_leakage_risk": "Chronological half-open windows are disjoint. A row cannot occur in more than one split; no source row is duplicated between the materialized samples.",
    }


def _feature_availability() -> pd.DataFrame:
    """Document final model features, timing assumptions, and limitations."""
    records = [
        ("PULocationID", "categorical", "dispatch / pickup", True, "Pickup zone is known when the meter is engaged."),
        ("DOLocationID", "categorical", "pre-trip proxy", True, "Recorded dropoff zone is used as an intended-destination proxy; this assumes the destination is known before dispatch."),
        ("pickup_hour", "numeric", "pickup timestamp", True, "Local hour derived from the supplied TLC pickup timestamp."),
        ("pickup_weekday", "numeric", "pickup timestamp", True, "ISO weekday derived from the supplied pickup timestamp."),
        ("pickup_month", "numeric", "pickup timestamp", True, "Calendar month derived from the supplied pickup timestamp."),
        ("is_weekend", "numeric", "pickup timestamp", True, "Derived from ISO weekday."),
        ("pickup_hour_sin", "numeric", "pickup timestamp", True, "Cyclical hour encoding; preserves adjacency of 23:00 and 00:00."),
        ("pickup_hour_cos", "numeric", "pickup timestamp", True, "Cyclical hour encoding."),
        ("pickup_weekday_sin", "numeric", "pickup timestamp", True, "Cyclical weekday encoding."),
        ("pickup_weekday_cos", "numeric", "pickup timestamp", True, "Cyclical weekday encoding."),
        ("pickup_month_sin", "numeric", "pickup timestamp", True, "Cyclical month encoding."),
        ("pickup_month_cos", "numeric", "pickup timestamp", True, "Cyclical month encoding."),
        ("centroid_distance_km", "numeric", "pre-trip proxy", True, "Straight-line distance between official zone centroids in EPSG:2263, expressed in km; it approximates rather than measures road distance."),
    ]
    return pd.DataFrame(
        records,
        columns=["feature", "dtype_role", "availability_stage", "allowed_for_model", "note"],
    )


def _target_scope_audit(connection: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Audit airport and unusual rate records without using them as inputs."""
    ratecodes = connection.execute(
        """
        SELECT COALESCE(CAST(RatecodeID AS VARCHAR), '<MISSING>') AS ratecode,
               COUNT(*) AS eligible_count,
               AVG(fare_amount) AS mean_fare,
               MIN(fare_amount) AS min_fare,
               MAX(fare_amount) AS max_fare
        FROM all_trips
        WHERE fare_prediction_eligible
        GROUP BY ratecode
        ORDER BY ratecode
        """
    ).fetchdf()
    airport = connection.execute(
        """
        SELECT CASE WHEN LOWER(COALESCE(pickup_zone, '') || ' ' || COALESCE(dropoff_zone, '')) LIKE '%airport%'
                    THEN 'airport_proxy' ELSE 'non_airport_proxy' END AS group_value,
               COUNT(*) AS eligible_count,
               AVG(fare_amount) AS mean_fare,
               AVG(CASE WHEN Airport_fee IS NOT NULL THEN 1.0 ELSE 0.0 END) AS airport_fee_observed
        FROM all_trips
        WHERE fare_prediction_eligible
        GROUP BY group_value
        ORDER BY group_value
        """
    ).fetchdf()
    return {
        "fare_amount_definition": "The TLC dictionary defines fare_amount as the time-and-distance fare calculated by the meter.",
        "total_amount_distinction": "total_amount is the total amount charged to passengers and does not include cash tips; it is not driver income or profit.",
        "other_charge_distinctions": {
            "tip_amount": "Automatically populated for credit-card tips; cash tips are not included.",
            "tolls_amount": "Total amount of tolls paid in the trip.",
            "Airport_fee": "Fee for pickup at LaGuardia and John F. Kennedy Airports in the dictionary.",
        },
        "ratecode_distribution": ratecodes.to_dict(orient="records"),
        "airport_proxy_distribution": airport.to_dict(orient="records"),
        "treatment": "All non-negative target rows satisfying the existing Sprint 2 eligibility rule are retained, including fixed airport fares and unusual rate-code records. RatecodeID, Airport_fee, and post-trip charges are excluded from model inputs; airport performance is evaluated as a subgroup.",
    }


def _model_candidates() -> dict[str, list[dict[str, Any]]]:
    """Return a conservative, limited validation-selection candidate set."""
    return {
        "DummyRegressor": [{"candidate_id": "mean", "strategy": "mean"}],
        "Ridge": [
            {"candidate_id": "alpha_1", "alpha": 1.0, "solver": "lsqr"},
            {"candidate_id": "alpha_10", "alpha": 10.0, "solver": "lsqr"},
        ],
        "RandomForestRegressor": [
            {"candidate_id": "compact", "n_estimators": 30, "max_depth": 12, "min_samples_leaf": 2, "max_features": 0.7},
            {"candidate_id": "deeper", "n_estimators": 40, "max_depth": 16, "min_samples_leaf": 2, "max_features": 0.7},
        ],
        "XGBRegressor": [
            {"candidate_id": "hist_depth4", "n_estimators": 80, "max_depth": 4, "learning_rate": 0.10, "min_child_weight": 5, "subsample": 0.8, "colsample_bytree": 0.8, "max_bin": 32, "early_stopping_rounds": 12},
            {"candidate_id": "hist_depth5", "n_estimators": 120, "max_depth": 5, "learning_rate": 0.08, "min_child_weight": 5, "subsample": 0.8, "colsample_bytree": 0.8, "max_bin": 32, "early_stopping_rounds": 12},
        ],
    }


def _build_model(family: str, config: Mapping[str, Any]):
    """Instantiate one conservative model candidate."""
    if family == "DummyRegressor":
        return DummyRegressor(strategy=str(config["strategy"]))
    if family == "Ridge":
        return Ridge(alpha=float(config["alpha"]), solver=str(config["solver"]), tol=1e-3)
    if family == "RandomForestRegressor":
        return RandomForestRegressor(
            n_estimators=int(config["n_estimators"]),
            max_depth=int(config["max_depth"]),
            min_samples_leaf=int(config["min_samples_leaf"]),
            max_features=float(config["max_features"]),
            n_jobs=DUCKDB_THREADS,
            random_state=RANDOM_SEED,
        )
    if family == "XGBRegressor":
        return XGBRegressor(
            n_estimators=int(config["n_estimators"]),
            max_depth=int(config["max_depth"]),
            learning_rate=float(config["learning_rate"]),
            min_child_weight=int(config["min_child_weight"]),
            subsample=float(config["subsample"]),
            colsample_bytree=float(config["colsample_bytree"]),
            max_bin=int(config["max_bin"]),
            objective="reg:squarederror",
            eval_metric="mae",
            tree_method="hist",
            n_jobs=DUCKDB_THREADS,
            random_state=RANDOM_SEED,
            early_stopping_rounds=int(config["early_stopping_rounds"]),
        )
    raise ValueError(f"Unknown model family: {family}")


def _serialized_size(preprocessor: Any, model: Any) -> int:
    """Estimate the selected preprocessing-plus-model serialized size."""
    return int(len(pickle.dumps({"preprocessor": preprocessor, "model": model}, protocol=pickle.HIGHEST_PROTOCOL)))


def _candidate_config(family: str, config: Mapping[str, Any]) -> dict[str, Any]:
    """Make a JSON-safe model configuration record."""
    result = {"model_family": family}
    result.update({str(key): _json_safe(value) for key, value in config.items()})
    return result


def _fit_candidates(
    preprocessor: ColumnTransformer,
    matrices: Mapping[str, Any],
    targets: Mapping[str, pd.Series],
) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    """Fit candidates on train only, select each family by validation MAE, and retain fitted winners."""
    train_matrix = matrices["train"]
    validation_matrix = matrices["validation"]
    candidates = _model_candidates()
    candidate_records: list[dict[str, Any]] = []
    selected_models: dict[str, Any] = {}
    selected_configs: list[dict[str, Any]] = []
    baseline_mae: float | None = None
    family_best: dict[str, float] = {}

    for family, configs in candidates.items():
        best_record: dict[str, Any] | None = None
        best_model = None
        best_config = None
        for config in configs:
            model = _build_model(family, config)
            fit_started = time.perf_counter()
            if family == "XGBRegressor":
                model.fit(
                    train_matrix,
                    targets["train"],
                    eval_set=[(validation_matrix, targets["validation"])],
                    verbose=False,
                )
            else:
                model.fit(train_matrix, targets["train"])
            fit_seconds = time.perf_counter() - fit_started
            predict_started = time.perf_counter()
            validation_prediction = validate_predictions(model.predict(validation_matrix))
            predict_seconds = time.perf_counter() - predict_started
            if family == "DummyRegressor":
                baseline_mae = float(mean_absolute_error(targets["validation"], validation_prediction))
            metrics = compute_metrics(targets["validation"], validation_prediction, baseline_mae)
            record = {
                "model_family": family,
                "candidate_id": config["candidate_id"],
                "validation_metrics": metrics,
                "fit_time_seconds": fit_seconds,
                "validation_prediction_time_seconds": predict_seconds,
                "model_size_bytes": _serialized_size(preprocessor, model),
                "configuration": _candidate_config(family, config),
            }
            candidate_records.append(record)
            if best_record is None or float(metrics["mae"]) < float(best_record["validation_metrics"]["mae"]):
                best_record = record
                best_model = model
                best_config = config
        if best_record is None or best_model is None or best_config is None:
            raise RuntimeError(f"No candidate was fitted for {family}")
        selected_models[family] = best_model
        selected_configs.append({**best_record, "selected_candidate_for_family": True})
        family_best[family] = float(best_record["validation_metrics"]["mae"])

    if baseline_mae is None:
        raise RuntimeError("Dummy baseline was not fitted")
    selected_family = min(family_best, key=family_best.get)
    selected_candidate = next(
        record["candidate_id"]
        for record in selected_configs
        if record["model_family"] == selected_family
    )
    selection = {
        "family_validation_mae": family_best,
        "selected_model_family": selected_family,
        "selected_candidate_id": selected_candidate,
        "selection_metric": "validation MAE",
        "selection_rule": "Minimum validation MAE across the fitted candidate winners; the final test set was not used for selection.",
        "baseline_validation_mae": baseline_mae,
    }
    selected_models["__selected_family__"] = selected_family
    selected_models["__baseline_mae__"] = baseline_mae
    candidate_frame = pd.DataFrame(
        [
            {
                "model_family": record["model_family"],
                "candidate_id": record["candidate_id"],
                "split": "validation",
                **record["validation_metrics"],
                "fit_time_seconds": record["fit_time_seconds"],
                "prediction_time_seconds": record["validation_prediction_time_seconds"],
                "model_size_bytes": record["model_size_bytes"],
                "selected_candidate_for_family": False,
                "selected_final_model": record["model_family"] == selected_family and record["candidate_id"] == selected_candidate,
            }
            for record in candidate_records
        ]
    )
    candidate_frame.loc[
        candidate_frame.apply(
            lambda row: any(
                row["model_family"] == selected["model_family"] and row["candidate_id"] == selected["candidate_id"]
                for selected in selected_configs
            ),
            axis=1,
        ),
        "selected_candidate_for_family",
    ] = True
    return candidate_frame, selected_models, {"candidates": candidate_records, "selected_family_configs": selected_configs, "selection": selection}


def _aggregate_feature_importance(preprocessor: ColumnTransformer, model: Any, selected_family: str) -> pd.DataFrame:
    """Return encoded and source-level feature importance for the selected model."""
    names = list(preprocessor.get_feature_names_out())
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype="float64")
        method = "model_feature_importances; descriptive, not causal"
    elif hasattr(model, "coef_"):
        values = np.abs(np.asarray(model.coef_, dtype="float64").reshape(-1))
        method = "absolute_coefficient; descriptive, not causal"
    else:
        return pd.DataFrame(columns=["feature", "source_feature", "importance", "rank", "method", "model_family"])
    if len(names) != len(values):
        raise RuntimeError(f"Feature importance length {len(values)} does not match encoded feature count {len(names)}")
    rows = []
    for name, value in zip(names, values):
        bare = name.split("__", 1)[-1]
        if bare.startswith("missingindicator_"):
            bare = bare.removeprefix("missingindicator_")
        source = next(
            (feature for feature in sorted(FEATURE_WHITELIST, key=len, reverse=True) if bare == feature or bare.startswith(feature + "_")),
            bare,
        )
        rows.append(
            {
                "feature": name,
                "source_feature": source,
                "importance": float(value),
                "method": method,
                "model_family": selected_family,
            }
        )
    result = pd.DataFrame(rows).sort_values("importance", ascending=False, kind="stable").reset_index(drop=True)
    result["rank"] = np.arange(1, len(result) + 1)
    return result[["feature", "source_feature", "importance", "rank", "method", "model_family"]]


def _subgroup_metrics(test_frame: pd.DataFrame, predictions: np.ndarray) -> pd.DataFrame:
    """Evaluate selected-model error by borough, airport proxy, fare range, hour, and month."""
    actual = pd.to_numeric(test_frame[TARGET_COLUMN], errors="coerce").to_numpy(dtype="float64")
    evaluation = test_frame.copy()
    evaluation["prediction"] = predictions
    evaluation["pickup_borough_group"] = evaluation["pickup_borough"].astype("string").fillna("<MISSING>")
    evaluation["airport_group"] = np.where(
        evaluation["pickup_zone"].astype("string").str.contains("airport", case=False, na=False)
        | evaluation["dropoff_zone"].astype("string").str.contains("airport", case=False, na=False),
        "airport_proxy",
        "non_airport_proxy",
    )
    evaluation["fare_range"] = pd.cut(
        pd.to_numeric(evaluation[TARGET_COLUMN], errors="coerce"),
        bins=[-np.inf, 10, 20, 40, 60, np.inf],
        labels=["<10", "10-20", "20-40", "40-60", "60+"],
        right=False,
    ).astype("string")
    evaluation["hour_group"] = pd.to_numeric(evaluation["pickup_hour"], errors="coerce").map(lambda value: f"{int(value):02d}:00" if pd.notna(value) else "<MISSING>")
    evaluation["month_group"] = pd.to_numeric(evaluation["pickup_month"], errors="coerce").map(lambda value: f"{int(value):02d}" if pd.notna(value) else "<MISSING>")
    rows: list[dict[str, Any]] = []
    for dimension, column in [
        ("pickup_borough", "pickup_borough_group"),
        ("airport_proxy", "airport_group"),
        ("fare_range", "fare_range"),
        ("pickup_hour", "hour_group"),
        ("test_month", "month_group"),
    ]:
        for group_value, group in evaluation.groupby(column, dropna=False, sort=True):
            metrics = compute_metrics(group[TARGET_COLUMN], group["prediction"])
            rows.append(
                {
                    "dimension": dimension,
                    "group": str(group_value),
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def _save_figure(fig: go.Figure, filename: str) -> str:
    """Save a lightweight offline Plotly JSON figure and return its path."""
    path = FIGURE_DIR / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(fig.to_json(), encoding="utf-8")
    return str(path)


def _create_visualizations(
    metrics: pd.DataFrame,
    test_frame: pd.DataFrame,
    test_predictions: np.ndarray,
    importance: pd.DataFrame,
    subgroup: pd.DataFrame,
) -> dict[str, str]:
    """Create seven deterministic, dashboard-ready Plotly JSON figures."""
    paths: dict[str, str] = {}
    comparison = metrics[metrics["split"].isin(["validation", "test"])].copy()
    comparison["label"] = comparison["model_family"] + " (" + comparison["split"] + ")"
    fig = go.Figure()
    for metric, color in [("mae", "#1f77b4"), ("rmse", "#ff7f0e")]:
        fig.add_trace(go.Bar(name=metric.upper(), x=comparison["label"], y=comparison[metric], marker_color=color))
    fig.update_layout(title="Model performance comparison (lower is better)", barmode="group", xaxis_tickangle=-35, yaxis_title="USD error")
    paths["model_performance_comparison"] = _save_figure(fig, "model_performance_comparison.json")

    plot_frame = test_frame[[TARGET_COLUMN, "pickup_borough", "pickup_hour", "pickup_month"]].copy()
    plot_frame["prediction"] = test_predictions
    plot_frame = deterministic_sample_frame(plot_frame, min(20_000, len(plot_frame)), RANDOM_SEED)
    maximum = float(max(plot_frame[TARGET_COLUMN].max(), plot_frame["prediction"].max()))
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=plot_frame[TARGET_COLUMN], y=plot_frame["prediction"], mode="markers", marker={"size": 4, "opacity": 0.35}, name="Test sample"))
    fig.add_trace(go.Scatter(x=[0, maximum], y=[0, maximum], mode="lines", line={"dash": "dash", "color": "black"}, name="Perfect prediction"))
    fig.update_layout(title="Actual versus predicted fare (deterministic test sample)", xaxis_title="Actual fare_amount (USD)", yaxis_title="Predicted fare_amount (USD)")
    paths["actual_vs_predicted"] = _save_figure(fig, "actual_vs_predicted.json")

    plot_frame["residual"] = plot_frame["prediction"] - plot_frame[TARGET_COLUMN]
    fig = go.Figure(go.Histogram(x=plot_frame["residual"], nbinsx=80, marker_color="#4e79a7"))
    fig.update_layout(title="Residual distribution (prediction minus actual)", xaxis_title="Residual (USD)", yaxis_title="Count")
    paths["residual_distribution"] = _save_figure(fig, "residual_distribution.json")

    fig = go.Figure(go.Scattergl(x=plot_frame["prediction"], y=plot_frame["residual"], mode="markers", marker={"size": 4, "opacity": 0.35}, name="Residual"))
    fig.add_hline(y=0, line_dash="dash", line_color="black")
    fig.update_layout(title="Residuals versus predicted values", xaxis_title="Predicted fare (USD)", yaxis_title="Residual (USD)")
    paths["residuals_vs_predicted"] = _save_figure(fig, "residuals_vs_predicted.json")

    top_importance = importance.head(20).sort_values("importance")
    fig = go.Figure(go.Bar(x=top_importance["importance"], y=top_importance["feature"], orientation="h", marker_color="#59a14f"))
    fig.update_layout(title="Selected-model feature importance (descriptive, not causal)", xaxis_title="Importance", yaxis_title="Encoded feature")
    paths["feature_importance"] = _save_figure(fig, "feature_importance.json")

    borough = subgroup[subgroup["dimension"] == "pickup_borough"].sort_values("mae", ascending=False)
    fig = go.Figure(go.Bar(x=borough["group"], y=borough["mae"], marker_color="#f28e2b"))
    fig.update_layout(title="Selected-model MAE by pickup borough", xaxis_title="Pickup borough", yaxis_title="MAE (USD)")
    paths["prediction_errors_by_borough"] = _save_figure(fig, "prediction_errors_by_borough.json")

    airport = subgroup[subgroup["dimension"] == "airport_proxy"]
    fig = go.Figure(go.Bar(x=airport["group"], y=airport["mae"], marker_color="#e15759", text=airport["sample_count"], textposition="auto"))
    fig.update_layout(title="Selected-model airport versus non-airport performance", xaxis_title="Trip group", yaxis_title="MAE (USD)")
    paths["airport_vs_non_airport"] = _save_figure(fig, "airport_vs_non_airport.json")
    return paths


def _load_all_trips_connection(run_temp_dir: Path, ensure_sprint2: bool) -> duckdb.DuckDBPyConnection:
    """Open the persisted Sprint 2 database, creating it only when requested."""
    if not sprint2.VIEW_DATABASE.exists():
        if not ensure_sprint2:
            raise FileNotFoundError("Sprint 2 analysis_views.duckdb is absent")
        sprint2.run_sprint2()
    connection = sprint2.connect_duckdb(str(sprint2.VIEW_DATABASE), temp_dir=run_temp_dir)
    try:
        connection.execute("SELECT 1 FROM all_trips LIMIT 1").fetchone()
    except Exception:
        connection.close()
        if not ensure_sprint2:
            raise
        sprint2.run_sprint2()
        connection = sprint2.connect_duckdb(str(sprint2.VIEW_DATABASE), temp_dir=run_temp_dir)
    return connection


def _raw_checksums() -> dict[str, str]:
    """Hash the immutable monthly raw Parquet files for the execution report."""
    return {path.name: sha256_file(path) for path in sprint2._raw_trip_paths()}


def run_sprint4(*, ensure_sprint2: bool = True) -> dict[str, Any]:
    """Run Sprint 4 end to end and write all requested ML artifacts."""
    started_at = datetime.now(UTC)
    started = time.perf_counter()
    ML_DIR.mkdir(parents=True, exist_ok=True)
    start_budget = sprint2.assert_resource_budget(reserve_bytes=OUTPUT_RESERVE_BYTES, context="Sprint 4 startup")
    raw_before = _raw_checksums()
    run_temp_dir = sprint2.TEMP_DIR / f"run-{os.getpid()}-{uuid.uuid4().hex}"
    connection = _load_all_trips_connection(run_temp_dir, ensure_sprint2)
    successful = False
    cleanup: dict[str, Any] = {}
    try:
        population = _population_counts(connection)
        if population["total"] != 39_676_909:
            LOGGER.warning("Expected Sprint 2 eligible count 39,676,909; observed %s", population["total"])
        samples, sample_seeds = _sample_partitions(connection, population)
        sampling_report = _sampling_report(connection, population, samples, sample_seeds)
        target_scope = _target_scope_audit(connection)
        centroids = load_zone_centroids()
    finally:
        connection.close()

    enriched: dict[str, pd.DataFrame] = {}
    matrices: dict[str, pd.DataFrame] = {}
    targets: dict[str, pd.Series] = {}
    for split_name, frame in samples.items():
        enriched[split_name] = add_model_features(frame, centroids)
        matrices[split_name], targets[split_name] = prepare_model_matrix(enriched[split_name])
    validate_feature_whitelist(matrices["train"].columns)
    preprocessor, train_matrix, validation_matrix, test_matrix = fit_training_preprocessor(
        matrices["train"], matrices["validation"], matrices["test"]
    )
    transformed = {"train": train_matrix, "validation": validation_matrix, "test": test_matrix}
    candidate_metrics, selected_models, configurations = _fit_candidates(preprocessor, transformed, targets)

    selected_family = str(selected_models["__selected_family__"])
    baseline_mae_validation = float(selected_models["__baseline_mae__"])
    all_metrics = [candidate_metrics]
    selected_family_models = {family: model for family, model in selected_models.items() if not family.startswith("__")}
    baseline_test_prediction = validate_predictions(selected_family_models["DummyRegressor"].predict(test_matrix))
    baseline_mae_test = float(mean_absolute_error(targets["test"], baseline_test_prediction))
    test_rows: list[dict[str, Any]] = []
    for family, model in selected_family_models.items():
        if family == "DummyRegressor":
            candidate_id = "mean"
        else:
            candidate_id = next(
                record["candidate_id"]
                for record in configurations["selected_family_configs"]
                if record["model_family"] == family
            )
        predict_started = time.perf_counter()
        prediction = validate_predictions(model.predict(test_matrix))
        prediction_seconds = time.perf_counter() - predict_started
        metrics = compute_metrics(targets["test"], prediction, baseline_mae_test)
        fit_record = candidate_metrics[
            (candidate_metrics["model_family"] == family) & (candidate_metrics["candidate_id"] == candidate_id)
        ].iloc[0]
        test_rows.append(
            {
                "model_family": family,
                "candidate_id": candidate_id,
                "split": "test",
                **metrics,
                "fit_time_seconds": float(fit_record["fit_time_seconds"]),
                "prediction_time_seconds": prediction_seconds,
                "model_size_bytes": int(fit_record["model_size_bytes"]),
                "selected_candidate_for_family": True,
                "selected_final_model": family == selected_family,
            }
        )
        if family == selected_family:
            selected_test_prediction = prediction
    all_metrics.append(pd.DataFrame(test_rows))
    metrics_frame = pd.concat(all_metrics, ignore_index=True)
    metrics_frame.to_csv(MODEL_METRICS_PATH, index=False)

    selected_model = selected_family_models[selected_family]
    selected_test_prediction = validate_predictions(selected_model.predict(test_matrix))
    subgroup = _subgroup_metrics(enriched["test"], selected_test_prediction)
    subgroup.to_csv(SUBGROUP_METRICS_PATH, index=False)
    importance = _aggregate_feature_importance(preprocessor, selected_model, selected_family)
    importance.to_csv(FEATURE_IMPORTANCE_PATH, index=False)
    feature_availability = _feature_availability()
    feature_availability.to_csv(FEATURE_AVAILABILITY_PATH, index=False)
    _write_json(SAMPLING_REPORT_PATH, sampling_report)

    model_configurations = {
        "random_seed": RANDOM_SEED,
        "duckdb_threads": DUCKDB_THREADS,
        "feature_whitelist": FEATURE_WHITELIST,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "prohibited_feature_categories": sorted(PROHIBITED_FEATURES),
        "candidate_configurations": configurations["candidates"],
        "selected_family_configurations": configurations["selected_family_configs"],
        "selection": configurations["selection"],
        "preprocessing": {
            "categorical": "SimpleImputer most_frequent then OneHotEncoder(handle_unknown=ignore)",
            "numeric": "SimpleImputer median with missing indicators then StandardScaler",
            "fit_scope": "Training sample only; validation and test are transform-only.",
        },
    }
    _write_json(MODEL_CONFIGURATIONS_PATH, model_configurations)

    selected_bundle = {
        "preprocessor": preprocessor,
        "model": selected_model,
        "model_family": selected_family,
        "feature_whitelist": FEATURE_WHITELIST,
        "target": TARGET_COLUMN,
        "random_seed": RANDOM_SEED,
        "centroid_crs": "EPSG:2263",
        "centroid_distance_unit": "kilometres",
    }
    import joblib

    joblib.dump(selected_bundle, SELECTED_MODEL_PATH, compress=3)

    figure_paths = _create_visualizations(metrics_frame, enriched["test"], selected_test_prediction, importance, subgroup)
    raw_after = _raw_checksums()
    raw_unchanged = raw_before == raw_after
    end_budget = sprint2.resource_budget_snapshot()
    if end_budget["project_disk_usage_bytes"] > sprint2.MAX_PROJECT_DISK_BYTES:
        raise RuntimeError("Sprint 4 exceeded the 15 GiB project disk budget")
    cleanup = sprint2.cleanup_pipeline_temporary_files(run_temp_dir)
    successful = True
    execution = {
        "pipeline": "sprint4_ml",
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "wall_time_seconds": time.perf_counter() - started,
        "max_rss_mb_process": _max_rss_mb(),
        "start_resource_budget": start_budget,
        "end_resource_budget": end_budget,
        "duckdb_memory_limit": sprint2.MAX_DUCKDB_MEMORY,
        "duckdb_temp_directory_limit": sprint2.MAX_DUCKDB_TEMP_SIZE,
        "duckdb_threads": DUCKDB_THREADS,
        "duckdb_temp_directory": str(run_temp_dir),
        "temporary_cleanup": cleanup,
        "raw_sha256_unchanged": raw_unchanged,
        "raw_sha256_before": raw_before,
        "raw_sha256_after": raw_after,
        "selected_model": selected_family,
        "artifact_paths": {
            "model_metrics": str(MODEL_METRICS_PATH),
            "model_configurations": str(MODEL_CONFIGURATIONS_PATH),
            "feature_availability": str(FEATURE_AVAILABILITY_PATH),
            "sampling_report": str(SAMPLING_REPORT_PATH),
            "subgroup_metrics": str(SUBGROUP_METRICS_PATH),
            "feature_importance": str(FEATURE_IMPORTANCE_PATH),
            "selected_model": str(SELECTED_MODEL_PATH),
            "figures": figure_paths,
        },
    }
    _write_json(EXECUTION_REPORT_PATH, execution)
    report = {
        "sprint": "Sprint 4 - Machine Learning: Pre-trip Taxi Fare Prediction",
        "research_question": "Can fare_amount be predicted from information available before the journey begins?",
        "target": {
            "column": TARGET_COLUMN,
            "definition": "TLC time-and-distance fare calculated by the meter.",
            "unit": "USD per trip",
            "eligibility": "Existing Sprint 2 fare_prediction_eligible flag: valid 2024 pickup, non-reversed timestamps, positive distance and duration, non-negative fare, and conservative distance/duration/speed bounds.",
        },
        "target_scope_audit": target_scope,
        "feature_whitelist": FEATURE_WHITELIST,
        "leakage_prevention": {
            "prohibited_features": sorted(PROHIBITED_FEATURES),
            "destination_proxy_assumption": "DOLocationID and centroid distance use recorded destination-zone information as a pre-trip proxy; this assumption must hold for operational use.",
            "preprocessing_fit_scope": "Only the training sample; validation and test are transform-only.",
            "historical_features": "No future or post-trip historical aggregates were used.",
            "target_in_features": False,
            "eligibility_flags_in_features": False,
            "ratecode_in_features": False,
        },
        "chronological_split": {
            "bounds": {name: {"start_inclusive": start.isoformat(), "end_exclusive": end.isoformat()} for name, (start, end) in SPLIT_BOUNDS.items()},
            "sample_sizes": SAMPLE_SIZES,
            "population_sizes": population["by_split"],
            "sampling_method": sampling_report["method"],
            "seed": RANDOM_SEED,
        },
        "metrics_definitions": {
            "mae": "mean(|prediction - actual|); typical absolute USD error; primary selection metric.",
            "rmse": "sqrt(mean((prediction - actual)^2)); penalizes larger errors more strongly than MAE.",
            "r2": "1 - SSE/SST; variance-relative fit statistic; a high R-squared alone does not prove model quality.",
            "median_absolute_error": "median(|prediction - actual|); robust typical absolute error.",
            "mean_signed_error": "mean(prediction - actual); positive values indicate overprediction on average.",
            "improvement_over_baseline_pct": "100 * (baseline MAE - model MAE) / baseline MAE.",
        },
        "validation_results": metrics_frame[metrics_frame["split"] == "validation"].to_dict(orient="records"),
        "test_results": metrics_frame[metrics_frame["split"] == "test"].to_dict(orient="records"),
        "selection": configurations["selection"],
        "subgroup_metrics": subgroup.to_dict(orient="records"),
        "feature_importance_top_20": importance.head(20).to_dict(orient="records"),
        "feature_importance_note": "Importance is model-specific descriptive association in this fitted sample, not causal influence or a deployment guarantee.",
        "systematic_error_investigation": {
            "largest_subgroup_mae": subgroup.sort_values("mae", ascending=False).head(10).to_dict(orient="records"),
            "largest_absolute_bias": subgroup.assign(abs_bias=subgroup["mean_signed_error"].abs()).sort_values("abs_bias", ascending=False).head(10).to_dict(orient="records"),
        },
        "visualizations": figure_paths,
        "limitations": [
            "This is a fixed-sample academic experiment, not a deployment-readiness assessment.",
            "Recorded destination is treated as a pre-trip proxy and may not be available before dispatch in every workflow.",
            "Centroid distance is straight-line zone-centroid distance, not road-network distance or meter distance.",
            "The fare target excludes tips, tolls, taxes, and other charges by definition; total_amount is a separate recorded customer charge.",
            "Sampling and model sizes are conservative; results may not generalize to other years, taxi types, cities, or operational feeds.",
            "Observed records contain fixed airport fares and unusual rate types; the model does not use RatecodeID and airport subgroup performance is reported separately.",
        ],
        "resource_usage": execution,
        "verdict": "PASS" if raw_unchanged and selected_family and all(path.exists() for path in [MODEL_METRICS_PATH, MODEL_CONFIGURATIONS_PATH, FEATURE_AVAILABILITY_PATH, SAMPLING_REPORT_PATH, SUBGROUP_METRICS_PATH, FEATURE_IMPORTANCE_PATH]) else "FAIL",
    }
    _write_json(ML_REPORT_PATH, report)
    return {"report": report, "execution": execution, "metrics": metrics_frame, "subgroup_metrics": subgroup, "feature_importance": importance}


def main(argv: Sequence[str] | None = None) -> int:
    """Run Sprint 4 from the command line and print a compact summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-ensure-sprint2", action="store_true", help="Require the cached Sprint 2 view to already exist")
    args = parser.parse_args(argv)
    summary = run_sprint4(ensure_sprint2=not args.no_ensure_sprint2)
    print(json.dumps({"selection": summary["report"]["selection"], "execution": summary["execution"], "verdict": summary["report"]["verdict"]}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
