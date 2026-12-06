"""Bounded-memory spatial clustering of NYC taxi zones for Sprint 6.

This module reuses the cached Sprint 3 pickup-zone KPI CSV and the official
taxi-zone shapefile.  It never rescans the raw trip records.  Zone centroids
are calculated in EPSG:26918 (metres), reported in kilometres, and combined
with a standardized log-demand feature for a small DBSCAN comparison.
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
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import sprint2_eda as sprint2
import sprint3_aggregation as sprint3
from download_data import RESULTS_DIR


LOGGER = logging.getLogger("nyc_taxi_sprint6")

CLUSTER_DIR = RESULTS_DIR / "clustering"
FIGURE_DIR = CLUSTER_DIR / "figures"
ZONE_KPI_PATH = RESULTS_DIR / "aggregation" / "zone_kpis.csv"
GEOMETRY_PATH = sprint3.GEOMETRY_PATH
ZONE_CLUSTERS_PATH = CLUSTER_DIR / "zone_clusters.csv"
CLUSTER_SUMMARY_PATH = CLUSTER_DIR / "cluster_summary.csv"
PARAMETER_COMPARISON_PATH = CLUSTER_DIR / "parameter_comparison.csv"
MODEL_CONFIGURATIONS_PATH = CLUSTER_DIR / "model_configurations.json"
CLUSTER_REPORT_PATH = CLUSTER_DIR / "clustering_report.json"
EXECUTION_REPORT_PATH = RESULTS_DIR / "sprint6_execution_report.json"

PROJECTED_CRS = "EPSG:26918"
GEOGRAPHIC_CRS = "EPSG:4326"
SPATIAL_SCALE_KM = 5.0
MIN_SAMPLES = 4
PARAMETER_GRID = [
    {"eps": 0.80, "min_samples": MIN_SAMPLES},
    {"eps": 1.00, "min_samples": MIN_SAMPLES},
    {"eps": 1.20, "min_samples": MIN_SAMPLES},
]
OUTPUT_RESERVE_BYTES = 64 * 1024**2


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
    """Write a small UTF-8 JSON artifact with non-finite values normalized."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _utc_now() -> str:
    """Return the current UTC timestamp as an ISO string."""
    return datetime.now(UTC).isoformat()


def _max_rss_mb() -> float:
    """Return this process's peak resident memory in megabytes."""
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if platform.system() == "Darwin":
        return raw / (1024.0 * 1024.0)
    return raw / 1024.0


def load_pickup_zone_demand(path: Path = ZONE_KPI_PATH) -> pd.DataFrame:
    """Load cached Sprint 3 pickup-zone demand without reading raw trips.

    Inputs: the Sprint 3 ``zone_kpis.csv`` path.  Output: one row per known
    pickup zone with a positive zone identifier and pickup trip count.
    """
    if not path.exists():
        raise FileNotFoundError(f"Cached zone aggregation not found: {path}")
    frame = pd.read_csv(path)
    required = {"zone_role", "zone_id", "zone_name", "borough", "known_spatial", "eligible_trip_count"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Zone KPI file is missing columns: {sorted(missing)}")
    pickup = frame[(frame["zone_role"] == "pickup") & (frame["known_spatial"].astype(bool)) & (frame["zone_id"] > 0)].copy()
    pickup["zone_id"] = pickup["zone_id"].astype(int)
    pickup["eligible_trip_count"] = pd.to_numeric(pickup["eligible_trip_count"], errors="raise").astype(float)
    if pickup["zone_id"].duplicated().any() or (pickup["eligible_trip_count"] < 0).any():
        raise ValueError("Pickup zone demand must have unique IDs and non-negative demand")
    return pickup.reset_index(drop=True)


def calculate_zone_centroids(geometry_path: Path = GEOMETRY_PATH) -> pd.DataFrame:
    """Calculate projected centroid coordinates and geographic lon/lat.

    Inputs: official taxi-zone shapefile.  Output: LocationID, zone metadata,
    centroid x/y in EPSG:26918 kilometres, and EPSG:4326 longitude/latitude.
    EPSG:26918 is a metre-based UTM projection appropriate for New York City.
    """
    if not geometry_path.exists():
        raise FileNotFoundError(f"Official taxi-zone geometry not found: {geometry_path}")
    geometry = gpd.read_file(geometry_path)
    if geometry.crs is None:
        raise ValueError("Official geometry has no CRS")
    projected = geometry.to_crs(PROJECTED_CRS)
    centroids = projected.geometry.centroid
    geographic = gpd.GeoSeries(centroids, crs=PROJECTED_CRS).to_crs(GEOGRAPHIC_CRS)
    result = pd.DataFrame(
        {
            "zone_id": projected["LocationID"].astype(int),
            "geometry_zone_name": projected["zone"].astype(str),
            "geometry_borough": projected["borough"].astype(str),
            "centroid_x_km": centroids.x.to_numpy(dtype=float) / 1000.0,
            "centroid_y_km": centroids.y.to_numpy(dtype=float) / 1000.0,
            "centroid_longitude": geographic.x.to_numpy(dtype=float),
            "centroid_latitude": geographic.y.to_numpy(dtype=float),
        }
    )
    if result["zone_id"].duplicated().any() or result["centroid_x_km"].isna().any():
        raise ValueError("Centroid table must have unique zone IDs and finite coordinates")
    return result


def build_clustering_frame(demand: pd.DataFrame, centroids: pd.DataFrame) -> pd.DataFrame:
    """Join pickup demand to official centroids and create scaled features.

    Demand is transformed as ``log1p(trips)`` before standardization to reduce
    airport/central-zone dominance.  Coordinates remain in kilometres but are
    divided by 5 km so one DBSCAN feature unit represents a neighbourhood-scale
    geographic displacement.  The log-demand z-score is the comparable demand
    feature supplied to DBSCAN.
    """
    frame = demand.merge(centroids, on="zone_id", how="inner", validate="one_to_one")
    if len(frame) < 2:
        raise ValueError("At least two demand zones are needed for clustering")
    frame["log_demand"] = np.log1p(frame["eligible_trip_count"].to_numpy(dtype=float))
    frame["demand_z"] = StandardScaler().fit_transform(frame[["log_demand"]]).ravel()
    frame["x_scaled"] = frame["centroid_x_km"] / SPATIAL_SCALE_KM
    frame["y_scaled"] = frame["centroid_y_km"] / SPATIAL_SCALE_KM
    frame["demand_total"] = frame["eligible_trip_count"]
    return frame


def clustering_features(frame: pd.DataFrame) -> np.ndarray:
    """Return the three DBSCAN features: scaled x, scaled y, and demand z-score."""
    columns = ["x_scaled", "y_scaled", "demand_z"]
    if not set(columns).issubset(frame.columns):
        raise ValueError(f"Clustering frame is missing features: {columns}")
    values = frame[columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Clustering features must be finite")
    return values


def run_dbscan(frame: pd.DataFrame, *, eps: float, min_samples: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fit DBSCAN with Euclidean distance and summarize its labels."""
    if eps <= 0 or min_samples < 2:
        raise ValueError("DBSCAN eps must be positive and min_samples at least two")
    features = clustering_features(frame)
    estimator = DBSCAN(eps=float(eps), min_samples=int(min_samples), metric="euclidean")
    labels = estimator.fit_predict(features)
    labeled = frame.copy()
    labeled["cluster"] = labels.astype(int)
    non_noise = labeled[labeled["cluster"] >= 0]
    cluster_count = int(non_noise["cluster"].nunique())
    noise_count = int((labeled["cluster"] == -1).sum())
    silhouette: float | None = None
    if cluster_count >= 2 and len(non_noise) > cluster_count:
        silhouette = float(silhouette_score(features[labeled["cluster"].to_numpy() >= 0], non_noise["cluster"], metric="euclidean"))
    metrics = {
        "eps": float(eps),
        "min_samples": int(min_samples),
        "cluster_count": cluster_count,
        "noise_zone_count": noise_count,
        "noise_share": noise_count / len(labeled),
        "silhouette_score": silhouette,
        "silhouette_applicable": silhouette is not None,
        "zone_count": int(len(labeled)),
        "total_demand": float(labeled["demand_total"].sum()),
    }
    return labeled, metrics


def compare_parameters(frame: pd.DataFrame, parameter_grid: Sequence[Mapping[str, Any]] = PARAMETER_GRID) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """Compare a small DBSCAN grid and select the best valid silhouette."""
    comparisons: list[dict[str, Any]] = []
    fitted: list[tuple[pd.DataFrame, dict[str, Any]]] = []
    for parameters in parameter_grid:
        labeled, metrics = run_dbscan(frame, eps=float(parameters["eps"]), min_samples=int(parameters["min_samples"]))
        comparisons.append(metrics)
        fitted.append((labeled, metrics))
    applicable = [item for item in fitted if item[1]["silhouette_applicable"]]
    if applicable:
        selected_frame, selected_metrics = max(
            applicable,
            key=lambda item: (float(item[1]["silhouette_score"]), -int(item[1]["noise_zone_count"])),
        )
        selection_rule = "highest silhouette score among configurations with at least two non-noise clusters"
    else:
        selected_frame, selected_metrics = min(fitted, key=lambda item: (int(item[1]["noise_zone_count"]), -int(item[1]["cluster_count"])))
        selection_rule = "minimum noise, then maximum cluster count; silhouette not mathematically applicable"
    return pd.DataFrame(comparisons), selected_metrics | {"selection_rule": selection_rule}, selected_frame


def summarize_clusters(frame: pd.DataFrame, selected_metrics: Mapping[str, Any]) -> pd.DataFrame:
    """Return cluster size, demand, share, and geographic summaries."""
    rows: list[dict[str, Any]] = []
    for cluster, group in frame.groupby("cluster", sort=True):
        demand = float(group["demand_total"].sum())
        rows.append(
            {
                "cluster": int(cluster),
                "is_noise": bool(cluster == -1),
                "zone_count": int(len(group)),
                "total_demand": demand,
                "demand_share": demand / float(frame["demand_total"].sum()),
                "mean_demand": float(group["demand_total"].mean()),
                "centroid_x_km": float(group["centroid_x_km"].mean()),
                "centroid_y_km": float(group["centroid_y_km"].mean()),
                "min_x_km": float(group["centroid_x_km"].min()),
                "max_x_km": float(group["centroid_x_km"].max()),
                "min_y_km": float(group["centroid_y_km"].min()),
                "max_y_km": float(group["centroid_y_km"].max()),
                "boroughs": ", ".join(sorted(group["borough"].astype(str).unique())),
            }
        )
    summary = pd.DataFrame(rows)
    if abs(float(summary["demand_share"].sum()) - 1.0) > 1e-9:
        raise AssertionError("Cluster demand shares do not reconcile")
    return summary


def _cluster_color(cluster: int) -> str:
    """Return a stable color for a cluster label."""
    if cluster == -1:
        return "#7f7f7f"
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf"]
    return palette[cluster % len(palette)]


def create_visualizations(frame: pd.DataFrame, summary: pd.DataFrame) -> dict[str, str]:
    """Write exactly three lightweight offline Plotly JSON figures."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    geographic = go.Figure()
    for cluster in sorted(frame["cluster"].unique()):
        subset = frame[frame["cluster"] == cluster]
        label = "Noise zones" if cluster == -1 else f"Cluster {cluster}"
        geographic.add_trace(
            go.Scattergeo(
                lon=subset["centroid_longitude"],
                lat=subset["centroid_latitude"],
                text=subset["zone_name"],
                customdata=np.column_stack([subset["zone_id"], subset["demand_total"]]),
                mode="markers",
                name=label,
                marker={"size": 7, "color": _cluster_color(int(cluster)), "opacity": 0.85},
                hovertemplate="%{text}<br>Zone %{customdata[0]}<br>Demand %{customdata[1]:,.0f}<extra>" + label + "</extra>",
            )
        )
    geographic.update_geos(fitbounds="locations", visible=True, showcountries=True, showland=True, landcolor="#f5f5f5")
    geographic.update_layout(title="NYC taxi-zone DBSCAN clusters", template="plotly_white", margin={"l": 20, "r": 20, "t": 60, "b": 20})
    path = FIGURE_DIR / "spatial_clusters_map.json"
    geographic.write_json(path)
    paths["spatial_clusters_map"] = str(path)

    demand = go.Figure()
    ordered = summary.sort_values("total_demand", ascending=False)
    labels = ["Noise" if int(cluster) == -1 else f"Cluster {int(cluster)}" for cluster in ordered["cluster"]]
    demand.add_trace(go.Bar(x=labels, y=ordered["total_demand"], marker_color=[_cluster_color(int(cluster)) for cluster in ordered["cluster"]], hovertemplate="%{x}<br>Demand %{y:,.0f}<extra></extra>"))
    demand.update_layout(title="Pickup demand by spatial cluster", xaxis_title="Cluster", yaxis_title="Eligible pickup trips", template="plotly_white")
    path = FIGURE_DIR / "pickup_demand_by_cluster.json"
    demand.write_json(path)
    paths["pickup_demand_by_cluster"] = str(path)

    scatter = go.Figure()
    for cluster in sorted(frame["cluster"].unique()):
        subset = frame[frame["cluster"] == cluster]
        label = "Noise zones" if cluster == -1 else f"Cluster {cluster}"
        scatter.add_trace(go.Scatter(x=subset["centroid_x_km"], y=subset["centroid_y_km"], mode="markers+text", text=subset["zone_name"], textposition="top center", name=label, marker={"size": 8, "color": _cluster_color(int(cluster))}, customdata=subset[["zone_id", "demand_total"]], hovertemplate="%{text}<br>Zone %{customdata[0]}<br>Demand %{customdata[1]:,.0f}<extra>" + label + "</extra>"))
    scatter.update_layout(title="Spatial centroid scatter with cluster labels", xaxis_title="Centroid easting (km, EPSG:26918)", yaxis_title="Centroid northing (km, EPSG:26918)", template="plotly_white")
    path = FIGURE_DIR / "spatial_cluster_scatter.json"
    scatter.write_json(path)
    paths["spatial_cluster_scatter"] = str(path)
    return paths


def run_sprint6(*, ensure_sprint3: bool = False) -> dict[str, Any]:
    """Run Sprint 6 from cached Sprint 3 aggregates and official geometry.

    Inputs are the cached zone KPI CSV and geometry path.  Outputs are compact
    CSV/JSON artifacts, three Plotly figures, and a resource execution report.
    ``ensure_sprint3`` is retained for API consistency but is false by default
    to prevent an unnecessary raw-data rescan.
    """
    del ensure_sprint3
    started = time.perf_counter()
    started_at_utc = _utc_now()
    start_budget = sprint2.assert_resource_budget(reserve_bytes=OUTPUT_RESERVE_BYTES, context="Sprint 6 startup")
    CLUSTER_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    source_start = {"zone_kpi_path": str(ZONE_KPI_PATH), "geometry_path": str(GEOMETRY_PATH)}
    demand = load_pickup_zone_demand()
    centroids = calculate_zone_centroids()
    frame = build_clustering_frame(demand, centroids)
    parameter_comparison, selected_metrics, labeled = compare_parameters(frame)
    summary = summarize_clusters(labeled, selected_metrics)
    known_demand_total = int(demand["eligible_trip_count"].sum())
    clustered_demand_total = int(labeled["demand_total"].sum())
    unmatched_known_demand = known_demand_total - clustered_demand_total
    if unmatched_known_demand < 0:
        raise AssertionError("Mapped demand cannot exceed known pickup demand")
    labeled.to_csv(ZONE_CLUSTERS_PATH, index=False)
    summary.to_csv(CLUSTER_SUMMARY_PATH, index=False)
    parameter_comparison.to_csv(PARAMETER_COMPARISON_PATH, index=False)
    configurations = {
        "algorithm": "DBSCAN",
        "metric": "euclidean",
        "features": ["centroid_x_km / 5", "centroid_y_km / 5", "zscore(log1p(eligible_trip_count))"],
        "spatial_scale_km": SPATIAL_SCALE_KM,
        "parameter_grid": PARAMETER_GRID,
        "selected": {"eps": selected_metrics["eps"], "min_samples": selected_metrics["min_samples"], "selection_rule": selected_metrics["selection_rule"]},
    }
    _write_json(MODEL_CONFIGURATIONS_PATH, configurations)
    visualizations = create_visualizations(labeled, summary)
    cluster_records = summary.to_dict(orient="records")
    report: dict[str, Any] = {
        "pipeline": "sprint6_clustering",
        "source": source_start,
        "source_rows": {
            "known_pickup_zones_in_kpi": int(len(demand)),
            "known_pickup_zones_clustered": int(len(labeled)),
            "known_pickup_demand_trips": known_demand_total,
            "clustered_mapped_demand_trips": clustered_demand_total,
            "known_demand_without_matching_geometry": unmatched_known_demand,
            "known_zones_without_matching_geometry": int(len(demand) - len(labeled)),
            "official_geometry_zones": int(len(centroids)),
        },
        "coordinate_system": {"source_crs": "EPSG:2263", "projected_crs": PROJECTED_CRS, "geographic_crs": GEOGRAPHIC_CRS, "centroid_units": "kilometres"},
        "methodology": {
            "algorithm": "DBSCAN",
            "distance_metric": "Euclidean distance on x/5 km, y/5 km, and standardized log-demand",
            "feature_scaling": "log1p transforms heavy-tailed trips; demand is z-standardized; projected coordinates are measured in kilometres and scaled so 5 km equals one spatial feature unit",
            "eps_interpretation": "Neighbourhood radius in the combined scaled feature space",
            "min_samples_interpretation": "At least four zones in a DBSCAN neighbourhood to form a core region",
            "noise_interpretation": "Noise means insufficient density under this configuration, not an anomalous or invalid taxi zone",
        },
        "parameter_comparison": parameter_comparison.to_dict(orient="records"),
        "selected_configuration": selected_metrics,
        "cluster_summary": cluster_records,
        "visualizations": visualizations,
        "limitations": [
            "Clustering uses zone centroids, so irregular zone shapes and cross-water geometry are simplified.",
            "Demand is a 2024 aggregate and is not adjusted for exposure, time, weather, or zone area.",
            "The combined distance is a scaled Euclidean feature distance, not a road-network or travel-time distance.",
            "Unknown pickup IDs cannot be mapped and are excluded from spatial clustering; DBSCAN noise zones are not automatically anomalies.",
        ],
        "resource_usage": {},
        "artifacts": {
            "zone_clusters": str(ZONE_CLUSTERS_PATH),
            "cluster_summary": str(CLUSTER_SUMMARY_PATH),
            "parameter_comparison": str(PARAMETER_COMPARISON_PATH),
            "model_configurations": str(MODEL_CONFIGURATIONS_PATH),
        },
        "status": "PASS",
    }
    end_budget = sprint2.resource_budget_snapshot()
    report["resource_usage"] = {
        "wall_time_seconds": float(time.perf_counter() - started),
        "max_rss_mb_process": _max_rss_mb(),
        "start_resource_budget": start_budget,
        "end_resource_budget": end_budget,
        "temporary_directory_bytes": int(sprint2.directory_size_bytes(sprint2.TEMP_DIR)),
    }
    _write_json(CLUSTER_REPORT_PATH, report)
    execution = {
        "pipeline": "sprint6_clustering",
        "started_at_utc": started_at_utc,
        "finished_at_utc": _utc_now(),
        "wall_time_seconds": report["resource_usage"]["wall_time_seconds"],
        "max_rss_mb_process": report["resource_usage"]["max_rss_mb_process"],
        "start_resource_budget": start_budget,
        "end_resource_budget": end_budget,
        "temporary_directory_bytes": report["resource_usage"]["temporary_directory_bytes"],
        "raw_rescan_performed": False,
        "artifacts": [str(path) for path in (ZONE_CLUSTERS_PATH, CLUSTER_SUMMARY_PATH, PARAMETER_COMPARISON_PATH, MODEL_CONFIGURATIONS_PATH, CLUSTER_REPORT_PATH)],
    }
    _write_json(EXECUTION_REPORT_PATH, execution)
    return {"report": report, "execution": execution, "zone_clusters": labeled, "cluster_summary": summary}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for cached Sprint 6 clustering."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-ensure-sprint3", action="store_true", help="Use the cached Sprint 3 outputs only")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    summary = run_sprint6(ensure_sprint3=not args.no_ensure_sprint3)
    report = summary["report"]
    selected = report["selected_configuration"]
    print(f"Zones clustered: {report['source_rows']['known_pickup_zones_clustered']}")
    print(f"Selected DBSCAN: eps={selected['eps']}, min_samples={selected['min_samples']}")
    print(f"Clusters: {selected['cluster_count']}; noise zones: {selected['noise_zone_count']}")
    print(f"Cluster report: {CLUSTER_REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
