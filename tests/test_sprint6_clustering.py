"""Essential offline contract tests for Sprint 6 spatial clustering."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import sprint6_clustering as clustering


def _synthetic_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "zone_id": range(8),
            "zone_name": [f"Zone {i}" for i in range(8)],
            "borough": ["A"] * 8,
            "eligible_trip_count": [100, 110, 90, 105, 10, 12, 11, 9],
            "centroid_x_km": [0.0, 0.4, 0.2, 0.5, 20.0, 20.3, 20.1, 20.4],
            "centroid_y_km": [0.0, 0.2, 0.4, 0.3, 20.0, 20.2, 20.4, 20.3],
            "centroid_longitude": [-74.0] * 8,
            "centroid_latitude": [40.7] * 8,
        }
    )


def test_clustering_frame_scales_log_demand_and_coordinates() -> None:
    source = _synthetic_frame()
    demand = source[["zone_id", "zone_name", "borough", "eligible_trip_count"]]
    centroids = source[["zone_id", "centroid_x_km", "centroid_y_km", "centroid_longitude", "centroid_latitude"]].assign(geometry_zone_name="x", geometry_borough="A")
    frame = clustering.build_clustering_frame(demand, centroids)
    assert frame["demand_z"].mean() == pytest.approx(0.0)
    assert frame.loc[0, "x_scaled"] == pytest.approx(0.0)
    assert frame.loc[4, "x_scaled"] == pytest.approx(4.0)
    assert clustering.clustering_features(frame).shape == (8, 3)


def test_dbscan_returns_labels_and_valid_silhouette_when_two_clusters_exist() -> None:
    source = _synthetic_frame()
    demand = source[["zone_id", "zone_name", "borough", "eligible_trip_count"]]
    centroids = source[["zone_id", "centroid_x_km", "centroid_y_km", "centroid_longitude", "centroid_latitude"]].assign(geometry_zone_name="x", geometry_borough="A")
    frame = clustering.build_clustering_frame(demand, centroids)
    labeled, metrics = clustering.run_dbscan(frame, eps=0.8, min_samples=3)
    assert len(labeled) == 8
    assert metrics["cluster_count"] >= 2
    assert metrics["silhouette_applicable"] is True
    assert np.isfinite(metrics["silhouette_score"])


def test_parameter_selection_uses_highest_applicable_silhouette() -> None:
    source = _synthetic_frame()
    demand = source[["zone_id", "zone_name", "borough", "eligible_trip_count"]]
    centroids = source[["zone_id", "centroid_x_km", "centroid_y_km", "centroid_longitude", "centroid_latitude"]].assign(geometry_zone_name="x", geometry_borough="A")
    frame = clustering.build_clustering_frame(demand, centroids)
    comparison, selected, labeled = clustering.compare_parameters(frame, [{"eps": 0.8, "min_samples": 3}, {"eps": 1.0, "min_samples": 3}])
    assert len(comparison) == 2
    assert selected["eps"] in {0.8, 1.0}
    assert len(labeled) == 8
    assert selected["selection_rule"].startswith("highest silhouette")


def test_cluster_summary_demand_shares_reconcile() -> None:
    source = _synthetic_frame()
    source["cluster"] = [0, 0, 0, 0, 1, 1, -1, -1]
    source["demand_total"] = source["eligible_trip_count"]
    summary = clustering.summarize_clusters(source, {"eps": 1.0})
    assert summary["zone_count"].sum() == 8
    assert summary["total_demand"].sum() == pytest.approx(source["eligible_trip_count"].sum())
    assert summary["demand_share"].sum() == pytest.approx(1.0)


def test_configuration_preserves_the_resource_and_no_rescan_contract() -> None:
    assert clustering.PROJECTED_CRS == "EPSG:26918"
    assert clustering.GEOGRAPHIC_CRS == "EPSG:4326"
    assert clustering.MIN_SAMPLES == 4
    assert clustering.PARAMETER_GRID
