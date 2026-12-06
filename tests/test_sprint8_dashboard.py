"""Targeted offline contract tests for the Sprint 8 dashboard."""

import json
from pathlib import Path

import sprint8_dashboard as dashboard


def test_cached_overview_uses_computed_results():
    """Overview values come from the cached aggregation and ML outputs."""
    payload = dashboard.load_cached_results()
    assert payload["overview"]["total_trips"] == 41_169_664
    assert payload["overview"]["geographic_zones"] == 263
    assert payload["overview"]["fare_model"].startswith("RandomForest")


def test_dashboard_has_all_required_sections_and_cached_figures():
    """All four queries and the weather bonus are represented in the build report."""
    report = json.loads(Path("results/sprint8_dashboard_report.json").read_text())
    assert report["status"] == "PASS"
    assert report["sections"] == [
        "business_analytics",
        "machine_learning",
        "temporal_forecasting",
        "spatial_clustering",
        "weather_bonus",
    ]
    assert report["figure_count"] == 14


def test_dashboard_is_offline_and_plotly_is_embedded_once():
    """The generated page has no external script tags or application network calls."""
    html = Path("dashboard.html").read_text(encoding="utf-8")
    assert "<script src=" not in html
    assert "fetch(" not in html.split("</script><script>", 1)[-1]
    assert "Plotly.newPlot(elementId" in html
    assert html.count("<!doctype html>") == 1


def test_notebook_json_is_valid_and_references_dashboard_hook():
    """The notebook remains valid JSON and integrates the non-blocking hook."""
    notebook = json.loads(Path("Mouhassin notebook.ipynb").read_text())
    source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    assert "import sprint8_dashboard as sprint8" in source
    assert "sprint8.run_sprint8(launch=launch_dashboard)" in source
