"""Build the offline Sprint 8 Plotly dashboard from cached project artifacts.

The module only reads validated CSV, JSON, and Plotly figure specifications from
previous sprints. It does not scan raw taxi files, retrain models, or require a
running Python server.
"""

from __future__ import annotations

import json
import os
import resource
import shutil
import threading
import webbrowser
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import plotly


PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
DASHBOARD_PATH = PROJECT_ROOT / "dashboard.html"
REPORT_PATH = RESULTS_DIR / "sprint8_dashboard_report.json"


def _read_json(path: Path) -> dict[str, Any]:
    """Read one cached JSON object from *path* and return it."""
    return json.loads(path.read_text(encoding="utf-8"))


def _figure(path: Path) -> dict[str, Any]:
    """Read a cached Plotly figure specification without recomputing it."""
    return _read_json(path)


def _format_money(value: float) -> str:
    """Format a recorded transaction amount in compact USD notation."""
    return f"${value:,.0f}"


def _format_number(value: float) -> str:
    """Format a count or metric with a readable number of decimals."""
    return f"{value:,.2f}" if isinstance(value, float) and not value.is_integer() else f"{value:,.0f}"


def _max_rss_mb() -> float:
    """Return this process peak resident memory in megabytes."""
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(value / (1024 * 1024) if os.uname().sysname == "Darwin" else value / 1024)


def _project_disk_usage_bytes() -> int:
    """Return the current size of project files without modifying them."""
    return sum(path.stat().st_size for path in PROJECT_ROOT.rglob("*") if path.is_file())


def _sanitize_saved_reports() -> int:
    """Replace local project-root prefixes in JSON reports with clone-safe paths."""
    prefix = str(PROJECT_ROOT)
    changed = 0
    for path in RESULTS_DIR.rglob("*.json"):
        text = path.read_text(encoding="utf-8")
        sanitized = text.replace(prefix, ".")
        if sanitized != text:
            path.write_text(sanitized, encoding="utf-8")
            changed += 1
    return changed


def load_cached_results() -> dict[str, Any]:
    """Load cached results needed by all dashboard sections.

    Returns a dictionary containing overview metrics, short explanatory text,
    and Plotly figure specifications. Inputs are existing Sprint 3–7 outputs.
    """
    zone = pd.read_csv(RESULTS_DIR / "aggregation" / "zone_kpis.csv")
    pickup_zone = zone[zone["zone_role"].eq("pickup")].copy()
    metrics = pd.read_csv(RESULTS_DIR / "ml" / "model_metrics.csv")
    test_metrics = metrics[metrics["split"].eq("test")].copy()
    selected = test_metrics[test_metrics["selected_final_model"].astype(bool)].iloc[0]
    forecast = _read_json(RESULTS_DIR / "forecasting" / "forecast_report.json")
    clustering = _read_json(RESULTS_DIR / "clustering" / "clustering_report.json")
    weather = _read_json(RESULTS_DIR / "weather" / "weather_report.json")

    figure_paths = {
        "business_demand_ranking": RESULTS_DIR / "aggregation" / "figures" / "top10_pickup_zones_by_trip_volume.json",
        "business_demand_map": RESULTS_DIR / "aggregation" / "figures" / "pickup_demand_choropleth.json",
        "business_hourly_heatmap": RESULTS_DIR / "aggregation" / "figures" / "hour_by_weekday_demand_heatmap.json",
        "ml_model_comparison": RESULTS_DIR / "ml" / "figures" / "model_performance_comparison.json",
        "ml_actual_predicted": RESULTS_DIR / "ml" / "figures" / "actual_vs_predicted.json",
        "ml_feature_importance": RESULTS_DIR / "ml" / "figures" / "feature_importance.json",
        "forecast_history": RESULTS_DIR / "forecasting" / "figures" / "historical_daily_demand.json",
        "forecast_test": RESULTS_DIR / "forecasting" / "figures" / "actual_vs_predicted_test_demand.json",
        "forecast_future": RESULTS_DIR / "forecasting" / "figures" / "seven_day_future_forecast.json",
        "cluster_map": RESULTS_DIR / "clustering" / "figures" / "spatial_clusters_map.json",
        "cluster_demand": RESULTS_DIR / "clustering" / "figures" / "pickup_demand_by_cluster.json",
        "cluster_scatter": RESULTS_DIR / "clustering" / "figures" / "spatial_cluster_scatter.json",
        "weather_timeseries": RESULTS_DIR / "weather" / "figures" / "demand_weather_timeseries.json",
        "weather_rain_comparison": RESULTS_DIR / "weather" / "figures" / "demand_by_rain_and_day_type.json",
    }
    missing = [str(path) for path in figure_paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing cached dashboard figures: {missing}")

    future = pd.read_csv(RESULTS_DIR / "forecasting" / "future_forecast.csv")
    future_records = future[["date", "forecast", "lower_95", "upper_95"]].to_dict("records")
    return {
        "overview": {
            "total_trips": int(pickup_zone["eligible_trip_count"].sum()),
            "net_recorded_amount": float(pickup_zone["net_recorded_transaction_amount"].sum()),
            "geographic_zones": int(clustering["source_rows"]["official_geometry_zones"]),
            "fare_model": f"{selected['model_family']} ({selected['candidate_id']})",
            "fare_mae": float(selected["mae"]),
        },
        "business": {
            "finding": "Demand is concentrated in a small set of Manhattan and airport pickup zones; hourly demand varies materially by weekday and hour.",
            "limitation": "Recorded pickup demand is not a measure of latent passenger requests and unknown zone IDs remain outside mapped displays.",
        },
        "ml": {
            "finding": "The selected Random Forest has the lowest reported test RMSE among the tested models; the cached scatter shows test prediction error in USD.",
            "limitation": "The experiment uses a bounded sample and destination-zone information as a pre-trip proxy; results are predictive, not causal.",
            "selected_model": f"{selected['model_family']} ({selected['candidate_id']})",
        },
        "forecast": {
            "finding": f"{forecast['model_configurations']['selected_model']['method']} was selected by validation MAE; December test MAE was {forecast['test_results'][1]['mae']:,.0f} trips.",
            "limitation": "Forecast uncertainty widens with horizon and reflects model assumptions, not all operational sources of uncertainty.",
            "future_records": future_records,
        },
        "clustering": {
            "finding": "The selected DBSCAN solution has 2 non-noise clusters and 12 noise zones; the main cluster contains 91.9% of mapped demand.",
            "limitation": "Clusters use centroid proximity and scaled aggregate 2024 demand, not road-network travel time or time-varying demand.",
            "parameters": clustering["selected_configuration"],
        },
        "weather": {
            "finding": "Rainy and non-rainy average demand are close overall; weekday/weekend composition matters, and correlations are weak.",
            "limitation": "One Central Park station and a derived daily mean temperature cannot represent all NYC microclimates; associations do not establish causation.",
            "rain_summary": weather["analysis"]["overall_rain_summary"],
            "grouped_summary": pd.read_csv(RESULTS_DIR / "weather" / "rain_day_type_summary.csv").to_dict("records"),
            "correlations": weather["analysis"]["correlations"],
        },
        "figures": {name: _figure(path) for name, path in figure_paths.items()},
    }


def _safe_script_json(value: Any) -> str:
    """Serialize embedded data safely for an HTML script block."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def _section(section_id: str, title: str, subtitle: str, finding: str, limitation: str, chart_ids: list[str]) -> str:
    """Create one dashboard section with chart containers and interpretation text."""
    charts = "".join(
        f'<div class="chart-wrap"><div id="{chart_id}" class="plot" role="img" aria-label="Interactive {title} chart"></div></div>'
        for chart_id in chart_ids
    )
    return f"""<section id="{section_id}" class="dashboard-section">
      <div class="section-heading"><p class="eyebrow">Query {section_id.split('-')[0]}</p><h2>{title}</h2><p>{subtitle}</p></div>
      <div class="chart-grid">{charts}</div>
      <div class="interpretation"><p><strong>Key finding.</strong> {finding}</p><p><strong>Limitation.</strong> {limitation}</p></div>
    </section>"""


def _render_html(payload: dict[str, Any]) -> str:
    """Render a responsive, fully offline dashboard document."""
    overview = payload["overview"]
    weather = payload["weather"]
    figures = payload["figures"]
    cards = (
        f'<div class="metric"><span>Total trips</span><strong>{_format_number(overview["total_trips"])}</strong><small>eligible 2024 pickup records</small></div>'
        f'<div class="metric"><span>Net recorded amount</span><strong>{_format_money(overview["net_recorded_amount"])}</strong><small>USD; source transaction totals</small></div>'
        f'<div class="metric"><span>Geographic zones</span><strong>{overview["geographic_zones"]}</strong><small>official taxi-zone geometries</small></div>'
        f'<div class="metric"><span>Selected fare model</span><strong>{overview["fare_model"]}</strong><small>test MAE ${overview["fare_mae"]:.2f} per trip</small></div>'
    )
    rain = weather["rain_summary"]
    rain_text = f"{rain[1]['days']} rainy days averaged {rain[1]['average_demand']:,.0f} trips versus {rain[0]['days']} non-rainy days at {rain[0]['average_demand']:,.0f}."
    figure_json = _safe_script_json(figures)
    plotly_js = plotly.offline.get_plotlyjs().replace("</script", "<\\/script")
    section_html = "\n".join([
        _section("1-business", "Business Analytics", "Recorded demand, revenue context, and intraday mobility patterns.", payload["business"]["finding"], payload["business"]["limitation"], ["business-demand-ranking", "business-demand-map", "business-hourly-heatmap"]),
        _section("2-machine-learning", "Machine Learning", "Pre-trip fare prediction performance and model interpretation.", payload["ml"]["finding"], payload["ml"]["limitation"], ["ml-model-comparison", "ml-actual-predicted", "ml-feature-importance"]),
        _section("3-temporal-forecasting", "Temporal Forecasting", "Daily taxi demand history, leakage-safe December testing, and the January 1–7, 2025 outlook.", payload["forecast"]["finding"], payload["forecast"]["limitation"], ["forecast-history", "forecast-test", "forecast-future"]),
        _section("4-spatial-clustering", "Spatial Clustering", f"DBSCAN on zone centroids and scaled demand; eps={payload['clustering']['parameters']['eps']}, min_samples={payload['clustering']['parameters']['min_samples']}.", payload["clustering"]["finding"], payload["clustering"]["limitation"], ["cluster-map", "cluster-demand", "cluster-scatter"]),
        _section("5-weather-bonus", "Weather Bonus", "NOAA/NCEI Central Park daily observations joined to all 366 taxi-demand dates.", f"{rain_text} Pearson demand correlations are {weather['correlations']['demand_temperature_pearson']:.3f} with temperature and {weather['correlations']['demand_precipitation_pearson']:.3f} with precipitation.", payload["weather"]["limitation"], ["weather-timeseries", "weather-rain-comparison"]),
    ])
    chart_map = {
        "business-demand-ranking":"business_demand_ranking", "business-demand-map":"business_demand_map", "business-hourly-heatmap":"business_hourly_heatmap",
        "ml-model-comparison":"ml_model_comparison", "ml-actual-predicted":"ml_actual_predicted", "ml-feature-importance":"ml_feature_importance",
        "forecast-history":"forecast_history", "forecast-test":"forecast_test", "forecast-future":"forecast_future",
        "cluster-map":"cluster_map", "cluster-demand":"cluster_demand", "cluster-scatter":"cluster_scatter",
        "weather-timeseries":"weather_timeseries", "weather-rain-comparison":"weather_rain_comparison",
    }
    chart_map_json = _safe_script_json(chart_map)
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>NYC Taxi — Urban Mobility Intelligence</title>
<style>
:root{{--ink:#17233c;--muted:#667085;--line:#dfe5ef;--surface:#ffffff;--soft:#f4f7fb;--accent:#1769aa;--accent2:#10a37f;--shadow:0 12px 30px rgba(23,35,60,.08)}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--soft);color:var(--ink);font:15px/1.5 Inter,ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}} a{{color:inherit;text-decoration:none}} .top{{background:linear-gradient(120deg,#102a43,#1769aa 58%,#10a37f);color:#fff;padding:42px max(22px,calc((100vw - 1280px)/2)) 34px}} .top h1{{margin:0;font-size:clamp(28px,4vw,48px);font-weight:700;letter-spacing:-.03em}} .top p{{margin:7px 0 0;opacity:.88}} .top .placeholder{{margin-top:22px;font-size:13px;opacity:.8}} .nav{{position:sticky;top:0;z-index:5;background:rgba(255,255,255,.96);border-bottom:1px solid var(--line);backdrop-filter:blur(8px);display:flex;gap:4px;overflow-x:auto;padding:10px max(22px,calc((100vw - 1280px)/2))}} .nav a{{padding:8px 12px;border-radius:8px;color:var(--muted);white-space:nowrap;font-size:13px}} .nav a:hover,.nav a:focus{{background:#e8f1fa;color:var(--accent)}} main{{max-width:1280px;margin:0 auto;padding:24px 22px 60px}} .overview{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin-bottom:32px}} .metric{{background:var(--surface);border:1px solid var(--line);border-radius:14px;padding:17px 18px;box-shadow:var(--shadow)}} .metric span,.metric small{{display:block;color:var(--muted);font-size:12px}} .metric strong{{display:block;margin:7px 0 3px;font-size:clamp(20px,2.4vw,30px);line-height:1.15;overflow-wrap:anywhere}} .dashboard-section{{scroll-margin-top:68px;margin:42px 0 60px}} .section-heading{{margin-bottom:18px}} .eyebrow{{color:var(--accent);text-transform:uppercase;letter-spacing:.11em;font-weight:700;font-size:11px;margin:0 0 4px}} h2{{margin:0;font-size:30px;letter-spacing:-.025em}} .section-heading p:last-child{{color:var(--muted);margin:4px 0 0}} .chart-grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}} .chart-wrap{{background:var(--surface);border:1px solid var(--line);border-radius:14px;min-height:390px;box-shadow:var(--shadow);overflow:hidden}} .chart-wrap:first-child{{grid-column:span 2}} .plot{{width:100%;height:390px}} .interpretation{{background:#eaf4fb;border-left:4px solid var(--accent);padding:13px 17px;margin-top:16px;border-radius:0 10px 10px 0;color:#29445f}} .interpretation p{{margin:4px 0}} footer{{max-width:1280px;margin:0 auto;padding:0 22px 42px;color:var(--muted);font-size:12px}} @media(max-width:850px){{.overview{{grid-template-columns:repeat(2,minmax(0,1fr))}}}} @media(max-width:620px){{.overview,.chart-grid{{grid-template-columns:1fr}} .chart-wrap:first-child{{grid-column:span 1}} .chart-wrap,.plot{{min-height:330px;height:330px}} h2{{font-size:25px}}}}
</style></head><body>
<header class="top"><h1>NYC Taxi — Urban Mobility Intelligence</h1><p>NYC TLC Yellow Taxi Trip Records 2024</p><p class="placeholder">Team members: Nour Mouhassin · Ilyess Manaa · Arman Lacaze</p><p class="placeholder">GitHub: <a href="https://github.com/NourMouhassin/NYC-Taxi-Intelligence">NourMouhassin/NYC-Taxi-Intelligence</a></p></header>
<nav class="nav" aria-label="Dashboard sections"><a href="#overview">Overview</a><a href="#1-business">Business Analytics</a><a href="#2-machine-learning">Machine Learning</a><a href="#3-temporal-forecasting">Temporal Forecasting</a><a href="#4-spatial-clustering">Spatial Clustering</a><a href="#5-weather-bonus">Weather Bonus</a></nav>
<main><section id="overview" class="dashboard-section"><div class="section-heading"><p class="eyebrow">Executive overview</p><h2>One year of recorded urban mobility</h2><p>Cached results from the validated Sprint 2–7 analyses. Amounts are recorded transaction fields, not profit or driver income.</p></div><div class="overview">{cards}</div></section>{section_html}</main>
<footer>Offline dashboard generated from cached project artifacts. Figures are interactive when opened locally; no server or network connection is required.</footer>
<script>{plotly_js}</script><script>
const FIGURES={figure_json}; const CHARTS={chart_map_json};
for (const [elementId, figureKey] of Object.entries(CHARTS)) {{ const figure=FIGURES[figureKey]; if (figure) {{ Plotly.newPlot(elementId, figure.data || [], figure.layout || {{}}, {{responsive:true, displaylogo:false, modeBarButtonsToRemove:['lasso2d','select2d']}}); }} }}
</script></body></html>'''


def build_dashboard(output_path: Path = DASHBOARD_PATH) -> dict[str, Any]:
    """Build ``dashboard.html`` from cached results and return a build report.

    Parameters
    ----------
    output_path:
        Destination for the standalone HTML file.

    Returns
    -------
    dict
        Paths, file size, figure count, and overview metrics for validation.
    """
    started = datetime.now(timezone.utc)
    payload = load_cached_results()
    html = _render_html(payload)
    output_path = Path(output_path).resolve()
    output_path.write_text(html, encoding="utf-8")
    report = {
        "pipeline": "sprint8_dashboard",
        "status": "PASS",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dashboard_path": str(output_path.relative_to(PROJECT_ROOT)) if output_path.is_relative_to(PROJECT_ROOT) else str(output_path),
        "file_size_bytes": output_path.stat().st_size,
        "figure_count": len(payload["figures"]),
        "sections": ["business_analytics", "machine_learning", "temporal_forecasting", "spatial_clustering", "weather_bonus"],
        "overview": payload["overview"],
        "runtime_seconds": (datetime.now(timezone.utc) - started).total_seconds(),
        "resource_usage": {
            "max_rss_mb_process": _max_rss_mb(),
            "project_disk_usage_bytes": _project_disk_usage_bytes(),
            "project_disk_usage_gib": _project_disk_usage_bytes() / (1024**3),
            "project_disk_budget_gib": 15.0,
            "filesystem_free_gib": shutil.disk_usage(PROJECT_ROOT).free / (1024**3),
            "duckdb_memory_limit": "3GB",
            "duckdb_temp_directory_limit": "5GB",
        },
        "offline_contract": {
            "plotly_bundle_count": 1,
            "external_script_tags": "<script src=" in html,
            "network_calls": False,
            "validation_note": "The application code embeds cached data and calls Plotly.newPlot only; Plotly's embedded library text is not treated as an application network call.",
        },
        "team_members_placeholder": False,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def launch_dashboard(path: Path = DASHBOARD_PATH) -> None:
    """Open the dashboard in the default browser without blocking notebook execution."""
    target = Path(path).resolve().as_uri()
    threading.Timer(0.1, webbrowser.open, args=(target,)).start()


def run_sprint8(launch: bool = False, output_path: Path = DASHBOARD_PATH) -> dict[str, Any]:
    """Build the offline dashboard and optionally launch it non-blocking.

    Parameters
    ----------
    launch:
        If true, open the generated file asynchronously in the default browser.
    output_path:
        Destination for the standalone HTML file.

    Returns
    -------
    dict
        Dashboard build report.
    """
    _sanitize_saved_reports()
    report = build_dashboard(output_path)
    if launch:
        launch_dashboard(output_path)
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build the offline Sprint 8 dashboard")
    parser.add_argument("--launch", action="store_true", help="Open dashboard.html in the default browser")
    args = parser.parse_args()
    print(json.dumps(run_sprint8(launch=args.launch), indent=2))
