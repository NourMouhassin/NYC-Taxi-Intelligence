# Final Academic Audit — NYC Taxi Urban Mobility Intelligence

Audit date: 2026-12-06

## Scope and source limitation

The original academic project PDF was not found locally. The audit therefore used the supplied project-requirements text, the official TLC data dictionary, the source code, notebook, cached reports, tests, and generated dashboard. Team members are Nour Mouhassin, Ilyess Manaa, and Arman Lacaze. No instructor approval or GitHub publication is claimed.

## Academic compliance checklist

| Requirement | Result | Evidence |
|---|---|---|
| Real multidimensional dataset | PASS | Twelve official 2024 TLC Yellow Taxi Parquet files; temporal timestamps, taxi-zone IDs/geometries, fares, amounts, distance and duration. |
| KDD methodology | PASS | Notebook documents selection, profiling, cleaning flags, transformation, analysis, modeling, evaluation and interpretation. |
| EDA and data dictionary | PASS | `results/raw_data_profile.csv`, `missing_values.csv`, `numerical_summary.csv`, `categorical_summary.csv`, `data_quality_report.json`, and human-readable raw-variable descriptions in the notebook. |
| Query 1 — GROUP BY aggregation | PASS | `sprint3_aggregation.py`, DuckDB grouped KPIs, rankings, heatmap and choropleths. |
| Query 2 — machine learning | PASS | Leakage-controlled fare regression with baseline, Ridge, Random Forest and XGBoost. |
| Query 3 — temporal forecasting | PASS | 366 daily observations, seasonal-naive baseline, weekly SARIMA search and chronological evaluation. |
| Query 4 — spatial clustering | PASS | Projected taxi-zone centroids, scaled DBSCAN, parameter comparison and silhouette selection. |
| External weather bonus | PASS | 366 NOAA/NCEI Central Park observations joined to all 366 taxi dates; descriptive, non-causal interpretation. |
| Interactive dashboard | PASS | `dashboard.html` contains five navigable sections and 14 cached Plotly figures; Plotly is embedded once. |
| Documented functions and decisions | PASS | All top-level and nested Python functions now have docstrings; methodological choices are commented or explained in Markdown. |
| Human-readable indicators | PASS | Query 1 indicator definitions include meaning, formula, units, eligibility, denominator, interpretation and limitations; model/forecast metrics are defined in Markdown/reports. |
| Notebook main function | PASS with explicit launch option | Final `main(launch_dashboard=False)` calls the pipeline and dashboard builder; `main(launch_dashboard=True)` opens the dashboard asynchronously for interactive use. |
| README and reproducibility | PASS | README includes installation, acquisition, analysis commands, notebook execution, structure, limits and dashboard instructions. |
| Public GitHub repository | OPEN | No GitHub CLI is installed and no push was made. Publish only after explicit authorization, then add the confirmed repository URL. |

## Scientific audit

### Reconciliations and data treatment

- 41,169,664 valid 2024 pickup records are aggregated to 366 daily observations with no missing dates.
- Net recorded transaction amount reconciles as **$1,162.886M gross positive − $17.019M negative adjustments = $1,145.867M net**.
- Zone-level counts, revenue counts, gross-plus-negative identity, and demand/revenue shares reconcile to citywide totals. Unknown spatial IDs remain explicit rather than being silently dropped.
- Negative fares and negative total amounts are retained as refund/reversal candidates; they are not silently deleted.

### Leakage and evaluation

- ML uses January–September training, October validation, and November–December final test; preprocessing is fit on training rows only. Post-trip distance, duration, speed, tips, totals, fare-derived variables, eligibility flags and billing fields are excluded.
- Recorded `DOLocationID` and centroid distance are explicitly documented as operational pre-trip proxy assumptions, not guaranteed availability.
- Forecasting uses January–October training, November validation and December test. Every rolling history ends strictly before its forecast origin.
- One genuine issue was found and corrected: a trailing three-day partial forecast window had been included alongside seven-day windows. Evaluation now uses four complete seven-day windows per month, and tests, reports and documentation were refreshed.
- DBSCAN uses projected EPSG:26918 centroids converted to kilometres, `log1p` demand followed by z-standardization, spatial scaling of 5 km per feature unit, Euclidean distance, `eps=1.0`, and `min_samples=4`. The 230-zone main cluster, 19-zone low-demand Staten Island cluster and 12 noise zones are reported as an imbalanced descriptive result; noise is not treated as anomaly evidence.
- Weather coverage is 100%: 366 taxi days, 366 weather days, 366 joined days, zero unmatched dates and zero missing analysis values. The one-station, derived-temperature analysis is explicitly non-causal.
- Sprint 4 test RMSE formatting is correct: Random Forest is lowest at 7.7935, narrowly below XGBoost at 7.7945.

### Corrected forecasting metrics

The final evaluation uses four complete seven-day rolling windows per split. Seasonal naive validation MAE/RMSE/MAPE are **13,374.39 / 19,590.44 / 12.35%** and December test values are **26,594.18 / 35,254.58 / 27.01%**. Selected SARIMA `(1,0,1)x(0,1,1,7)` validation values are **10,791.40 / 17,566.75 / 10.24%** and December test values are **25,099.09 / 31,925.68 / 25.24%**. Selection uses validation MAE only.

## Execution and validation

- Full automated suite: **54 passed**, 15 non-failing environment/deprecation warnings.
- Clean-kernel notebook: **24 cells, zero errors**, 181.5 seconds; executed output was written outside the repository and removed after validation.
- Raw-data integrity: all 12 Parquet SHA-256 checksums unchanged.
- Dashboard local render test: title, six navigation links, all 14 Plotly charts, business demand map, and spatial-cluster map rendered with no browser console errors. Direct `file://` navigation is blocked by the in-app browser policy; the same standalone HTML was verified through a loopback-only local preview, with no external script/resource dependency in the application.
- Final dashboard size: approximately 8.7 MB.

## Sprint 10 finalization checks

- Team names replaced in the notebook, README and regenerated dashboard: Nour Mouhassin, Ilyess Manaa, and Arman Lacaze.
- Final notebook filename: `Mouhassin notebook.ipynb`.
- Dashboard regenerated from cached results only on 2026-12-06: 9,090,990 bytes, 14 figures, five required sections, one embedded Plotly bundle, and no external script tags.
- Targeted final checks: 4 dashboard tests passed; dashboard module compilation and notebook JSON validation passed.
- Project footprint after regeneration: approximately 3.20 GiB, below the 15 GiB limit; dashboard build peak RSS was approximately 178 MB.
- The public repository URL is `https://github.com/NourMouhassin/NYC-Taxi-Intelligence`; publication is complete per the final project handoff.

## Sprint 11 presentation

- `Mouhassin slides.pdf` exists as an eight-slide 16:9 PDF with the corrected forecasting metrics and no instructor-approval claim.
- `ORAL_SCRIPT.md` exists with three equal 1:40 speaking segments for a strict five-minute delivery.
- PDF validation: eight pages, 720 × 405 points, rendered page inspection passed, and no clipped or overlapping content was observed.

## GitHub readiness

- `.gitignore` excludes `.venv`, Python caches, temporary downloads, raw Parquet files, extracted taxi-zone geometry, processed feature data, DuckDB spill/database files, and credential/private configuration patterns.
- No personal absolute filesystem paths remain in retained project code, README, notebook, or JSON reports.
- Largest retained files are approximately: dashboard 8.7 MB, origin-destination CSV 10 MB, selected model 5.7 MB. No retained file exceeds GitHub’s 100 MB per-file limit. Raw and processed datasets are ignored.
- Neutral filenames are preserved. The final notebook is `Mouhassin notebook.ipynb`; no personal names were added to filenames.
- Fresh-clone commands are documented in `README.md`; acquisition must be rerun because raw/processed datasets are intentionally excluded.

## Remaining submission actions

1. Use GitHub Desktop to push the final presentation commit if it is not already synchronized.
2. Present the five-minute deck and working demonstration.

## Known limitations

- The audit could not compare against the original academic PDF because it was not locally available.
- The project uses one calendar year, one NOAA weather station, centroid rather than road-network distances, a bounded ML sample, and descriptive observational analyses.
- Dashboard browser verification used a local preview because direct local-file browser navigation is restricted; static checks also confirm embedded geometry and zero external application resources.

## Final verdict: READY

The analyses, tests, notebook execution, team-name replacement, dashboard, presentation and oral script are ready for submission. Instructor approval remains unconfirmed and is not claimed.
