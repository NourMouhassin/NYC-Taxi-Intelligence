# NYC Taxi – Urban Mobility Intelligence

This repository contains the Sprint 1 acquisition foundation, Sprint 2 exploratory data analysis (EDA), data-quality audit, cleaning flags, feature-engineering layer, Sprint 3 business analytics, Sprint 4 pre-trip fare-prediction experiment, Sprint 5 daily demand forecasting, Sprint 6 spatial clustering, and a Sprint 7 external-weather bonus for the official 2024 NYC TLC Yellow Taxi records. The workflow follows the Knowledge Discovery in Databases (KDD) process and keeps the raw monthly Parquet files immutable.

Sprint 3 answers the first business aggregation question with exact DuckDB `GROUP BY` queries and reusable Plotly figure specifications. Sprint 4 adds leakage-safe supervised fare prediction. Sprint 5 adds a bounded-memory temporal demand forecast. Sprint 6 adds cached-data spatial clustering. Sprint 7 adds a concise NOAA weather enrichment bonus. Sprint 8 packages the cached results into a standalone offline dashboard.

## Team and repository

- Team leader: Nour Mouhassin
- Member 2: Ilyess Manaa
- Member 3: Arman Lacaze
- GitHub repository: [https://github.com/NourMouhassin/NYC-Taxi-Intelligence](https://github.com/NourMouhassin/NYC-Taxi-Intelligence)

## Official data sources

- [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
- [2024 Yellow Taxi monthly Parquet files](https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet)
- [TLC Taxi Zone Lookup Table](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv)
- [TLC Taxi Zone Geometry](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip)
- [Yellow Taxi Data Dictionary](https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf)

The acquisition pipeline preserves the official geometry hyperlink (`taxi_zones.zip`) and validates the extracted content rather than substituting an unofficial mirror.

## Environment and installation

Use Python 3.12 on macOS Apple Silicon or Intel. The project does not modify global Python installations and does not require `sudo`.

```bash
cd NYC-Taxi-Intelligence
/opt/anaconda3/bin/python3.12 -m venv .venv
source .venv/bin/activate
# Keep the Python 3.12 venv's pip 24.2 on this macOS setup; pip 26.3
# segfaulted while installing wheels on this machine.
python -m pip install -r requirements.txt
python -m pip install ipykernel
python -m ipykernel install --user --name nyc-taxi-intelligence --display-name "NYC Taxi Intelligence (Python 3.12)"
```

The dependency pins are deliberately direct and reproducible. Validate imports with:

```bash
python - <<'PY'
import importlib
packages = [
    "pandas", "numpy", "pyarrow", "duckdb", "matplotlib", "seaborn",
    "sklearn", "xgboost", "statsmodels", "geopandas", "shapely", "pyproj",
    "plotly", "dash", "requests", "tqdm", "pytest", "jupyter",
]
for package in packages:
    importlib.import_module(package)
    print(f"OK {package}")
PY
```

## Acquire and validate the raw data

Run the smoke test first, then acquire all twelve months:

```bash
python download_data.py --smoke-test
python download_data.py --full
python download_data.py --full --validate-existing
```

Downloads use streaming I/O, progress bars, HTTP status checks, timeouts, retries, temporary `.part` files, atomic renames, SHA-256 checksums, Parquet metadata inspection, CSV schema checks, safe ZIP extraction, and geometry validation. Raw files are never concatenated into one large Pandas DataFrame.

## Run Sprint 2

The implementation is in [`sprint2_eda.py`](sprint2_eda.py). It configures DuckDB with two worker threads, a 3 GB memory limit, and a 5 GB maximum spill directory. Each raw month is transformed independently into one Zstandard-compressed Parquet feature partition. Subsequent profiling and plots use DuckDB views over those partitions; no 41M-row Pandas DataFrame is materialized.

## Resource contract

All remaining sprints must stay within these limits:

- Maximum project footprint, including `.venv`, raw data, processed data, and project temporary files: **15 GB**.
- DuckDB memory limit: **3 GB**.
- DuckDB temporary-directory limit: **5 GB**.
- The pipeline checks project usage and filesystem headroom before each feature-partition write and stops before an unsafe write.
- Successful runs remove only the run-specific DuckDB spill directory. Original datasets and unrelated files are never deleted.
- `results/sprint2_execution_report.json` records start/end disk usage, filesystem free space, peak process RSS, DuckDB limits, and cleanup details.

```bash
source .venv/bin/activate
python sprint2_eda.py
```

The feature store is cached using the acquisition manifest checksums. Rebuild it explicitly with:

```bash
python sprint2_eda.py --force
```

The notebook runs the same cached pipeline without downloading data:

```bash
jupyter nbconvert --to notebook --execute 'Mouhassin notebook.ipynb' --output Mouhassin_notebook.executed.ipynb
```

## Run Sprint 3 business aggregation

Sprint 3 reads the persisted Sprint 2 `all_trips` view and returns only small grouped result sets to Python. It does not create another copy of the 41M-row dataset:

```bash
python sprint3_aggregation.py --no-ensure-sprint2
```

Without `--no-ensure-sprint2`, the command creates the cached Sprint 2 feature/view layer if it is missing. The run writes `results/aggregation/` and `results/sprint3_execution_report.json`, then removes only its successful run-specific DuckDB spill directory. The report records disk usage, filesystem free space, peak RSS, raw SHA-256 values before/after, exact eligibility counts, reconciliation checks, and figure paths.

## Sprint 2 outputs

The pipeline writes these reports to `results/`:

- `raw_data_profile.csv`: exact row/column shape, raw schema, missingness, min/max, and exact versus approximate distinct-count method.
- `missing_values.csv`: exact missing counts and percentages for all 19 raw columns.
- `numerical_summary.csv`: exact means, standard deviations, minima/maxima, and approximate quantiles for relevant raw and derived numerical fields.
- `categorical_summary.csv`: exact frequency tables for vendor, rate, location, payment, borough, and flag fields.
- `data_quality_report.json`: temporal coverage, anomaly counts, spatial coverage, duplicate check, eligibility counts, thresholds, methods, and limitations.
- `cleaning_audit.csv`: overlapping independent anomaly counts plus sequential audit counts; raw rows remain preserved.
- `feature_availability.csv`: feature timing and leakage status.
- `processed_dataset_manifest.json`: analysis-view definitions, exact eligible row counts, columns, and retention policy.
- `sprint2_execution_report.json`: stage wall time, process peak RSS, resource limits, sampling method, and artifact paths.
- `results/eda/*.png`: ten labeled professional figures required by the Sprint 2 brief.

## Sprint 3 aggregation methodology and outputs

The research question is: **Which NYC taxi zones generate the highest demand and recorded revenue, and how does their commercial performance vary across space and time?** The module performs full-data SQL `GROUP BY` operations by pickup zone, dropoff zone, pickup/dropoff borough, month, ISO weekday, hour, weekday versus weekend, and origin-destination pair. It uses the Sprint 2 analysis flags:

- `valid_pickup_2024` is the citywide temporal denominator and retains valid records with unknown spatial IDs.
- `demand_eligible` is used for lookup-known pickup-zone demand.
- `revenue_eligible` is used for fare/total transaction measures; negative fares and totals remain included and flagged.
- Geometry-based map coverage uses the official taxi-zone shapefile transformed to EPSG:4326.

The indicator formulas are: total eligible trips = `COUNT(*)` over `valid_pickup_2024`; gross recorded positive transaction amount = `SUM(total_amount)` for positive revenue-eligible totals; negative transaction adjustments = `SUM(total_amount)` for negative totals; net recorded transaction amount = gross plus negative adjustments; average fare = `AVG(fare_amount)` over revenue-eligible rows; average total = `AVG(total_amount)` over revenue-eligible rows; average distance = `AVG(trip_distance)` over non-null valid rows; average duration = `AVG(trip_duration_minutes)` over positive durations; demand share = group trips divided by all valid pickups; and revenue share = group net recorded amount divided by citywide net recorded amount. Recorded transaction amounts are source-field measures, not actual driver income, driver take-home pay, platform revenue, or profit.

The validated full-data run contains **41,169,664** valid 2024 pickups, **41,047,464** lookup-known pickup-demand rows, **41,169,664** revenue-eligible rows, **39,676,909** fare-prediction-eligible rows, and **40,744,009** geometry-eligible rows. Unknown pickup IDs account for **122,200 trips (0.297%)** and **$3.686M net recorded amount (0.322%)**; they remain explicit in citywide totals and unknown groups.

JFK Airport ranks first for demand (**1,989,986 trips; 4.834%**) and net recorded amount (**$152.302M; 13.291%**). LaGuardia ranks ninth by demand (**1,295,499 trips**) and second by net recorded amount (**$86.091M; 7.513%**). The top ten pickup zones capture **37.671%** of citywide demand (**37.783%** of known pickup-zone demand), and the demand/revenue top-ten lists overlap in **9 of 10 zones**. The highest pickup hour is **18:00** (**2,955,735 trips**); October is the highest-demand month (**3,833,780 trips**); weekdays account for **72.055%** of valid pickups.

The aggregation artifacts are:

- `results/aggregation/zone_kpis.csv`: pickup and dropoff zone KPI rows, including explicit unknown spatial groups.
- `results/aggregation/borough_kpis.csv`, `monthly_kpis.csv`, `hourly_kpis.csv`, and `origin_destination_kpis.csv`.
- `results/aggregation/demand_concentration.csv`: ranked pickup-zone cumulative demand shares.
- `results/aggregation/aggregation_report.json`: indicator definitions, eligibility counts, top rankings, business findings, limitations, and reconciliations.
- `results/aggregation/figures/*.json`: eight offline Plotly figure specifications for the future dashboard: two zone rankings, two official-geometry choropleths, demand-versus-revenue scatter, hour-by-weekday heatmap, monthly trends, and top origin-destination pairs.

The full amount reconciliation is **$1,162.886M gross positive − $17.019M negative adjustments = $1,145.867M net recorded**. Zone-level trip counts, revenue counts, net amounts, gross-plus-negative identity, and demand/revenue shares reconcile to citywide totals while unknown spatial coverage is shown separately.

## Run Sprint 4 pre-trip fare prediction

The implementation is in [`sprint4_ml.py`](sprint4_ml.py). It reads the persisted Sprint 2 DuckDB view, computes exact eligibility counts with SQL, and materializes only deterministic bounded samples: **200,000 training rows** from January–September, **50,000 validation rows** from October, and **100,000 final-test rows** from November–December. The populations are **28,973,041**, **3,679,480**, and **7,024,388**, respectively, out of **39,676,909** eligible records. Sampling uses a fixed hash-filtered candidate set and stable ordering, so the same seed produces the same rows across runs.

Run the standalone experiment against the cached feature store with:

```bash
python sprint4_ml.py --no-ensure-sprint2
```

The target is `fare_amount`, officially defined by TLC as the time-and-distance fare calculated by the meter. `total_amount`, tips, tolls, taxes, fees, and cash tips are separate concepts and are not the target. Fixed airport fares and unusual rate-code records remain in the eligible target population; `RatecodeID` and `Airport_fee` are excluded from model inputs, and airport performance is evaluated as a subgroup.

The final model whitelist is: `PULocationID`, recorded `DOLocationID` as an explicitly documented intended-destination proxy, pickup hour/weekday/month, weekend indicator, six cyclical time encodings, and straight-line distance between official zone centroids. Location IDs are categorical one-hot variables. Centroid distance is calculated in projected EPSG:2263 meters and converted to kilometres; it is an approximation of road distance, not a road-network measurement. Actual distance, duration, speed, dropoff timestamp, tips, total charges, fare-derived features, eligibility flags, `RatecodeID`, and other post-trip fields are prohibited. The imputer, scaler, and encoder are fitted on training rows only.

The candidates are a mean `DummyRegressor`, Ridge, a conservative `RandomForestRegressor`, and XGBoost with early stopping. Limited candidate choices are selected by validation MAE only. The best validation candidates and untouched-test results are:

| Model family | Selected validation MAE | Validation R² | Test MAE | Test RMSE | Test R² | Test improvement over baseline |
|---|---:|---:|---:|---:|---:|---:|
| Dummy mean | 11.7364 | -0.0018 | 11.5856 | 17.6252 | -0.0004 | 0.00% |
| Ridge (`alpha=10`) | 4.2619 | 0.8052 | 4.7377 | 7.9942 | 0.7942 | 59.11% |
| Random Forest (`deeper`) | **3.7618** | 0.8154 | **3.9516** | 7.7935 | 0.8044 | **65.89%** |
| XGBoost (`hist_depth5`) | 3.9175 | 0.8147 | 4.0968 | **7.7945** | 0.8043 | 64.64% |

Random Forest has the lowest reported test RMSE (**7.7935**), narrowly below XGBoost (**7.7945**).

The selected model is the Random Forest because it had the lowest validation MAE; the test set was not used for selection. On the test sample, the selected model's median absolute error was **$2.4911** and mean signed error was **-$0.6537**, indicating modest average underprediction. Airport-proxy trips had MAE **$6.7575** across 9,553 records versus **$3.6553** across 90,447 non-airport-proxy records. MAE rose to **$10.2140** for actual fares of $60+ and the model underpredicted that group by **$6.5120** on average. December MAE (**$4.2372**) exceeded November (**$3.6633**). Manhattan was the strongest large borough subgroup (**$3.5381**, n=89,148), while Queens was higher (**$7.3308**, n=8,600). Very small EWR, Staten Island, and missing-borough groups are unstable and should not be overinterpreted.

The leading selected-model importance values were centroid distance (**0.6557** for the direct encoded feature; **0.6614** when its training-missingness indicator is included), pickup-zone levels (**0.1590** aggregated across one-hot levels), and dropoff-zone levels (**0.1243** aggregated across one-hot levels). These are model-specific descriptive importances, not causal effects.

Sprint 4 writes the lightweight artifacts under `results/ml/`:

- `model_metrics.csv`, `model_configurations.json`, `feature_availability.csv`, `sampling_report.json`, `subgroup_metrics.csv`, `feature_importance.csv`, and `ml_report.json`.
- `selected_model.joblib`, containing only the selected preprocessor and Random Forest.
- Seven offline Plotly JSON figures under `results/ml/figures/`: performance comparison, actual-vs-predicted, residual distribution, residuals-vs-predicted, feature importance, borough errors, and airport-versus-non-airport performance.

The final clean-kernel notebook execution completed **24 cells with zero errors** in **181.5 seconds** and displayed the cached Sprint 2–8 results. The integrated kernel reported a peak RSS of **1,723.6 MB**; DuckDB remained configured at **3 GB** memory, **5 GB** temporary-directory maximum, and two threads. The run-specific temporary directory was cleaned, and all twelve raw Parquet SHA-256 checksums were unchanged.

This remains an academic experiment. It does not establish deployment readiness, causal effects, road-distance accuracy, performance on other years or live dispatch feeds, or fairness across underrepresented zones. The destination proxy is not guaranteed to be available before dispatch, and high R² alone is not evidence of model quality.

Large generated artifacts are intentionally ignored by Git: `data/raw/*.parquet`, `data/raw/taxi_zones/`, `data/processed/`, and `results/eda/`.

## Run Sprint 5 temporal demand forecasting

The implementation is in [`sprint5_forecasting.py`](sprint5_forecasting.py). It aggregates the persisted DuckDB `all_trips` view with `valid_pickup_2024`, materializing only 366 daily rows into Pandas. The complete 2024 series has **366 observations**, no missing calendar dates, and reconciles exactly to **41,169,664** valid pickups.

Run the forecast against the existing Sprint 2 view with:

```bash
python sprint5_forecasting.py --no-ensure-sprint2
```

The chronological split is January–October training (**305 days**), November validation (**30 days**), and December final test (**31 days**). Both methods use four complete, non-overlapping expanding-history seven-day rolling windows per month; trailing partial calendar days are excluded so all reported windows have the same horizon. Every history ends strictly before its forecast origin.

The seasonal-naive baseline repeats the previous seven days. The small SARIMA search uses weekly seasonality (`m=7`) and these configurations: `(0,1,1)×(0,1,1,7)`, `(1,0,1)×(0,1,1,7)`, `(1,1,1)×(0,1,1,7)`, and `(0,1,1)×(1,1,0,7)`, all without a trend. Validation MAE alone selected SARIMA `(1,0,1)×(0,1,1,7)`.

| Method | Validation MAE | Validation RMSE | Validation MAPE | December MAE | December RMSE | December MAPE |
|---|---:|---:|---:|---:|---:|---:|
| Seasonal naive (7 days) | 13,374.39 | 19,590.44 | 12.35% | 26,594.18 | 35,254.58 | 27.01% |
| SARIMA `(1,0,1)×(0,1,1,7)` | **10,791.40** | **17,566.75** | **10.24%** | **25,099.09** | **31,925.68** | **25.24%** |

The selected SARIMA model was refitted on all 366 observed 2024 days for the future forecast. Its January 1–7, 2025 forecasts are:

| Date | Forecast trips | 95% lower | 95% upper |
|---|---:|---:|---:|
| 2025-01-01 | 86,090 | 63,093 | 109,086 |
| 2025-01-02 | 100,315 | 70,923 | 129,708 |
| 2025-01-03 | 106,138 | 72,973 | 139,304 |
| 2025-01-04 | 108,217 | 72,634 | 143,801 |
| 2025-01-05 | 90,689 | 53,496 | 127,881 |
| 2025-01-06 | 89,260 | 50,975 | 127,545 |
| 2025-01-07 | 95,828 | 56,791 | 134,864 |

The main finding is that the SARIMA candidate improved over the seasonal-naive baseline on both validation and December test MAE, but December errors were materially higher than November validation errors. The model captures weekly structure but cannot explain holidays, weather, events, disruptions, or other exogenous shocks.

Sprint 5 writes lightweight artifacts under `results/forecasting/`:

- `daily_demand.csv`, `forecast_metrics.csv`, `rolling_forecasts.csv`, `model_configurations.json`, `future_forecast.csv`, and `forecast_report.json`.
- Exactly three Plotly JSON specifications: historical demand, December actual versus predicted demand, and the January seven-day forecast with SARIMA 95% intervals.

The standalone Sprint 5 run completed in **6.7 seconds**, recorded **314.0 MB peak process RSS**, and used **3.174 GiB** of project disk at completion with **44.420 GiB** filesystem space free. The integrated notebook forecast cell completed in about **4.9 seconds** and recorded **1,675.5 MB** peak process RSS because the same kernel also held the earlier sprint outputs. DuckDB remained configured at **3 GB** memory, **5 GB** temporary-directory maximum, and two threads; the Sprint 5 temporary spill directory was cleaned and raw SHA-256 checksums were unchanged.

Limitations: this is a univariate daily forecast over one year, so it excludes holidays, weather, events, service changes, and other external demand drivers. The final three December days are outside the comparable seven-day evaluation windows. SARIMA intervals represent model-based uncertainty only and not structural or source uncertainty.

## Run Sprint 6 spatial clustering

The implementation is in [`sprint6_clustering.py`](sprint6_clustering.py). It reuses [`zone_kpis.csv`](results/aggregation/zone_kpis.csv) and the official taxi-zone geometries; it does not rescan raw Parquet files or retrain previous models.

Run the cached analysis with:

```bash
python sprint6_clustering.py --no-ensure-sprint3
```

Official geometry starts in EPSG:2263 and is reprojected to EPSG:26918 (metres) for centroid calculation. Centroids are reported in kilometres and converted to EPSG:4326 longitude/latitude for the geographic map. The clustering frame contains **261 mapped pickup zones** and **41,023,463 mapped demand trips**. The Sprint 3 known-zone denominator is **41,047,464 trips**; **24,001 trips from one known ID** have no matching official polygon and are reported separately.

DBSCAN uses Euclidean distance on `centroid_x_km / 5`, `centroid_y_km / 5`, and `zscore(log1p(eligible_trip_count))`. The log transform reduces airport/central-zone dominance; the 5 km spatial scale makes neighbourhood-scale displacement comparable to one feature unit of demand variation. A small comparison used `min_samples=4` and `eps` values **0.8, 1.0, and 1.2**. The selected configuration maximizes silhouette score when at least two non-noise clusters exist.

The selected configuration is **eps=1.0, min_samples=4**, with silhouette score **0.483**:

| Label | Zones | Pickup demand | Demand share | Geographic description |
|---|---:|---:|---:|---|
| Cluster 0 | 230 | 37,720,820 | 91.95% | Main Bronx/Brooklyn/Manhattan/Queens urban group |
| Cluster 1 | 19 | 1,830 | 0.004% | Staten Island low-demand group |
| Noise | 12 | 3,300,813 | 8.05% | Sparse under this density configuration; not necessarily anomalous |

The parameter comparison produced silhouette scores **0.415** at eps 0.8 and **0.483** at eps 1.0. At eps 1.2, only one cluster remained, so silhouette was not mathematically applicable. Noise zones are defined by insufficient local density in the combined feature space, not by data invalidity.

Sprint 6 writes lightweight artifacts under `results/clustering/`:

- `zone_clusters.csv`, `cluster_summary.csv`, `parameter_comparison.csv`, `model_configurations.json`, and `clustering_report.json`.
- Exactly three Plotly JSON specifications: geographic cluster map, demand by cluster, and centroid scatter with labels.

The cached run completed in **1.9 seconds**, recorded **286.7 MB peak process RSS**, and used **3.179 GiB** of project disk at completion with **44.400 GiB** filesystem space free. No raw rescan was performed; the DuckDB temporary directory remained at **0 bytes** and the project stayed below the 15 GiB limit.

Limitations: centroids simplify irregular and cross-water polygons; the combined distance is not a road-network or travel-time distance; demand is a 2024 aggregate without weather, events, zone-area exposure, or service adjustments; unknown spatial IDs and DBSCAN noise are different concepts.

## Bonus — External Weather Dataset

The implementation is in [`sprint7_weather.py`](sprint7_weather.py). It joins the cached Sprint 5 daily demand series with NOAA/NCEI GHCN-Daily observations from [NY CITY CENTRAL PARK, NY US, station USW00094728](https://www.ncei.noaa.gov/cdo-web/datasets/GHCND/stations/GHCND%3AUSW00094728/detail). Retrieval uses the [NOAA NCEI Access Data Service](https://www.ncei.noaa.gov/access/search/documentation/data-service/) HTTPS JSON endpoint for 2024-01-01 through 2024-12-31 with metric units: Celsius for temperature and millimetres for precipitation.

The request returned **366 weather observations** and joined to all **366 taxi-demand dates**. NOAA returned TMAX, TMIN, and PRCP but no TAVG values for this request, so mean temperature is explicitly derived as `(TMAX + TMIN) / 2`. Rainy days are defined as `PRCP > 0 mm`.

| Group | Days | Average demand |
|---|---:|---:|
| Non-rainy | 241 | 112,596.9 |
| Rainy | 125 | 112,270.5 |
| Weekday, non-rainy | 173 | 113,160.7 |
| Weekday, rainy | 89 | 113,350.4 |
| Weekend, non-rainy | 68 | 111,162.4 |
| Weekend, rainy | 36 | 109,600.9 |

Pearson correlations were **-0.025** for demand versus mean temperature and **0.046** for demand versus precipitation. These are descriptive associations, not causal estimates. Central Park is one station and may not represent every NYC zone; weekday/weekend composition, events, service changes, and other factors may confound the relationship.

Run against the cached NOAA response with:

```bash
python sprint7_weather.py
```

Artifacts are under `results/weather/`: the cached NOAA JSON response, normalized weather CSV, joined taxi-weather CSV, rain/day-type summary, report, and exactly two Plotly JSON figures.

The cached run completed in **1.8 seconds**, recorded **238.5 MB peak process RSS**, and used **3.179 GiB** of project disk with **44.398 GiB** filesystem space free. No previous sprint was rerun or retrained; the DuckDB temporary directory remained at **0 bytes**.

## Cleaning and feature methodology

The raw dataset is retained. The feature store adds row-level flags for pickup dates outside 2024, missing essentials, reversed timestamps, non-positive distance/duration, negative/zero fares, conservative distance/duration/speed outliers, invalid passenger counts, unknown lookup zones, categorical inconsistencies, and negative-amount refund/reversal candidates.

Zero distance, missing passenger count, and negative fares are not automatically discarded. Negative fares and totals are retained as refund/reversal candidates. Eligibility is analysis-specific:

- `demand_trips`: valid 2024 pickup and a pickup ID found in the official lookup.
- `revenue_trips`: valid 2024 pickup and non-null fare/total amounts; negative amounts remain flagged.
- `fare_prediction_trips`: valid temporal order, positive distance/duration, non-negative fare, and conservative distance/duration/speed bounds. Its default inputs exclude actual duration, distance, speed, tips, total, and fare target.
- `spatial_trips`: valid 2024 pickup and both IDs covered by the official valid geometry set.

Derived features are local-timestamp transformations only: `pickup_date`, `pickup_hour`, ISO `pickup_weekday`, `pickup_month`, `is_weekend`, `trip_duration_minutes`, `trip_distance_km`, `average_speed_kmh`, `pickup_borough`, and `dropoff_borough`. `fare_per_mile` and `tip_percentage` are descriptive post-trip metrics and are not default model inputs. No unsupported timezone or daylight-saving conversion is introduced.

## Verified Sprint 2 findings on the acquired data

The current verified run processed exactly **41,169,720 rows** across twelve monthly files. Missingness is concentrated in `passenger_count`, `RatecodeID`, `store_and_fwd_flag`, `congestion_surcharge`, and `Airport_fee` at **4,091,232 rows (9.94%)** each; the core timestamps, locations, distance, fare, and total fields are non-null in this acquisition.

The source contains **56 pickup timestamps outside the nominal 2024 calendar**, **1,575 dropoffs before pickups**, **776,305 non-positive distances**, **13,510 non-positive durations**, **731,024 negative fares**, **401,390 invalid non-null passenger counts**, and **4 potential exact duplicate rows** under the documented hash-based duplicate check. These are flags, not silent deletions.

Lookup coverage is high but not complete: 41,047,520 pickup IDs and 40,983,365 dropoff IDs match the lookup; valid geometry coverage is 41,023,519 pickup IDs and 40,799,462 dropoff IDs. The spatially eligible view contains 40,744,009 rows.

The uncached run took about **176 seconds** and recorded about **1.53 GB process peak RSS** on the execution host. The final cached run uses the enforced **3 GB DuckDB memory limit** and **5 GB spill limit**; its exact disk usage, available space, cleanup, and peak RSS are recorded in `results/sprint2_execution_report.json`. Expensive distributions and the correlation heatmap use a deterministic DuckDB reservoir sample of 250,000 rows; monthly, payment, hour/weekday, borough, and missingness aggregations use full-data grouped queries.

## Project structure

```text
NYC-Taxi-Intelligence/
├── data/
│   ├── raw/                 # Local TLC downloads; large files are ignored by Git
│   └── processed/           # Cached monthly feature Parquet and DuckDB views; ignored by Git
├── results/                 # Reports, manifests, quality audit, and execution metadata
│   ├── aggregation/         # Sprint 3 grouped KPI tables, report, and Plotly JSON specs
│   ├── ml/                  # Sprint 4 ML reports, selected model, and Plotly JSON specs
│   ├── forecasting/         # Sprint 5 daily series, metrics, forecast, and three Plotly JSON specs
│   └── clustering/          # Sprint 6 zone labels, summaries, metrics, and three Plotly JSON specs
│   └── weather/             # Sprint 7 NOAA cache, joined data, summaries, and two Plotly JSON specs
├── tests/                   # Offline acquisition, Sprint 2/3, Sprint 4–7 contract tests
├── docs/                    # Official downloaded data dictionary
├── Mouhassin notebook.ipynb # KDD narrative and executable final workflow
├── download_data.py         # Acquisition and validation pipeline
├── sprint2_eda.py           # Bounded-memory EDA, cleaning, features, and views
├── sprint3_aggregation.py   # Bounded-memory business analytics and GROUP BY queries
├── sprint4_ml.py            # Leakage-safe bounded-memory fare prediction
├── sprint5_forecasting.py   # Leakage-safe daily demand forecasting
├── sprint6_clustering.py     # Cached-data spatial DBSCAN clustering
├── sprint7_weather.py        # NOAA weather enrichment bonus
├── sprint8_dashboard.py      # Offline dashboard builder and non-blocking launcher
├── dashboard.html            # Generated standalone Plotly dashboard
├── requirements.txt
└── README.md
```

## Sprint 8 — Final interactive dashboard

Build the standalone dashboard from cached results without rescanning raw Parquet files or retraining models:

```bash
python sprint8_dashboard.py
python sprint8_dashboard.py --launch
```

Open [`dashboard.html`](dashboard.html) directly in a browser. It embeds Plotly JavaScript once, makes no network requests, and includes five navigable sections: Business Analytics, Machine Learning, Temporal Forecasting, Spatial Clustering, and the Weather Bonus. Team members are Nour Mouhassin, Ilyess Manaa, and Arman Lacaze. Repository: [NourMouhassin/NYC-Taxi-Intelligence](https://github.com/NourMouhassin/NYC-Taxi-Intelligence).

The dashboard build report is saved to `results/sprint8_dashboard_report.json`. The displayed overview uses 41,169,664 eligible trips, approximately $1.146B in net recorded transaction amount, 263 official geographic zones, and the selected Random Forest fare model with test MAE $3.95 per trip. These are recorded source metrics, not claims about profit or causation.

## Tests and final status

Run the complete offline test suite with:

```bash
python -m pytest -q
```

Execute the complete notebook from the project root without overwriting the source notebook:

```bash
python -m jupyter nbconvert --to notebook --execute 'Mouhassin notebook.ipynb' \
  --output /tmp/Mouhassin_notebook_executed.ipynb \
  --ExecutePreprocessor.kernel_name=nyc-taxi-intelligence \
  --ExecutePreprocessor.timeout=1800
```

The Sprint 2–8 implementation is **PASS** when the raw files are present, targeted tests are green, all reconciliation checks pass, the notebook JSON is valid, and the forecasting, clustering, weather, and dashboard reports are generated. Sprint 8 is validated by checking all required sections, cached result values, one embedded Plotly bundle, zero external script tags, and no `fetch`/XHR network calls. The notebook main function builds the dashboard with `launch_dashboard=False` by default and supports an explicit non-blocking browser launch.

The public repository is [NourMouhassin/NYC-Taxi-Intelligence](https://github.com/NourMouhassin/NYC-Taxi-Intelligence).

## Final academic presentation

The completed five-minute presentation is [`Mouhassin slides.pdf`](Mouhassin%20slides.pdf), with the timed three-person script in [`ORAL_SCRIPT.md`](ORAL_SCRIPT.md). It contains eight 16:9 slides covering the KDD workflow, all four queries, the weather bonus, limitations, and the published repository. No instructor approval is claimed.
