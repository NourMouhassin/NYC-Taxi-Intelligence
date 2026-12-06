# Oral script — five minutes

## Timing plan

Each team member speaks for exactly 1 minute 40 seconds. The handoffs are at 1:40 and 3:20.

## Nour Mouhassin — 0:00–1:40

### Slide 1 — 0:00–0:30
We study NYC yellow taxi mobility in 2024 across three dimensions: time, geography and transaction analytics. Our objectives are to explain demand and revenue patterns, predict fares from pre-trip information, forecast daily demand, and identify spatial structure.

### Slide 2 — 0:30–1:10
The project uses the official TLC monthly Parquet records. After eligibility checks, the analysis covers 41.17 million trips, 366 days and 263 official zones. We followed KDD: selection, profiling, cleaning flags, transformation, analysis, modeling and evaluation. DuckDB views and monthly compressed partitions keep the workflow within the memory and storage limits. Negative transaction adjustments remain visible for reconciliation.

### Slide 3 — 1:10–1:40
The first result is concentration. JFK Airport records about 1.99 million eligible trips, while Manhattan zones also dominate the ranking. The hourly heatmap shows the daily rhythm by weekday and hour. Overall, eligible demand is 41.17 million trips and net recorded transaction amount is 1,145.867 million dollars. I hand over to Ilyess for prediction and forecasting.

## Ilyess Manaa — 1:40–3:20

### Slide 3 handoff — 1:40–1:50
The aggregation is descriptive: it shows where and when recorded activity is concentrated, without claiming that the patterns explain individual behavior.

### Slide 4 — 1:50–2:35
For fare prediction, we used a chronological split: January to September for training, October for validation, and November to December for the final test. Features are restricted to information available before the trip, with an explicit proxy assumption for recorded destination zone and centroid distance. The deeper Random Forest was selected by validation MAE. On the final test sample, it achieved 3.95 dollars MAE, 7.7935 dollars RMSE and R-squared 0.8044. It has the lowest reported test RMSE, narrowly ahead of XGBoost.

### Slide 5 — 2:35–3:20
For demand forecasting, January to October trains the models, November validates them, and December is the final test. We compared a seven-day seasonal naive baseline with a small weekly SARIMA search. The selected model is SARIMA with order 1,0,1 and seasonal order 0,1,1,7. It was chosen using validation MAE only. Corrected evaluation uses four complete seven-day rolling windows, with no future information in each history. Validation MAE is 10,791 and December test MAE is 25,099, versus 26,594 for the baseline. The January 1–7 forecast is shown with intervals. I hand over to Arman.

## Arman Lacaze — 3:20–5:00

### Slide 6 — 3:20–4:00
Spatial clustering uses projected zone centroids in kilometres plus a scaled log-demand feature. DBSCAN uses eps 1.0 and min_samples 4; this configuration has the highest applicable silhouette score, 0.483. It produces a 230-zone core containing 91.9 percent of clustered demand, a 19-zone low-demand Staten Island cluster, and 12 noise zones. Noise means insufficient density under this configuration, not that those zones are anomalies.

### Slide 7 — 4:00–4:30
The weather bonus joins 366 daily taxi observations to 366 NOAA Central Park observations. Rainy and dry averages are very close on weekdays, while weekend rainy days have lower average demand than dry weekend days. The correlations are small, and this is observational evidence rather than a causal estimate. The offline dashboard brings together 14 interactive Plotly figures across all four queries and the weather bonus.

### Slide 8 — 4:30–5:00
Our conclusion is that taxi demand and recorded revenue are spatially concentrated, Random Forest provides the strongest fare benchmark, and weekly SARIMA improves the seasonal baseline for December. The main limitations are one year of data, one weather station, centroid rather than road distances, deterministic ML sampling and proxy assumptions. The final notebook, dashboard, results and code are published at github.com/NourMouhassin/NYC-Taxi-Intelligence. We do not claim instructor approval. Thank you.
