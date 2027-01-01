# Air Quality Analysis and Forecasting of Indian Cities using Data Analytics and Machine Learning

An end-to-end data analytics project on air quality in Indian cities. It covers data cleaning, exploratory analysis, a statistical study of festival-time pollution (Diwali, Bhogi), next-day AQI forecasting with machine learning, and model explanations using SHAP. Everything is presented in an interactive Streamlit dashboard.

**Live dashboard:** https://air-quality-forecast-shap.streamlit.app/ 

---

## Objectives

1. Analyse AQI trends across cities, years and seasons.
2. Measure how much pollution rises around **Diwali** and **Bhogi**, and test whether the rise is statistically significant.
3. Forecast next-day AQI and compare ML models against a simple baseline.
4. Explain *why* the model predicts high AQI using **SHAP** (explainable AI).
5. Present the results in an interactive dashboard with health advice by AQI category.

## Dataset

- **Source:** Kaggle, *Air Quality Data in India (2015-2020)*, file `city_day.csv`
- **Coverage:** 22 cities, daily data, 2015 to mid-2020
- The raw file is not included in this repository (see "How to run").

### Cleaning summary

- Removed duplicate city-date rows and sorted by city and date.
- Dropped columns with more than 40% missing values (`Xylene`, `PM10`).
- Filled pollutant gaps city-wise by interpolation (maximum 7 consecutive days).
- Dropped rows with missing AQI (the target value is never filled in).
- Final cleaned data: 21,304 rows, 17 columns.
- For forecasting, only the 10 cities with at least 1,000 rows were used.

## Methodology

| Step | Script | What it does |
|---|---|---|
| Cleaning and EDA | `analysis.py` | Cleans data, creates features (year, month, season), saves EDA charts |
| Festival impact | `festival.py` | Compares pollutant levels in a festival window against a baseline window |
| Forecasting and SHAP | `forecast.py` | Trains models, compares them, generates SHAP explanations |
| Dashboard | `app.py` | Streamlit app that loads the saved results and charts |

**Festival analysis design:** baseline = 10 to 4 days before the festival; festival window = 1 day before to 2 days after. Percentage change is computed per city and year, then tested with the Wilcoxon signed-rank test.

**Forecasting design:** time-based split (train until 2018, test 2019 to 2020). Features use past information only: AQI lags, rolling 7-day average, previous-day pollutants, month, day of week, city, and a Diwali flag.

## Key results

### Diwali (58 city-year pairs)

| Pollutant | Mean change | Median change | p-value |
|---|---|---|---|
| PM2.5 | +71.6% | +59.0% | < 0.0001 |
| SO2 | +41.5% | +16.0% | 0.0002 |
| AQI | +40.0% | +20.9% | < 0.0001 |
| NO2 | +12.5% | -3.3% | 0.8556 (not significant) |
| CO | +187.6% | +4.4% | 0.2762 (not significant) |

PM2.5, SO2 and AQI rise significantly in the Diwali window. For CO the mean is driven by a few extreme values, so the median is the better summary.

### Bhogi (13 city-year pairs)

No clear effect was found in this dataset (PM2.5 median change -0.1%, p = 0.4973; AQI median +13.3%, p = 0.1465). The sample is small, so this is "no evidence found", not proof of no effect.

### Next-day AQI forecasting (test period 2019 to 2020)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Persistence baseline (yesterday's AQI) | 37.94 | 86.31 | 0.706 |
| Random Forest | 32.13 | 68.16 | 0.817 |
| XGBoost | 32.23 | 69.65 | 0.809 |
| XGBoost (no AQI lags) | 34.52 | 67.38 | 0.821 |

All ML models beat the persistence baseline. The model without AQI lags performs about as well, which makes its SHAP explanation more meaningful.

### Explainability (SHAP, model without AQI lags)

Mean absolute SHAP values: `PM2.5_lag1` (63.97), `CO_lag1` (32.96), `City_code` (23.04), then `NO2_lag1`, `O3_lag1`, `Month`, `SO2_lag1`, `DayOfWeek`. Previous-day PM2.5 is the strongest driver of predicted AQI.

## Dashboard tabs

1. **Overview:** monthly AQI trend, seasonality, city comparison
2. **Festival impact:** Diwali PM2.5 curve, statistical results, city-year heatmap
3. **Forecast:** model comparison and actual vs predicted
4. **Explainability:** SHAP charts
5. **Health advice:** AQI category with matching health guidance

## Project structure

```
air-quality-project/
├── data/
│   └── city_day_clean.csv
├── outputs/            # charts, result tables, SHAP plots
├── analysis.py
├── festival.py
├── forecast.py
├── app.py
├── requirements.txt
└── README.md
```

## How to run

```bash
# 1. Install packages (the analysis scripts need more than the dashboard)
pip install pandas numpy matplotlib seaborn plotly scikit-learn xgboost shap scipy streamlit

# 2. Download city_day.csv from Kaggle and place it in data/

# 3. Run the pipeline
python analysis.py
python festival.py
python forecast.py

# 4. Launch the dashboard
python -m streamlit run app.py
```

`requirements.txt` lists only what the dashboard needs, because it loads saved results and does not retrain models.

## Limitations

- Festival results show **association, not causation**. Diwali falls in October or November, when pollution already rises with winter and crop-residue burning.
- Dataset ends in mid-2020, so Diwali 2020 is not covered.
- Bhogi analysis has limited data (13 pairs).
- No weather data (wind, rainfall, temperature) is included, which affects both predictions and explanations.
- Forecasts are next-day only. Longer horizons are future work.
- SHAP explains how the model predicts, not what causes pollution in the real world. AQI is also calculated from pollutant levels, so pollutants naturally rank high.
- Some festival dates were taken from the calendar and should be verified before reuse.

## Future work

- Add weather data and multi-day forecasts.
- Add an "ask the data" natural-language search to the dashboard.
- Extend to newer data (2021 onwards) and more festivals.

## Author

mothish arvinth
