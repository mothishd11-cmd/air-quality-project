import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

os.makedirs("outputs", exist_ok=True)
df = pd.read_csv("data/city_day_clean.csv", parse_dates=["Date"])

# ---------- 1. Data kammi cities remove ----------
counts = df["City"].value_counts()
cities = counts[counts >= 1000].index.tolist()
df = (df[df["City"].isin(cities)]
        .sort_values(["City", "Date"]).reset_index(drop=True))
print("Cities used:", cities)

# ---------- 2. Features (past data mattum, leakage illa) ----------
for k in (1, 2, 3, 7):
    df[f"AQI_lag{k}"] = df.groupby("City")["AQI"].shift(k)
df["AQI_roll7"] = df.groupby("City")["AQI"].transform(
    lambda s: s.shift(1).rolling(7).mean())

for col in ["PM2.5", "NO2", "SO2", "CO", "O3"]:
    if col in df.columns:
        df[f"{col}_lag1"] = df.groupby("City")[col].shift(1)

df["Month"] = df["Date"].dt.month
df["DayOfWeek"] = df["Date"].dt.dayofweek
df["City_code"] = df["City"].astype("category").cat.codes

diwali = ["2015-11-11", "2016-10-30", "2017-10-19",
          "2018-11-07", "2019-10-27", "2020-11-14"]
df["Diwali_window"] = 0
for d in pd.to_datetime(diwali):
    m = (df.Date >= d - pd.Timedelta(days=1)) & (df.Date <= d + pd.Timedelta(days=2))
    df.loc[m, "Diwali_window"] = 1

data = df.dropna(subset=["AQI_lag1", "AQI_lag7", "AQI_roll7"]).copy()

pollutant_lags = [c for c in data.columns if c.endswith("_lag1") and not c.startswith("AQI")]
calendar = ["Month", "DayOfWeek", "City_code", "Diwali_window"]
aqi_feats = ["AQI_lag1", "AQI_lag2", "AQI_lag3", "AQI_lag7", "AQI_roll7"]

features_full = aqi_feats + pollutant_lags + calendar
features_drivers = pollutant_lags + calendar   # AQI lags illaama

# ---------- 3. Time based split (random split venaam) ----------
train = data[data.Date < "2019-01-01"]
test = data[data.Date >= "2019-01-01"]
print("Train rows:", len(train), " Test rows:", len(test))

def score(y, p):
    return {"MAE": round(mean_absolute_error(y, p), 2),
            "RMSE": round(float(np.sqrt(mean_squared_error(y, p))), 2),
            "R2": round(r2_score(y, p), 3)}

y_train, y_test = train["AQI"], test["AQI"]
results = {}

# Baseline: nethu AQI = innaiku AQI
results["Persistence (yesterday)"] = score(y_test, test["AQI_lag1"])

# Random Forest (NaN fill pannanum)
Xtr = train[features_full].fillna(train[features_full].median())
Xte = test[features_full].fillna(train[features_full].median())
rf = RandomForestRegressor(n_estimators=300, max_depth=12, n_jobs=-1, random_state=42)
rf.fit(Xtr, y_train)
results["Random Forest"] = score(y_test, rf.predict(Xte))

# XGBoost (NaN direct ah handle pannum)
xgb_full = xgb.XGBRegressor(n_estimators=400, max_depth=5, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.8, random_state=42)
xgb_full.fit(train[features_full], y_train)
pred_full = xgb_full.predict(test[features_full])
results["XGBoost"] = score(y_test, pred_full)

# XGBoost - drivers model (AQI lags illaama)
xgb_drv = xgb.XGBRegressor(n_estimators=400, max_depth=5, learning_rate=0.05,
                           subsample=0.8, colsample_bytree=0.8, random_state=42)
xgb_drv.fit(train[features_drivers], y_train)
results["XGBoost (no AQI lags)"] = score(y_test, xgb_drv.predict(test[features_drivers]))

res_df = pd.DataFrame(results).T
print("\n===== Model comparison =====")
print(res_df)
res_df.to_csv("outputs/model_comparison.csv")

# ---------- 4. Actual vs Predicted (oru city) ----------
city = "Delhi" if "Delhi" in cities else cities[0]
mask = (test["City"] == city).values
plt.figure(figsize=(11, 4))
plt.plot(test.loc[mask, "Date"], y_test[mask], label="Actual", alpha=0.8)
plt.plot(test.loc[mask, "Date"], pred_full[mask], label="XGBoost predicted", alpha=0.8)
plt.title(f"AQI forecast vs actual: {city}")
plt.legend()
plt.tight_layout()
plt.savefig("outputs/08_actual_vs_predicted.png", dpi=150)
plt.close()

# ---------- 5. SHAP ----------
def explain(model, X, tag, title):
    explainer = shap.TreeExplainer(model)
    exp = explainer(X)

    plt.figure()
    shap.summary_plot(exp.values, X, plot_type="bar", show=False)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(f"outputs/{tag}_shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.summary_plot(exp.values, X, show=False)
    plt.tight_layout()
    plt.savefig(f"outputs/{tag}_shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()

    i = int(np.argmax(model.predict(X)))     # highest predicted AQI day
    plt.figure()
    shap.plots.waterfall(exp[i], show=False)
    plt.savefig(f"outputs/{tag}_shap_waterfall.png", dpi=150, bbox_inches="tight")
    plt.close()

    imp = pd.Series(np.abs(exp.values).mean(axis=0), index=X.columns)
    print(f"\n===== {title}: top features =====")
    print(imp.sort_values(ascending=False).round(2).head(8).to_string())

explain(xgb_full, test[features_full], "09_full", "SHAP: Full model")
explain(xgb_drv, test[features_drivers], "10_drivers", "SHAP: Drivers model (no AQI lags)")

print("\nCharts saved in outputs/")