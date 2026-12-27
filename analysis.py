import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("outputs", exist_ok=True)

# ---------- 1. Load ----------
df = pd.read_csv("data/city_day.csv", parse_dates=["Date"])
df = (df.sort_values(["City", "Date"])
        .drop_duplicates(["City", "Date"])
        .reset_index(drop=True))
print("Raw shape:", df.shape)

# ---------- 2. Missing values ----------
miss = (df.isnull().mean() * 100).round(1).sort_values(ascending=False)
print("\nMissing % per column:\n", miss)

# Drop columns with more than 40% missing (AQI columns thavira)
drop_cols = [c for c in miss[miss > 40].index if c not in ("AQI", "AQI_Bucket")]
df = df.drop(columns=drop_cols)
print("\nDropped columns:", drop_cols)

# Pollutant gaps: city wise, max 7 naal varai interpolate
pollutants = [c for c in df.columns
              if c not in ("City", "Date", "AQI", "AQI_Bucket")]
df[pollutants] = (df.groupby("City")[pollutants]
                    .transform(lambda s: s.interpolate(limit=7, limit_direction="both")))

# AQI illaadha rows drop (target value ah fill panna koodadhu)
df = df.dropna(subset=["AQI"]).reset_index(drop=True)

# ---------- 3. Features ----------
def bucket(a):
    if a <= 50: return "Good"
    if a <= 100: return "Satisfactory"
    if a <= 200: return "Moderate"
    if a <= 300: return "Poor"
    if a <= 400: return "Very Poor"
    return "Severe"

df["AQI_Bucket"] = df["AQI"].apply(bucket)
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month

def season(m):
    if m in (12, 1, 2): return "Winter"
    if m in (3, 4, 5): return "Summer"
    if m in (6, 7, 8, 9): return "Monsoon"
    return "Post-monsoon"

df["Season"] = df["Month"].apply(season)

# ---------- 4. Cities with enough data ----------
counts = df["City"].value_counts()
good_cities = counts[counts >= 1000].index.tolist()
print("\nCities with >=1000 rows:", len(good_cities), "of", len(counts))
df_model = df[df["City"].isin(good_cities)]

# ---------- 5. Save cleaned data ----------
df.to_csv("data/city_day_clean.csv", index=False)
print("Clean shape:", df.shape)

# ---------- 6. EDA charts ----------
sns.set_theme(style="whitegrid")

# a) City wise average AQI
city_avg = df.groupby("City")["AQI"].mean().sort_values(ascending=False)
plt.figure(figsize=(12, 5))
city_avg.plot(kind="bar", color="tomato")
plt.title("Average AQI by City")
plt.ylabel("AQI")
plt.tight_layout()
plt.savefig("outputs/01_city_avg_aqi.png", dpi=150)
plt.close()

# b) Year wise trend
plt.figure(figsize=(8, 4))
df.groupby("Year")["AQI"].mean().plot(marker="o")
plt.title("Average AQI by Year")
plt.tight_layout()
plt.savefig("outputs/02_year_trend.png", dpi=150)
plt.close()

# c) Monthly seasonality
plt.figure(figsize=(8, 4))
df.groupby("Month")["AQI"].mean().plot(marker="o", color="green")
plt.title("Average AQI by Month (Seasonality)")
plt.xticks(range(1, 13))
plt.tight_layout()
plt.savefig("outputs/03_monthly_seasonality.png", dpi=150)
plt.close()

# d) AQI category distribution
order = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
plt.figure(figsize=(8, 4))
sns.countplot(data=df, x="AQI_Bucket", order=order)
plt.title("AQI Category Distribution")
plt.tight_layout()
plt.savefig("outputs/04_aqi_buckets.png", dpi=150)
plt.close()

# e) Pollutant correlation
plt.figure(figsize=(9, 7))
sns.heatmap(df[pollutants + ["AQI"]].corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation: Pollutants vs AQI")
plt.tight_layout()
plt.savefig("outputs/05_correlation.png", dpi=150)
plt.close()

print("\nCharts saved in outputs/ folder")