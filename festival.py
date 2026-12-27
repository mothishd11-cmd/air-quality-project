import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import wilcoxon

os.makedirs("outputs", exist_ok=True)
df = pd.read_csv("data/city_day_clean.csv", parse_dates=["Date"])

# Dates calendar la verify pannitu use pannunga
diwali = {
    2015: "2015-11-11", 2016: "2016-10-30", 2017: "2017-10-19",
    2018: "2018-11-07", 2019: "2019-10-27", 2020: "2020-11-14",
}
bhogi = {
    2015: "2015-01-13", 2016: "2016-01-14", 2017: "2017-01-13",
    2018: "2018-01-13", 2019: "2019-01-14", 2020: "2020-01-14",
}
bhogi_cities = ["Chennai", "Hyderabad", "Amaravati", "Visakhapatnam"]

def festival_impact(data, dates, col):
    rows = []
    for year, d in dates.items():
        d = pd.to_datetime(d)
        base = data[(data.Date >= d - pd.Timedelta(days=10)) &
                    (data.Date <= d - pd.Timedelta(days=4))]
        fest = data[(data.Date >= d - pd.Timedelta(days=1)) &
                    (data.Date <= d + pd.Timedelta(days=2))]
        out = pd.DataFrame({
            "baseline": base.groupby("City")[col].mean(),
            "festival": fest.groupby("City")[col].mean(),
        }).dropna()
        out["pct_change"] = (out.festival - out.baseline) / out.baseline * 100
        out["Year"] = year
        rows.append(out.reset_index())
    return pd.concat(rows, ignore_index=True)

def event_curve(data, dates, col, window=10):
    frames = []
    for year, d in dates.items():
        d = pd.to_datetime(d)
        sub = data[(data.Date >= d - pd.Timedelta(days=window)) &
                   (data.Date <= d + pd.Timedelta(days=window))].copy()
        sub["offset"] = (sub.Date - d).dt.days
        frames.append(sub)
    return pd.concat(frames).groupby("offset")[col].mean()

def analyse(name, data, dates):
    print(f"\n===== {name} =====")
    cols = [c for c in ["PM2.5", "NO2", "SO2", "CO", "AQI"] if c in data.columns]
    summary = []
    for col in cols:
        res = festival_impact(data, dates, col)
        try:
            p = wilcoxon(res["festival"], res["baseline"]).pvalue
        except ValueError:
            p = float("nan")
        summary.append({"pollutant": col,
                "avg_pct_change": round(res["pct_change"].mean(), 1),
                "median_pct_change": round(res["pct_change"].median(), 1),
                "pairs": len(res),
                "p_value": round(p, 4)})
    print(pd.DataFrame(summary).to_string(index=False))

    # Chart 1: festival naal ah center vachi +-10 days
    curve = event_curve(data, dates, "PM2.5")
    plt.figure(figsize=(8, 4))
    curve.plot(marker="o", color="crimson")
    plt.axvline(0, color="black", linestyle="--", label=f"{name} day")
    plt.title(f"Average PM2.5 around {name}")
    plt.xlabel("Days from festival")
    plt.ylabel("PM2.5")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"outputs/06_{name.lower()}_curve.png", dpi=150)
    plt.close()

    # Chart 2: city x year heatmap (PM2.5 % change)
    res = festival_impact(data, dates, "PM2.5")
    pivot = res.pivot_table(index="City", columns="Year", values="pct_change")
    plt.figure(figsize=(8, 6))
    sns.heatmap(pivot, annot=True, fmt=".0f", cmap="Reds", center=0)
    plt.title(f"PM2.5 % change during {name} vs baseline")
    plt.tight_layout()
    plt.savefig(f"outputs/07_{name.lower()}_heatmap.png", dpi=150)
    plt.close()

analyse("Diwali", df, diwali)
analyse("Bhogi", df[df.City.isin(bhogi_cities)], bhogi)
print("\nCharts saved in outputs/")