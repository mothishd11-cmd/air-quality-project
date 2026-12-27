import os
import pandas as pd
import plotly.express as px
import streamlit as st

def read_text(path):
    raw = open(path, "rb").read()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    return raw.decode("utf-8", errors="replace")
st.set_page_config(page_title="Air Quality Intelligence", layout="wide")

@st.cache_data
def load():
    return pd.read_csv("data/city_day_clean.csv", parse_dates=["Date"])

df = load()

DIWALI = {2015: "2015-11-11", 2016: "2016-10-30", 2017: "2017-10-19",
          2018: "2018-11-07", 2019: "2019-10-27", 2020: "2020-11-14"}

ADVICE = {
    "Good": "Air quality nalla irukku. Normal outdoor activities pannalam.",
    "Satisfactory": "Pothuva OK. Romba sensitive makkal (asthma) konjam gavanama irukkanum.",
    "Moderate": "Asthma, heart / lung problem ullavanga, kuzhandhaigal, senior citizens "
                "neenda neram outdoor la irukkardhu kammi pannunga.",
    "Poor": "Ellarum outdoor exertion kammi pannunga. Sensitive makkal veetukkulla irukkradhu nalladhu. "
            "Outdoor ponaal N95 mask use pannunga.",
    "Very Poor": "Outdoor activity avoid pannunga. N95 mask kattayam. Sensitive makkal veetuleye irunga.",
    "Severe": "Health emergency level. Veetuleye irunga, jannal kadhavu moodi vainga. "
              "Theriyaama breathing problem vandha doctor ah paarunga.",
}

def bucket(a):
    if a <= 50: return "Good"
    if a <= 100: return "Satisfactory"
    if a <= 200: return "Moderate"
    if a <= 300: return "Poor"
    if a <= 400: return "Very Poor"
    return "Severe"

# ---------------- Sidebar ----------------
st.sidebar.title("Filters")
cities = sorted(df["City"].unique())
city = st.sidebar.selectbox("City", cities, index=cities.index("Delhi") if "Delhi" in cities else 0)
y_min, y_max = int(df["Date"].dt.year.min()), int(df["Date"].dt.year.max())
years = st.sidebar.slider("Year range", y_min, y_max, (y_min, y_max))

cdf = df[(df["City"] == city) &
         (df["Date"].dt.year.between(years[0], years[1]))].copy()

st.title("Air Quality Analysis and Forecasting of Indian Cities")
st.caption("Data analytics + machine learning + explainable AI (SHAP)")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Overview", "Festival impact", "Forecast", "Explainability", "Health advice"])

# ---------------- Tab 1: Overview ----------------
with tab1:
    if cdf.empty:
        st.warning("Indha city ku selected years la data illa.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Average AQI", f"{cdf['AQI'].mean():.0f}")
        c2.metric("Worst day AQI", f"{cdf['AQI'].max():.0f}")
        c3.metric("Poor or worse days",
                  f"{(cdf['AQI'] > 200).mean() * 100:.0f}%")

        monthly = cdf.groupby(cdf["Date"].dt.to_period("M"))["AQI"].mean().reset_index()
        monthly["Date"] = monthly["Date"].dt.to_timestamp()
        st.plotly_chart(px.line(monthly, x="Date", y="AQI",
                                title=f"Monthly average AQI: {city}"),
                        use_container_width=True)

        col_a, col_b = st.columns(2)
        seas = cdf.groupby(cdf["Date"].dt.month)["AQI"].mean().reset_index()
        seas.columns = ["Month", "AQI"]
        col_a.plotly_chart(px.bar(seas, x="Month", y="AQI",
                                  title="Seasonality (average AQI by month)"),
                           use_container_width=True)

        city_avg = (df.groupby("City")["AQI"].mean()
                      .sort_values(ascending=False).reset_index())
        col_b.plotly_chart(px.bar(city_avg, x="City", y="AQI",
                                  title="Average AQI: all cities"),
                           use_container_width=True)

# ---------------- Tab 2: Festival impact ----------------
with tab2:
    st.subheader("Diwali impact on PM2.5")
    frames = []
    for y, d in DIWALI.items():
        d = pd.to_datetime(d)
        sub = cdf[(cdf.Date >= d - pd.Timedelta(days=10)) &
                  (cdf.Date <= d + pd.Timedelta(days=10))].copy()
        sub["offset"] = (sub.Date - d).dt.days
        frames.append(sub)
    ev = pd.concat(frames)
    if ev.empty or "PM2.5" not in ev.columns:
        st.info("Indha city ku Diwali time data illa.")
    else:
        curve = ev.groupby("offset")["PM2.5"].mean().reset_index()
        fig = px.line(curve, x="offset", y="PM2.5", markers=True,
                      title=f"Average PM2.5 around Diwali: {city}",
                      labels={"offset": "Days from Diwali"})
        fig.add_vline(x=0, line_dash="dash")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("**Overall statistical result (all cities):**")
    if os.path.exists("outputs/festival_results.txt"):
        st.code(read_text("outputs/festival_results.txt"))
    if os.path.exists("outputs/07_diwali_heatmap.png"):
        st.image("outputs/07_diwali_heatmap.png", use_container_width=True)
    st.caption("Diwali varum season la pollution already eruga aarambikkum, "
               "adhunaala idhu association, direct cause nu sollamudiyaadhu. "
               "Dataset 2020 mid la mudiyudhu, so Diwali 2020 cover aagala.")

# ---------------- Tab 3: Forecast ----------------
with tab3:
    st.subheader("Model comparison (next-day AQI)")
    if os.path.exists("outputs/model_comparison.csv"):
        st.dataframe(pd.read_csv("outputs/model_comparison.csv", index_col=0),
                     use_container_width=True)
    if os.path.exists("outputs/08_actual_vs_predicted.png"):
        st.image("outputs/08_actual_vs_predicted.png", use_container_width=True)
    st.caption("Time-based split: train till 2018, test 2019-2020. "
               "Baseline: nethu AQI = innaiku AQI.")

# ---------------- Tab 4: Explainability ----------------
with tab4:
    st.subheader("SHAP: model epdi predict pannudhu")
    items = [
        ("10_drivers_shap_bar.png", "Drivers model: pollutants + calendar (AQI lags illaama)"),
        ("10_drivers_shap_beeswarm.png", "Drivers model: feature value AQI ah epdi push pannudhu"),
        ("10_drivers_shap_waterfall.png", "Drivers model: oru high-AQI naal ku reason breakdown"),
        ("09_full_shap_bar.png", "Full model (AQI lags oda)"),
    ]
    for f, cap in items:
        p = os.path.join("outputs", f)
        if os.path.exists(p):
            st.image(p, caption=cap, use_container_width=True)
    st.caption("SHAP model attribution kaattum, real-world cause illa.")

# ---------------- Tab 5: Health advice ----------------
with tab5:
    st.subheader("AQI ku yetha health advice")
    if cdf.empty:
        st.warning("Data illa.")
    else:
        last = cdf.sort_values("Date").iloc[-1]
        st.write(f"**{city}**: kadaisi data ({last['Date'].date()}) AQI = **{last['AQI']:.0f}**")
        val = st.number_input("Illa neengale AQI value kudunga", 0, 500, int(last["AQI"]))
        b = bucket(val)
        st.markdown(f"### Category: {b}")
        st.info(ADVICE[b])