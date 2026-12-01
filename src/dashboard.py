"""Streamlit dashboard (a small digital twin of Bengaluru's air quality).

Run the pipeline first (python -m src.run_demo --days 200 --interval 1), then:
    python -m streamlit run src/dashboard.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))    # so `from src import ...` works under streamlit

import altair as alt
import streamlit as st

from src import config
from src.dashboard_data import CATEGORY_COLORS, dataset_pm25_range, get_collector, latest_live_record

st.set_page_config(page_title="Bengaluru AQI twin", layout="wide")
st.title("Bengaluru air quality: live stream and next-day forecast")
collector = get_collector()


def sidebar():
    st.sidebar.header("Live reading (aqicn.org)")
    token = os.environ.get("AQICN_TOKEN")
    if st.sidebar.button("Fetch new reading", disabled=not token,
                         help=None if token else "Set the AQICN_TOKEN environment variable first"):
        from src.live_input import fetch_and_save
        try:
            fetch_and_save(token)
        except Exception as e:                       # network / API problems should not crash the page
            st.sidebar.error(f"Could not fetch: {e}")
    live, rng = latest_live_record(), dataset_pm25_range()
    if live is None:
        st.sidebar.info("No saved reading yet. Run `python -m src.live_input`.")
    else:
        pm25 = live["pm25_ugm3_est"]
        st.sidebar.metric("Live PM2.5 (ug/m3, estimated)", pm25)
        st.sidebar.caption(f"{live['station']} at {live['reading_time']}. aqicn gives PM2.5 as a US-EPA "
                           f"sub-index ({live['pm25_us_aqi']}); converted back to a concentration.")
        st.sidebar.markdown(f"**Dataset Bengaluru PM2.5, 2015-2020**  \n"
                            f"5th pct {rng['p5']:.0f} | median {rng['median']:.0f} | "
                            f"95th pct {rng['p95']:.0f} | max {rng['max']:.0f}")
        if pm25 is not None and pm25 > rng["p95"]:
            st.sidebar.warning("Live PM2.5 is above the dataset's 95th percentile.")
        st.sidebar.caption("Plausibility check only: 2026 reading vs 2015-2020 data. The live AQI is on the "
                           "US EPA scale, so PM2.5 is compared, not AQI.")


@st.fragment(run_every=2)
def live_panel():
    status = collector.status
    badge = {"online": "green", "offline": "red"}.get(status, "gray")
    st.markdown(f"Sensor status: :{badge}[**{status}**]")
    latest = collector.latest_prediction()
    if latest is None:
        st.info("Waiting for predictions. The edge node needs 7 readings before the first one.")
        return

    color = CATEGORY_COLORS.get(latest["category"], "#888")
    c1, c2, c3 = st.columns(3)
    c1.metric(f"AQI on {latest['date']} (edge-cleaned)", f"{latest['aqi_today']:.0f}")
    c2.metric("Predicted AQI tomorrow", f"{latest['pred']:.0f}", help="80% range from validation residuals")
    c3.markdown(f"<div style='padding:14px;border-radius:8px;background:{color};color:white;"
                f"text-align:center;font-size:1.3em'><b>{latest['category']}</b><br>"
                f"<span style='font-size:0.7em'>range {latest['lo']:.0f}-{latest['hi']:.0f}</span></div>",
                unsafe_allow_html=True)
    if latest["flags"]:
        st.warning(f"Edge node flagged this reading: {', '.join(latest['flags'])}")
    if latest.get("late"):
        st.info("This reading arrived late (after newer days), so its prediction is stale.")

    readings, preds = collector.series()
    readings = readings.tail(60)
    lines = readings.melt("date", var_name="Series", value_name="AQI").dropna()
    base = alt.Chart(lines).mark_line().encode(
        x="date:T", y=alt.Y("AQI:Q", scale=alt.Scale(zero=False)),
        color=alt.Color("Series:N", scale=alt.Scale(range=["#e45756", "#4c78a8"])))
    p = preds[preds["date"] >= readings["date"].min()]
    band = alt.Chart(p).mark_area(opacity=0.2, color="#54a24b").encode(x="date:T", y="low:Q", y2="high:Q")
    pred_line = alt.Chart(p).mark_line(color="#54a24b", strokeDash=[4, 3]).encode(x="date:T", y="Predicted AQI:Q")
    st.altair_chart((band + base + pred_line).properties(height=320), use_container_width=True)
    st.caption("Red: raw sensor value as received. Blue: after edge repair. Green dashed: next-day prediction with 80% range.")
    st.subheader("Recent predictions")
    st.dataframe(collector.recent_table(), hide_index=True, use_container_width=True)


sidebar()
if not collector.connected:
    st.error(f"No MQTT broker reachable at {config.MQTT_HOST}:{config.MQTT_PORT}. "
             "Start the pipeline with `python -m src.run_demo --days 200 --interval 1` and reload this page.")
else:
    live_panel()
