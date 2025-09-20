import streamlit as st
import pandas as pd
import plotly.express as px

import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np

# -------------------
# Page Config
# -------------------
st.set_page_config(page_title="Turbofan Predictive Maintenance", layout="wide")

st.title("🛠 Turbofan Predictive Maintenance Dashboard")

# -------------------
# Sidebar Filters
# -------------------
st.sidebar.header("Filters")

engines = ["Engine_1", "Engine_2", "Engine_3"]
engine_id = st.sidebar.selectbox("Select Engine", engines)

time_range = st.sidebar.slider("Time Range (cycles)", 0, 200, (50, 150))

sensors = ["sensor1", "sensor2", "sensor3"]
selected_sensors = st.sidebar.multiselect("Select Sensors", sensors, default=sensors)

# -------------------
# Dummy Data (replace with real model output later)
# -------------------
np.random.seed(42)
df = pd.DataFrame({
    "time": range(200),
    "sensor1": np.random.normal(50, 5, 200).cumsum(),
    "sensor2": np.random.normal(30, 3, 200).cumsum(),
    "sensor3": np.random.normal(70, 7, 200).cumsum(),
    "RUL": np.linspace(200, 0, 200)
})

df_filtered = df[(df["time"] >= time_range[0]) & (df["time"] <= time_range[1])]

# -------------------
# KPI Section
# -------------------
col1, col2, col3 = st.columns(3)

predicted_rul = int(df_filtered["RUL"].iloc[-1])
failure_risk = "Low"
status = "Healthy"

if predicted_rul < 30:
    failure_risk = "High"
    status = "Critical"
elif predicted_rul < 60:
    failure_risk = "Medium"
    status = "Warning"

col1.metric("Predicted RUL", f"{predicted_rul} cycles")
col2.metric("Health Status", status)
col3.metric("Failure Risk", failure_risk)

# -------------------
# Charts
# -------------------
st.subheader("📊 Sensor Trends")

for sensor in selected_sensors:
    fig = px.line(df_filtered, x="time", y=sensor, title=f"{sensor} over time")
    st.plotly_chart(fig, use_container_width=True)

st.subheader("📉 Remaining Useful Life (RUL)")
fig_rul = px.area(df_filtered, x="time", y="RUL", title="Predicted RUL vs Time")
st.plotly_chart(fig_rul, use_container_width=True)

# -------------------
# Alerts
# -------------------
st.subheader("⚠ Alerts & Recommendations")
if predicted_rul < 30:
    st.error("🔴 Immediate Maintenance Required! Schedule ASAP.")
elif predicted_rul < 60:
    st.warning("🟡 Maintenance Recommended Soon.")
else:
    st.success("🟢 Engine Running Healthy. No action needed.")

# -------------------
# Export Option
# -------------------
st.download_button("⬇ Download Predictions", df_filtered.to_csv().encode(), "predictions.csv")

st.set_page_config(page_title="Turbofan Predictive Maintenance", layout="wide")

# Sidebar
st.sidebar.title("Filters")
engine_id = st.sidebar.selectbox("Select Engine", ["Engine_1", "Engine_2"])
time_range = st.sidebar.slider("Time Range", 0, 200, (50,150))

# KPIs
st.title("Predictive Maintenance Dashboard")
col1, col2, col3 = st.columns(3)
col1.metric("Predicted RUL", "120 cycles")
col2.metric("Health Status", "Good")
col3.metric("Failure Risk", "Low")

# Charts (dummy example)
df = pd.DataFrame({
    "time": range(200),
    "sensor1": [x*0.5 for x in range(200)],
    "sensor2": [x*0.3 for x in range(200)]
})

fig1 = px.line(df, x="time", y="sensor1", title="Sensor 1 Trend")
fig2 = px.line(df, x="time", y="sensor2", title="Sensor 2 Trend")

st.plotly_chart(fig1, use_container_width=True)
st.plotly_chart(fig2, use_container_width=True)


rul = 120  # example
if rul < 30:
    st.error("🔴 Critical: Immediate maintenance required!")
elif rul < 60:
    st.warning("🟡 Warning: Maintenance soon.")
else:
    st.success("🟢 Healthy: No issues.")


st.download_button("Download Predictions", df.to_csv().encode(), "predictions.csv")
