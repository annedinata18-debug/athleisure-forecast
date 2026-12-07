import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import os

st.set_page_config(page_title="Athleisure Micro-Style Forecaster", layout="wide")

st.title("Athleisure Micro-Style Clustering & Popularity Forecast")
st.markdown("Interactive dashboard displaying AI-discovered micro-styles and DNNAR time-series trend predictions.")

# Check if output files exist
if not os.path.exists("outputs/clusters.csv") or not os.path.exists("outputs/forecasts.npy"):
    st.error("Output files not found! Please run your cluster extraction and forecasting scripts first.")
    st.stop()

# Load data
clusters_df = pd.read_csv("outputs/clusters.csv")
forecasts = np.load("outputs/forecasts.npy", allow_pickle=True).item()

# Layout: Two columns
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("1. Discovered Micro-Styles")
    unique_styles = clusters_df["micro_style"].unique()
    selected_style = st.selectbox("Select Micro-Style Cluster", unique_styles)

    # Filter dataset for selected cluster
    subset = clusters_df[clusters_df["micro_style"] == selected_style]
    st.metric("Total Garments in Cluster", len(subset))

    st.write("**Sample Image Files:**")
    st.dataframe(subset[["crop_file"]].head(10), use_container_width=True)

with col2:
    st.subheader("2. DNNAR Popularity Forecast (Next 26 Weeks)")
    available_keywords = list(forecasts.keys())
    selected_kw = st.selectbox("Select Trend Keyword", available_keywords)

    data = forecasts[selected_kw]
    history = data["history"]
    denoised = data["denoised"]
    forecast = data["forecast"]

    # Build Plotly chart
    fig = go.Figure()

    # Raw Google Trends
    fig.add_trace(go.Scatter(
        y=history,
        mode='lines',
        name='Raw Google Trends',
        line=dict(color='gray', width=1),
        opacity=0.5
    ))

    # Denoised signal (SSA)
    fig.add_trace(go.Scatter(
        y=denoised,
        mode='lines',
        name='SSA Denoised Signal',
        line=dict(color='blue', width=2)
    ))

    # Future DNNAR forecast
    future_x = list(range(len(history), len(history) + len(forecast)))
    fig.add_trace(go.Scatter(
        x=future_x,
        y=forecast,
        mode='lines+markers',
        name='DNNAR Forecast (26 wks)',
        line=dict(color='orange', width=3, dash='dash')
    ))

    fig.update_layout(
        xaxis_title="Timeline (Weeks)",
        yaxis_title="Search Interest Index",
        hovermode="x unified",
        template="plotly_white"
    )

    st.plotly_chart(fig, use_container_width=True)
