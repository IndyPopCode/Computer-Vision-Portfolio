"""Streamlit dashboard for AI activity analytics.
Reads CSV logs from the logs directory, displays metrics,
and plots activity and footfall charts."""

# How this module works:
# - Find CSV log files in the project logs directory.
# - Let the user select a session file.
# - Compute activity and dwell metrics from the selected file.
# - Render metrics cards, tables, and plots in Streamlit.

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import glob
import os
from streamlit_autorefresh import st_autorefresh

# Get project root directory
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(
    os.path.join(script_dir, '..', '..')
)

logs_dir = os.path.join(project_root, 'logs')

# Dashboard title
st.title("AI Activity Analytics Dashboard")

# Refresh every 2 seconds
st_autorefresh(interval=2000, key="dashboard_refresh")

# Find all CSV files
csv_files = glob.glob(
    os.path.join(logs_dir, "*.csv")
)

# Check if files exist
if not csv_files:
    st.warning("No CSV log files found.")
    st.stop()

# Sort newest first
csv_files.sort(reverse=True)

# Dropdown selection
selected_file = st.selectbox(
    "Select Session File",
    csv_files
)

# Load the selected log file into a DataFrame.
df = pd.read_csv(selected_file)

# -----------------------------
# Activity Metrics
# -----------------------------

if "active_people" in df.columns:

    total_active = df["active_people"].sum()

    total_idle = df["idle_people"].sum()

    total_activity = (
        total_active + total_idle
    )

    average_active = (
        df["active_people"].mean()
    )

    average_idle = (
        df["idle_people"].mean()
    )

    if total_activity > 0:

        activity_percent = (
            total_active / total_activity
        ) * 100

        idle_percent = (
            total_idle / total_activity
        ) * 100

    else:

        activity_percent = 0
        idle_percent = 0

else:

    total_active = 0
    total_idle = 0
    total_activity = 0

    average_active = 0
    average_idle = 0

    activity_percent = 0
    idle_percent = 0

# -----------------------------
# Dwell Metrics
# -----------------------------

if "dwell_time" in df.columns:

    max_dwell = (
        df["dwell_time"].max()
    )

    avg_dwell = (
        df["dwell_time"].mean()
    )

    unique_people = (
        df["track_id"].nunique()
    )

else:

    max_dwell = 0
    avg_dwell = 0
    unique_people = 0

# -----------------------------
# Selected File
# -----------------------------

st.subheader(
    f"Viewing: {selected_file}"
)

# -----------------------------
# KPI Cards
# -----------------------------

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Activity %",
    f"{activity_percent:.1f}%"
)

col2.metric(
    "Idle %",
    f"{idle_percent:.1f}%"
)

col3.metric(
    "Avg Active",
    f"{average_active:.2f}"
)

col4.metric(
    "Avg Idle",
    f"{average_idle:.2f}"
)

# -----------------------------
# Dwell Cards
# -----------------------------

col5, col6, col7 = st.columns(3)

col5.metric(
    "Longest Dwell",
    f"{max_dwell:.1f}s"
)

col6.metric(
    "Average Dwell",
    f"{avg_dwell:.1f}s"
)

col7.metric(
    "Unique IDs",
    unique_people
)

# -----------------------------
# Live Dwell Table
# -----------------------------

if (
    "track_id" in df.columns
    and "timestamp" in df.columns
):

    st.subheader("Live Dwell Times")

    latest_dwell = (
        df.sort_values("timestamp")
        .groupby("track_id")
        .tail(1)
    )

    st.dataframe(latest_dwell)

# -----------------------------
# Raw Data
# -----------------------------

st.subheader("Raw Data")

st.dataframe(df)

# -----------------------------
# Activity Graph
# -----------------------------

if "active_people" in df.columns:

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    ax.plot(
        df["active_people"],
        label="Active People"
    )

    ax.plot(
        df["idle_people"],
        label="Idle People"
    )

    ax.set_title(
        "Activity Over Time"
    )

    ax.set_xlabel("Frame")

    ax.set_ylabel("People Count")

    ax.legend()

    st.subheader("Activity Graph")

    st.pyplot(fig)
    
   # -----------------------------
# Footfall Analytics (Line Crossing)
# -----------------------------
st.subheader("Footfall Traffic & Net Occupancy")

# Find the latest line crossing log dynamically
line_files = glob.glob(os.path.join(logs_dir, "line_crossing_*.csv"))

if line_files:
    # Sort to ensure the most recent session is selected
    line_files.sort(reverse=True)
    latest_line_file = line_files[0]
    
    # Read the CSV
    df_lines = pd.read_csv(latest_line_file)
    
    if "entries" in df_lines.columns and "exits" in df_lines.columns:
        
        # ==========================================
        # ZERO-STATE FIX: Check if the file is empty
        # ==========================================
        if df_lines.empty:
            # The session just started and no one has crossed the line yet
            total_entries = 0
            total_exits = 0
        else:
            # Extract the final values from the latest event row
            total_entries = int(df_lines["entries"].iloc[-1])
            total_exits = int(df_lines["exits"].iloc[-1])
        
        # Calculate net people currently inside
        net_occupancy = total_entries - total_exits
        
        # Render Footfall KPIs
        col_in, col_out, col_net = st.columns(3)
        col_in.metric("Total Entries", total_entries)
        col_out.metric("Total Exits", total_exits)
        col_net.metric("Net Occupancy", net_occupancy)
        
        # Render Footfall Timeline Chart (Only if data exists)
        if not df_lines.empty:
            fig2, ax2 = plt.subplots(figsize=(10, 5))
            ax2.plot(df_lines.index, df_lines["entries"], label="Entries (In)", color="green", linewidth=2)
            ax2.plot(df_lines.index, df_lines["exits"], label="Exits (Out)", color="red", linewidth=2)
            
            ax2.set_title("Traffic Flow Over Time")
            ax2.set_xlabel("Event Tick")
            ax2.set_ylabel("Total Count")
            ax2.legend()
            
            st.pyplot(fig2)
        else:
            st.info("Waiting for first footfall event...")
    else:
        st.warning("Line crossing log format is invalid.")
else:
    st.info("No line crossing logs found. Run live_camera.py to generate footfall data.")