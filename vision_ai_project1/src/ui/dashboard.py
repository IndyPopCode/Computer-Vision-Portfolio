"""
VisionAI Streamlit Dashboard
----------------------------
Interactive dashboard for module control, live monitoring, and historical log review.
It writes UI state into config/system_state.json and reads logs from the logs directory.
"""

# vision_ai_project1/src/ui/dashboard.py
import streamlit as st
import pandas as pd
import json
import os
import glob
import time

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))
config_path = os.path.join(project_root, 'config', 'system_state.json')
logs_dir = os.path.join(project_root, 'logs')

st.set_page_config(page_title="VisionAI Dashboard", layout="wide")
st.title("VisionAI Core Command Center")

def load_state():
    try:
        with open(config_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return {}

def save_state(state):
    with open(config_path, 'w') as f:
        json.dump(state, f, indent=4)

state = load_state()

# SIDEBAR
st.sidebar.header("Module Controls")
new_flow = st.sidebar.toggle("Flow (Line Crossing)", value=state.get("flow_active", True))
new_spatial = st.sidebar.toggle("Spatial (Zone Occupancy)", value=state.get("spatial_active", True))
new_temporal = st.sidebar.toggle("Temporal (Queue Monitor)", value=state.get("temporal_active", True))
new_kinetic = st.sidebar.toggle("Kinetic (Speed Tracker)", value=state.get("kinetic_active", True))

st.sidebar.markdown("---")
# NEW MASTER ALERT SWITCH
new_alerts = st.sidebar.toggle("🔔 Desktop Notifications", value=state.get("alerts_active", True))

if (new_flow != state.get("flow_active") or 
    new_spatial != state.get("spatial_active") or 
    new_temporal != state.get("temporal_active") or
    new_kinetic != state.get("kinetic_active") or
    new_alerts != state.get("alerts_active")):
    
    state["flow_active"] = new_flow
    state["spatial_active"] = new_spatial
    state["temporal_active"] = new_temporal
    state["kinetic_active"] = new_kinetic
    state["alerts_active"] = new_alerts # Save the alert state
    save_state(state)
    st.rerun()

st.sidebar.markdown("---")
live_update = st.sidebar.toggle("🔴 Enable Live Data Feed", value=True)

# TABS
tab1, tab2 = st.tabs(["🔴 Live Dashboard", "📂 Historical Log Inspector"])

with tab1:
    col1, col2, col3, col4 = st.columns(4) # Upgraded to 4 columns!

    if state.get("flow_active", True):
        with col1:
            st.subheader("🚶‍♂️ Flow")
            flow_files = glob.glob(os.path.join(logs_dir, "line_crossing_*.csv"))
            if flow_files:
                df = pd.read_csv(max(flow_files, key=os.path.getctime))
                if not df.empty:
                    st.metric("Total Entries", df["entries"].iloc[-1])
            else:
                st.info("Waiting...")

    if state.get("spatial_active", True):
        with col2:
            st.subheader("Spatial")
            zone_files = glob.glob(os.path.join(logs_dir, "zone_occupancy_*.csv"))
            if zone_files:
                df = pd.read_csv(max(zone_files, key=os.path.getctime))
                if not df.empty:
                    st.metric("Occupancy", df["occupancy"].iloc[-1], delta=df["status"].iloc[-1])
            else:
                st.info("Waiting...")

    if state.get("temporal_active", True):
        with col3:
            st.subheader("⏱️ Temporal")
            queue_files = glob.glob(os.path.join(logs_dir, "queue_monitor_*.csv"))
            if queue_files:
                df = pd.read_csv(max(queue_files, key=os.path.getctime))
                if not df.empty:
                    st.metric("Violations", len(df[df["status"] == "EXCEEDED_THRESHOLD"]))
            else:
                st.info("Waiting...")

    if state.get("kinetic_active", True):
        with col4:
            st.subheader("⚡ Kinetic")
            speed_files = glob.glob(os.path.join(logs_dir, "speed_tracker_*.csv"))
            if speed_files:
                df = pd.read_csv(max(speed_files, key=os.path.getctime))
                if not df.empty:
                    max_speed = df["speed_kmh"].max()
                    st.metric("Max Speed Logged", f"{max_speed} km/h")
            else:
                st.info("Waiting...")

with tab2:
    if live_update:
        st.info("💡 **Tip:** Pause the 'Live Data Feed' in the sidebar while inspecting history.")

    domain_choice = st.selectbox("Select Domain", ["Flow", "Spatial", "Temporal", "Kinetic"])
    prefix_map = {"Flow": "line_crossing_", "Spatial": "zone_occupancy_", "Temporal": "queue_monitor_", "Kinetic": "speed_tracker_"}
    
    search_pattern = os.path.join(logs_dir, f"{prefix_map[domain_choice]}*.csv")
    history_files = glob.glob(search_pattern)
    
    if history_files:
        history_files.sort(key=os.path.getctime, reverse=True)
        selected_file_name = st.selectbox("Select Log File", [os.path.basename(f) for f in history_files])
        history_df = pd.read_csv(os.path.join(logs_dir, selected_file_name))
        
        if not history_df.empty:
            st.dataframe(history_df, use_container_width=True)
            if domain_choice == "Flow": st.line_chart(history_df.set_index("timestamp")[["entries", "exits"]])
            elif domain_choice == "Spatial": st.area_chart(history_df.set_index("timestamp")["occupancy"])
            elif domain_choice == "Temporal": st.bar_chart(history_df.set_index("track_id")["wait_time_seconds"])
            elif domain_choice == "Kinetic": st.line_chart(history_df.set_index("timestamp")["speed_kmh"])
        else:
            st.warning("Empty log.")
    else:
        st.warning("No files found.")

if live_update:
    time.sleep(1.5)
    st.rerun()