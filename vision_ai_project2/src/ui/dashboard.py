"""
VisionAI Command Center Dashboard (Project 2)
---------------------------------------------
Unified interface with graceful hardware management and edge-optimized inference.
"""

import sys
import os
import streamlit as st
import cv2
from ultralytics import YOLO
import time
from datetime import datetime

# --- PATH HACK FOR STREAMLIT ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
# -------------------------------

from src.engine.camera_manager import ThreadedCamera
from src.modules.flow.line_crossing import LineCrossingAnalyzer
from src.modules.kinetic.speed_tracker import SpeedTracker
from src.modules.spatial.congestion_detection import ZoneOccupancyAnalyzer
from src.modules.temporal.queue_monitor import QueueMonitor
from src.modules.notifications.alert_manager import AlertManager

# 1. Page Configuration
st.set_page_config(page_title="VisionAI Command Center", layout="wide")

# 2. Sidebar UI
st.sidebar.title("⚙️ System Controls")
alerts_enabled = st.sidebar.toggle("🔔 Enable Alert System", value=True)
show_analytics = st.sidebar.checkbox("📊 Show Analytical Bounding Boxes", value=True)
refresh_rate = st.sidebar.slider(
    "🔄 Camera refresh rate (FPS)",
    min_value=1,
    max_value=15,
    value=5,
    help="Lower values reduce jitter and CPU usage by updating the camera feed less frequently.",
)

# 3. Cache the Heavy Engines
# Streamlit reruns frequently. Caching the model and camera threads prevents
# redundant reinitialization and keeps the UI responsive.
#
# This is the practical reason I separate camera capture from the dashboard
# render cycle: it avoids blocking the UI when the stream is waiting for new
# frames.
@st.cache_resource
def initialize_vision_system():
    model = YOLO("models/yolov8n.pt")
    alert_system = AlertManager()
    
    # Boot camera threads once and reuse them across reruns.
    cam0 = ThreadedCamera(src=0, name="Cam 0").start()
    cam1 = ThreadedCamera(src=1, name="Cam 1").start()
    
    # Initialize analytics modules for each stream.
    safety_zone = [(100, 100), (540, 100), (540, 400), (100, 400)]
    cam0_spatial = ZoneOccupancyAnalyzer(zone_points=safety_zone, threshold=2)
    cam0_temporal = QueueMonitor(zone_points=safety_zone, wait_threshold_seconds=5)
    
    cam1_kinetic = SpeedTracker(pixels_per_meter=150, speed_limit_kmh=5.0)
    cam1_flow = LineCrossingAnalyzer(tripwire_y=240)
    
    return model, alert_system, cam0, cam1, cam0_spatial, cam0_temporal, cam1_kinetic, cam1_flow

# Unpack system
yolo_model, alert_system, cam0, cam1, cam0_spatial, cam0_temporal, cam1_kinetic, cam1_flow = initialize_vision_system()

# 4. Graceful shutdown and session lifecycle management
# Use Streamlit session state to keep hardware and frames available across reruns.
if 'system_running' not in st.session_state:
    st.session_state.system_running = True
    st.session_state.last_frame0 = None
    st.session_state.last_frame1 = None

st.sidebar.markdown("---")
if st.sidebar.button("🛑 SHUTDOWN CAMERAS & CLEAR CACHE"):
    st.session_state.system_running = False
    cam0.stop()
    cam1.stop()
    st.cache_resource.clear()
    st.success("Hardware released. Close browser.")
    st.stop()

# 5. Dashboard Layout
st.title("🏭 VisionAI Production Environment")
m1, m2, m3, m4 = st.columns(4)
metric_occupancy = m1.empty()
metric_queue = m2.empty()
metric_speed = m3.empty()
metric_crossings = m4.empty()

col1, col2 = st.columns(2)
st_frame0 = col1.empty()
st_frame1 = col2.empty()
alert_log_placeholder = st.empty()

# 6. Streamlit Rerun Loop
if st.session_state.system_running:
    grabbed0, frame0 = cam0.read()
    grabbed1, frame1 = cam1.read()

    # Process Camera 0
    if grabbed0 and frame0 is not None:
        results0 = yolo_model.track(frame0, classes=[0], persist=True, verbose=False, imgsz=320, tracker="bytetrack.yaml", conf=0.35)
        if results0[0].boxes.id is not None:
            boxes = results0[0].boxes.xyxy.cpu().numpy()
            ids = results0[0].boxes.id.int().cpu().tolist()
            tracked = [(id, int(b[0]), int(b[1]), int(b[2]), int(b[3])) for b, id in zip(boxes, ids)]
            if show_analytics:
                frame0 = cam0_spatial.update(frame0, tracked)
                frame0 = cam0_temporal.update(frame0, tracked)
        st.session_state.last_frame0 = frame0
    else:
        frame0 = st.session_state.last_frame0

    if frame0 is not None:
        st_frame0.image(cv2.cvtColor(frame0, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
    else:
        st_frame0.text("Waiting for camera 0...")

    occupancy = getattr(cam0_spatial, 'current_occupancy', 0)
    metric_occupancy.metric("Occupancy", occupancy)

    # Check for occupancy alerts
    if alerts_enabled and occupancy >= cam0_spatial.threshold:
        alert_system.trigger_alert(
            event_type="occupancy_high",
            title="⚠️ High Occupancy Alert",
            message=f"Zone occupancy at {occupancy}/{cam0_spatial.threshold}"
        )

    # Process Camera 1
    if grabbed1 and frame1 is not None:
        results1 = yolo_model.track(frame1, classes=[0], persist=True, verbose=False, imgsz=320, tracker="bytetrack.yaml", conf=0.35)
        if results1[0].boxes.id is not None:
            boxes = results1[0].boxes.xyxy.cpu().numpy()
            ids = results1[0].boxes.id.int().cpu().tolist()
            tracked = [(id, int(b[0]), int(b[1]), int(b[2]), int(b[3])) for b, id in zip(boxes, ids)]
            if show_analytics:
                frame1 = cam1_kinetic.update(frame1, tracked)
                frame1 = cam1_flow.update(frame1, tracked)
        st.session_state.last_frame1 = frame1
    else:
        frame1 = st.session_state.last_frame1

    if frame1 is not None:
        st_frame1.image(cv2.cvtColor(frame1, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
    else:
        st_frame1.text("Waiting for camera 1...")

    speed_violations = len(getattr(cam1_kinetic, 'flagged_ids', []))
    metric_speed.metric("Speed Violations", speed_violations)

    # Check for speed violation alerts
    if alerts_enabled and speed_violations > 0:
        alert_system.trigger_alert(
            event_type="speed_violation",
            title="🚨 Speed Limit Exceeded",
            message=f"{speed_violations} object(s) exceeding speed limit"
        )

    # Display alert log
    if alert_system.alerts:
        alert_text = "\n".join(
            [f"[{alert['timestamp']}] {alert['title']}: {alert['message']}" 
             for alert in alert_system.alerts[-5:]]  # Show last 5 alerts
        )
        alert_log_placeholder.text_area("📋 Alert Log", value=alert_text, height=120, disabled=True)
    else:
        alert_log_placeholder.text("✅ No alerts", help="Alerts will appear here when triggered.")

    time.sleep(1.0 / refresh_rate)
    st.rerun()
    # streamlit run src\ui\dashboard.py