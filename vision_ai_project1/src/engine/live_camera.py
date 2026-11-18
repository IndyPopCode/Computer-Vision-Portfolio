"""
VisionAI Core Engine (Project 1)
-----------------------------------
This is the main execution pipeline for the VisionAI system.
It handles video ingestion, runs the YOLOv8 object detection model,
and routes the tracked bounding boxes through four domain-specific
analytical modules: Flow, Spatial, Temporal, and Kinetic.

It utilizes an Inter-Process Communication (IPC) JSON file to 
dynamically toggle modules on/off based on dashboard commands.
Set-ExecutionPolicy -ExecutionPolicy Unrestricted -Scope Process

Activate the virtual environment in PowerShell with:
.\.venv\Scripts\Activate.ps1

"""

import cv2
import json
import os
from ultralytics import YOLO

# Import domain-specific analytics modules
from src.modules.flow.line_crossing import LineCrossingAnalyzer
from src.modules.spatial.congestion_detection import ZoneOccupancyAnalyzer
from src.modules.temporal.queue_monitor import QueueMonitor
from src.modules.kinetic.speed_tracker import SpeedTracker
from src.modules.notifications.alert_manager import AlertManager

def main():
    print("[SYSTEM] Booting VisionAI Project 1...")
    
    # ---------------------------------------------------------
    # 1. STATE MANAGEMENT SETUP
    # Establish connection to the Streamlit dashboard via JSON
    # ---------------------------------------------------------
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))
    config_path = os.path.join(project_root, 'config', 'system_state.json')
    
    last_mod_time = 0
    state = {
        "flow_active": True, 
        "spatial_active": True, 
        "temporal_active": True, 
        "kinetic_active": True, 
        "alerts_active": True
    }

    # ---------------------------------------------------------
    # 2. MODEL & MODULE INITIALIZATION
    # ---------------------------------------------------------
    print("[SYSTEM] Loading YOLOv8 Nano...")
    yolo_model = YOLO("models/yolov8n.pt")
    
    print("[SYSTEM] Initializing Analytics Modules...")
    line_analyzer = LineCrossingAnalyzer(tripwire_y=250)
    
    congestion_zone = [(50, 100), (300, 100), (300, 400), (50, 400)]
    zone_analyzer = ZoneOccupancyAnalyzer(zone_points=congestion_zone, threshold=2)

    queue_zone = [(350, 100), (600, 100), (600, 400), (350, 400)]
    queue_analyzer = QueueMonitor(zone_points=queue_zone, wait_threshold_seconds=5)

    speed_analyzer = SpeedTracker(pixels_per_meter=150, speed_limit_kmh=5.0)
    alert_manager = AlertManager(cooldown_seconds=15)

    # ---------------------------------------------------------
    # 3. VIDEO INGESTION LOOP
    # ---------------------------------------------------------
    print("[SYSTEM] Starting Camera Feed...")
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Check for UI Dashboard updates (Debounced to save memory)
        try:
            current_mod_time = os.path.getmtime(config_path)
            if current_mod_time != last_mod_time:
                with open(config_path, 'r') as f:
                    state = json.load(f)
                last_mod_time = current_mod_time
        except Exception:
            pass # Ignore read errors if file is locked for a microsecond

        # Run hardware-accelerated YOLO inference
        results = yolo_model.track(frame, persist=True, classes=[0], conf=0.35, verbose=False, tracker="bytetrack.yaml")

        # Extract standard bounding box data for the modules
        tracked_objects = []
        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            for box, track_id in zip(boxes, track_ids):
                tracked_objects.append((track_id, int(box[0]), int(box[1]), int(box[2]), int(box[3])))

        # ---------------------------------------------------------
        # 4. DYNAMIC PIPELINE ROUTING
        # Pass data through active modules based on UI toggles
        # ---------------------------------------------------------
        if state.get("flow_active", True):
            frame = line_analyzer.update(frame, tracked_objects)
        if state.get("spatial_active", True):
            frame = zone_analyzer.update(frame, tracked_objects)
        if state.get("temporal_active", True):
            frame = queue_analyzer.update(frame, tracked_objects)
        if state.get("kinetic_active", True):
            frame = speed_analyzer.update(frame, tracked_objects)

        # ---------------------------------------------------------
        # 5. ALERT GATEWAY
        # Trigger desktop notifications if thresholds are breached
        # ---------------------------------------------------------
        if state.get("alerts_active", True):
            if state.get("spatial_active", True) and zone_analyzer.current_occupancy >= zone_analyzer.threshold:
                alert_manager.trigger_alert("congestion", "⚠️ VisionAI: Congestion", f"Zone capacity exceeded! ({zone_analyzer.current_occupancy}/{zone_analyzer.threshold})")

            if state.get("temporal_active", True) and len(queue_analyzer.flagged_ids) > 0:
                alert_manager.trigger_alert("queue_wait", "⏱️ VisionAI: Queue Alert", f"{len(queue_analyzer.flagged_ids)} person(s) exceeded max wait time.")

            if state.get("kinetic_active", True) and len(speed_analyzer.flagged_ids) > 0:
                alert_manager.trigger_alert("speeding", "⚡ VisionAI: Speed Alert", "Speed limit violation detected.")

        # Render the final composite frame
        cv2.imshow("VisionAI Project 1 Pipeline", frame)

        # Safe shutdown condition
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup resources
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()