# Vision AI Project 1

Vision AI Project 1 is a prototype real-time video analytics system built around YOLOv8 and OpenCV. It captures live camera video, detects people, and runs multiple analytics pipelines to monitor flow, congestion, queue wait time, and speed in a single unified application.

## What this application does

- Captures live video from a connected camera.
- Uses YOLOv8 object tracking to detect people and maintain track IDs.
- Routes tracked objects through four analytics domains:
  - **Flow**: counts entries and exits across a virtual line.
  - **Spatial**: monitors occupancy inside a defined congestion zone.
  - **Temporal**: measures queue wait time and flags slow-moving or stalled objects.
  - **Kinetic**: estimates object speed and flags speed violations.
- Sends desktop alerts for congested, delayed, or speeding events.
- Writes analytics logs to `logs/` for later review.
- Provides a Streamlit dashboard to toggle modules and inspect live / historical results.

## How it works

1. **Live Camera Ingestion**
   - The main engine in `src/engine/live_camera.py` opens the default camera feed with OpenCV.
   - Each frame is passed to the YOLOv8 model for person detection and tracking.

2. **Object Tracking**
   - YOLOv8 performs tracking with a ByteTrack-style tracker.
   - Detected person bounding boxes are converted to tracked object tuples with IDs.

3. **Modular Analytics Pipeline**
   - The application reads `config/system_state.json` to determine which modules are enabled.
   - Active modules process the current frame and tracked objects:
     - `src/modules/flow/line_crossing.py`
     - `src/modules/spatial/congestion_detection.py`
     - `src/modules/temporal/queue_monitor.py`
     - `src/modules/kinetic/speed_tracker.py`

4. **Alerting and Visualization**
   - Alerts are managed by `src/modules/notifications/alert_manager.py`.
   - When thresholds are exceeded, desktop notifications are triggered with built-in cooldowns.
   - The processed frame is rendered in an OpenCV window with overlays for line crossings, zones, wait time, and speed.

5. **Dashboard Control**
   - `src/ui/dashboard.py` is a Streamlit app that toggles module state and manages live/historical display.
   - The dashboard updates `config/system_state.json`, which the engine polls for changes.
   - Historical logs can be reviewed for flow counts, occupancy, queue events, and speed events.

## Useful information

- The YOLOv8 model is loaded from `models/yolov8n.pt`.
- Analytics logs are saved automatically to `logs/` as timestamped CSV files.
- The dashboard uses Streamlit and reads log files from the same `logs/` folder.
- Package-level initialization files exist in `src/` and module packages, allowing the project to be imported cleanly.

## Getting started

1. Create and activate a Python virtual environment.
2. Install required packages such as `opencv-python`, `ultralytics`, `numpy`, `pandas`, `streamlit`, and `plyer`.
3. Run the app with:
   ```bash
   python main.py
   ```
4. Optionally start the dashboard with:
   ```bash
   streamlit run src/ui/dashboard.py
   ```

## Notes

- The project is designed for prototype and training purposes.
- The live engine expects a working webcam and a local YOLOv8 model file.
- The system uses a JSON-based IPC state file for dynamic dashboard control.
