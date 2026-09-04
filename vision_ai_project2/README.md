# VisionAIProject2

This is my personal project, built to demonstrate a complete real-time video analytics pipeline. The main goal is to showcase a multi-camera system with dedicated background threads for camera capture, so the analytics engine and UI stay responsive while multiple streams run concurrently. It is a portfolio-ready demonstration of a unified system built with OpenCV, YOLOv8, and a modular analytics pipeline. It showcases a complete solution for live object tracking, spatial monitoring, queue wait time analysis, speed estimation, and alerting.

## Project Summary

VisionAI processes live camera feeds and routes detected people through specialized analytics modules:
- **Flow**: counts people crossing a virtual tripwire.
- **Spatial**: monitors occupancy inside a defined zone.
- **Temporal**: measures wait time for queue-like behavior.
- **Kinetic**: estimates object speed and flags violations.

The system also includes:
- A **desktop alert manager** for high-priority events.
- A **Streamlit dashboard** for live visualization and control.
- **CSV logging** for audit and historical review.

## Architecture

The application is organized into these main layers:
- `main.py`: portfolio-friendly entrypoint that starts the analytics engine.
- `src/engine/`: hardware management and live camera ingestion.
- `src/modules/`: modular analytics pipelines for flow, spatial, temporal, and kinetic analysis.
- `src/ui/`: Streamlit dashboard for runtime control and visualization.
- `config/system_state.json`: feature flags and runtime state for the system.

## Key Features

- Live person detection and tracking using **YOLOv8**.
- Multi-camera streaming with **background camera threads**.
- Real-time analytics overlays on video frames.
- Persistent logging of analytics events to the `logs/` folder.
- Desktop alerts with cooldown management to avoid spam.
- Interactive dashboard for system control and monitoring.

## Why this project matters

- I separated camera capture into background worker threads so the UI and
  analytics pipeline stay responsive even when camera input is slow.
- I keep persistent tracking IDs and bounding box history so state is preserved
  across frames and chaotic render cycles.
- I use `imgsz=320` and ByteTrack to make inference efficient while still
  delivering meaningful analytics.
- This system is built for multiple cameras, with different analytics modules
  assigned to separate streams and a centralized alert manager.

This is a multi-camera analytics engine with a web-based dashboard layered on
top. The dashboard is more than a visualization layer; it works with live
capture, inference, analytics, and alerts.

## How it works

1. **Camera capture**
   - The system opens one or more webcam streams and reads frames in background threads.
2. **Object detection and tracking**
   - Each frame is processed with a YOLOv8 tracker.
   - Detected people are converted into trackable objects with IDs.
3. **Analytics routing**
   - Tracked objects are sent to the active analytics modules for processing.
   - Each module annotates its own results directly on the video frame.
4. **Alerting and logging**
   - Alerts are managed by the alert manager, which debounces repeated events.
   - Each analytics module logs events and state changes to CSV files.
5. **Dashboard control**
   - The Streamlit UI provides a runtime command center for monitoring and shutdown.

## Running the system

1. Activate your Python environment.
2. Install required dependencies such as:
   - `opencv-python`
   - `ultralytics`
   - `streamlit`
   - `numpy`
   - `pandas`
   - `win10toast` (for Windows alerts)
3. Start the analytics engine:
   ```bash
   python main.py
   ```
4. Open the dashboard:
   ```bash
   streamlit run src/ui/dashboard.py
   ```

## Design notes

- The project uses a real hardware abstraction layer, not a single hardcoded
  demo camera stream.
- It separates capture, inference, analytics, alerting, and UI layers cleanly.
- The code focuses on runtime behavior and system design, not only visual polish.

## Project structure

- `main.py`
- `config/system_state.json`
- `src/engine/camera_manager.py`
- `src/engine/live_camera.py`
- `src/modules/flow/line_crossing.py`
- `src/modules/spatial/congestion_detection.py`
- `src/modules/temporal/queue_monitor.py`
- `src/modules/kinetic/speed_tracker.py`
- `src/modules/notifications/alert_manager.py`
- `src/ui/dashboard.py`

## Portfolio notes

This repository is designed to showcase a complete end-to-end analytics pipeline. It emphasizes:
- modular architecture,
- real-time system design,
- practical logging and alerting,
- and a end-user dashboard.


