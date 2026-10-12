# VisionAI Project 3

## Overview

This project is a Computer Vision AI safety monitoring system built to detect personal protective equipment (PPE) compliance on a live video stream. It uses a YOLO object detection model to identify workers and helmets, then analyzes the results to determine safety compliance and log violations.

The system consists of a FastAPI backend, a browser-based dashboard UI, and a real-time analytics engine that records violation evidence and metrics.

## System components overview

- A FastAPI server to host the dashboard and provide live video streaming.
- A YOLO-based detector in `core/detector.py` that reads from a connected camera, runs inference on each frame, and overlays predicted bounding boxes.
- A safety analytics engine in `core/analytics.py` that counts workers, checks helmet compliance, logs violations, and saves evidence images.
- A web UI in `ui/index.html` that displays the live inference feed and real-time compliance metrics.
- Configuration in `config.py` to manage model path, confidence thresholds, and server settings.
- A dependency environment specified in `requirements.txt` for the Python packages used.

## How It Works

1. **Startup**
   - Run the app with `python main.py`.
   - `main.py` starts a Uvicorn server and loads `api/server.py`.

2. **Web Interface**
   - The root route `/` serves the dashboard HTML from `ui/index.html`.
   - The dashboard shows live metrics and a video feed.

3. **Live Video Feed**
   - The `/video_feed` endpoint returns a multipart JPEG stream.
   - `core/detector.PPEDetector.process_video_stream()` opens the default camera via OpenCV.
   - Each frame is passed through the YOLO model from `ultralytics` using the weights at `weights/best.pt`.
   - The model annotates the frame with detection boxes and returns it to the client.

4. **Safety Analytics**
   - The `SafetyAnalytics` class inspects detected boxes for `person` and `helmet` labels.
   - It calculates:
     - total people on-screen
     - compliant workers
     - violations
     - compliance rate
   - If a violation is detected, it saves a screenshot with annotations to `logs/violations/` and appends a record to `logs/safety_log.csv`.
   - A simple cooldown mechanism avoids repeated logging of the same violation across many consecutive frames.

5. **Metrics API**
   - The `/api/metrics` endpoint returns the latest analytics results as JSON.
   - The dashboard polls this endpoint every 500ms and updates the displayed metrics live.

## Project Structure

- `main.py` - Application entrypoint. Starts the Uvicorn web server.
- `api/server.py` - FastAPI routes for the dashboard, video stream, and metrics.
- `core/detector.py` - Video capture and YOLO inference logic.
- `core/analytics.py` - PPE compliance logic, logging, and metrics calculation.
- `config.py` - Application configuration values.
- `ui/index.html` - Browser dashboard for live monitoring.
- `weights/best.pt` - YOLO model weights used for detection.
- `logs/` - Runtime logs and saved violation evidence.
- `requirements.txt` - Python package dependencies.
- `training_archive/` - Dataset and training artifacts used to build or validate models.

## Requirements

The project depends on the following packages (from `requirements.txt`):

- `fastapi`
- `uvicorn`
- `ultralytics`
- `opencv-python`
- `pydantic`
- `numpy`
- `python-multipart`
- and several other utility packages for model support and server operation.

## Running the Project

1. Activate your Python environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the app:
   ```bash
   python main.py
   ```
4. Open the browser at `http://127.0.0.1:8000`.

## What You See in the UI

- Live annotated camera feed.
- Total workers detected.
- Compliant worker count.
- Violation count.
- Safety compliance rate.

When a worker is detected without a helmet, the UI highlights the violation count and the backend records the incident.

## Notes

- The detector uses the default webcam (`cv2.VideoCapture(0`).
- The model path is configured in `config.py` and can be changed to any compatible YOLO weights file.
- The system currently focuses on helmet compliance, but can be extended for other PPE classes such as vests.
- Violation evidence is saved automatically under `logs/violations/` and logged to `logs/safety_log.csv`.

## Future Improvements and features that can be added

- Add support for multiple camera sources.
- Improve class handling for vests, gloves, and safety glasses.
- Add user authentication for the dashboard.
- Provide historic analytics charts and violation summaries.
- Add configuration to tune detection thresholds and logging behavior.
