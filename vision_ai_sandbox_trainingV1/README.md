# Vision AI Project - Activity Analytics System Playground

A personal training-aid sandbox for computer vision analytics using YOLO and FastAI.
This repository is built to capture live webcam video, detect people, monitor movement,
measure dwell time, record zone events, and visualize results with a dashboard.
It is designed for future reference so I can revisit implementation details later,
while also helping others understand how the project works.

## Project Overview

The code is organized into several focused areas:

- `src/detection/` — real-time YOLO detection and tracking scripts.
- `src/inference/` — FastAI-based live image classification.
- `src/analytics/` — behavior monitoring scripts that log movement, queues, zones, and dwell time.
- `src/visualization/` — simple visualization and Streamlit dashboard utilities.
- `models/` — trained model files used by detection and analytics code.
- `logs/` — generated CSV logs from analytics scripts.
- `data/` — training and validation data folders used for model development.
- `notebooks/` — experiment notebooks for training and webcam exploration.

## Files and What They Do

### Detection
- `src/detection/yolo_camera.py` — runs YOLO detection on webcam frames and shows the annotated video.
- `src/detection/yolo_tracking.py` — tracks objects over time and displays a live tracking overlay.
- `src/detection/people_counter.py` — counts current people and total unique people seen.
- `src/detection/fastai_classifier.py` — helper class to run FastAI image classification on frames.

### Inference
- `src/inference/live_camera.py` — uses a FastAI trained learner to classify webcam images
  and overlay predictions on the live video feed.

### Analytics
- `src/analytics/activity_logger.py` — classifies tracked people as active or idle and logs counts to CSV.
- `src/analytics/activity_monitor.py` — live monitor showing active and idle person counts.
- `src/analytics/occupancy_counter.py` — counts people crossing a central line to estimate occupancy.
- `src/analytics/zone_monitor.py` — tracks people inside a defined spatial zone and measures time spent.
- `src/analytics/multi_zone_monitor.py` — monitors two zones, logs transitions, and tracks dwell time.
- `src/analytics/dwell_time.py` — calculates how long each tracked person remains visible and saves the results.
- `src/analytics/queue_monitor.py` — models a queue zone and displays the waiting time of each person.
- `src/analytics/congestion_detection.py` — detects congestion in two zones based on people counts.
- `src/analytics/bottleneck_detector.py` — detects a bottleneck when occupancy and average wait time are high.
- `src/analytics/event_detector.py` — prints start/stop activity events based on movement status.
- `src/analytics/heatmap_tracker.py` — builds a motion heatmap showing where people spend the most time.

### Visualization
- `src/visualization/dashboard.py` — Streamlit app that loads log files and displays analytics charts.
- `src/visualization/visualize_activity.py` — simple matplotlib plot for activity logs.

## Getting Started

1. Activate the virtual environment:

```powershell
venv\Scripts\Activate.ps1
```

2. Install the main dependencies:

```powershell
pip install opencv-python ultralytics fastai streamlit pandas matplotlib streamlit-autorefresh
```

3. Run a script, for example:

```powershell
python src/detection/yolo_camera.py
```

4. Open the dashboard:

```powershell
streamlit run src/visualization/dashboard.py
```

## How to Use the Main Scripts

- `python src/detection/yolo_camera.py` — start live YOLO detection and view bounding boxes.
- `python src/detection/yolo_tracking.py` — track objects and view the tracking overlay.
- `python src/detection/people_counter.py` — count current and unique people in view.
- `python src/analytics/activity_logger.py` — run activity logging and save a CSV file in `logs/`.
- `python src/analytics/dwell_time.py` — measure the dwell time of each tracked person.
- `python src/analytics/zone_monitor.py` — monitor a single zone and show how long people stay inside.
- `python src/analytics/multi_zone_monitor.py` — monitor transitions between two zones.
- `python src/visualization/visualize_activity.py` — plot activity logs from `logs/activity_log.csv`.

## Logs and Outputs

- `logs/activity_log_*.csv` — active and idle people counts over time.
- `logs/dwell_times_*.csv` — per-person dwell time logs.
- `logs/zone_events_*.csv` — zone enter/exit and transition event logs.
- `logs/line_crossing_*.csv` — line crossing traffic logs.

## Sandbox Reference Notes

- All scripts are designed to run from the project root.
- This repo is a personal training aid and reference, not a step-by-step tutorial.
- Open each file and read the comments to understand the data flow and logic.
- Modify thresholds, zone coordinates, and tracking settings to experiment with behavior.
- Use `logs/` and the dashboard to compare results across different runs.

## Dependencies

- `opencv-python`
- `ultralytics`
- `fastai`
- `streamlit`
- `streamlit-autorefresh`
- `pandas`
- `matplotlib`

---

This README is intentionally written as a personal sandbox reference.
It is meant to help me and anyone else reading the project understand
what each script does and how the project is structured.
