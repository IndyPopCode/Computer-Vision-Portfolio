# VisionAI Project 4

## Overview

This project is a Docker-ready computer vision safety monitoring system built to detect personal protective equipment (PPE) compliance in real time. It combines a FastAPI backend, a lightweight YOLO-based detector, and a browser-based dashboard to surface safety violations in industrial environments. The repository is designed as a clean, reproducible portfolio project that can be run locally or inside a container.

The system includes model weights, runtime configuration, a minimal web interface, and supporting files for development, testing, and experimentation.

## System components overview

- A FastAPI server in `api/server.py` to host the dashboard and provide live video and metrics endpoints.
- A YOLO-based detection pipeline in `core/detector.py` that loads the model checkpoint, reads frames from a camera, and overlays predictions.
- A safety analytics layer in `core/analytics.py` that evaluates compliance and tracks detected violations.
- A browser dashboard in `ui/index.html` that displays the live feed and current safety metrics.
- Configuration in `config.py` for model path, confidence thresholds, and server settings.
- Docker packaging in `Dockerfile` so the app can run in a clean, portable environment.
- Dependency management in `requirements.txt` for consistent local and container-based execution.

## How It Works

1. **Startup**
   - Run the app with `python main.py`.
   - `main.py` starts Uvicorn and loads `api.server:app`.

2. **Web Interface**
   - The root route `/` serves the dashboard HTML from `ui/index.html`.
   - The dashboard shows the live camera feed and the current compliance metrics.

3. **Live Video Feed**
   - `core/detector.py` opens the default webcam with OpenCV.
   - Each frame is passed through the YOLO model loaded from `weights/best.pt`.
   - Detected objects are annotated directly on the frame before being streamed back to the browser.

4. **Safety Analytics**
   - The analytics layer inspects detected classes such as `person`, `helmet`, and `vest`.
   - It calculates:
     - total workers detected
     - compliant workers
     - violations
     - compliance rate
   - Violation evidence can be saved under `logs/violations/` and appended to `logs/safety_log.csv` when enabled.

5. **Docker Deployment**
   - The `Dockerfile` packages the application and dependencies into a reproducible runtime environment.
   - The container exposes the application on port `8000`, matching the default configuration in `config.py`.

## Project Structure

- `main.py` - Application entrypoint. Starts the Uvicorn web server.
- `api/server.py` - FastAPI routes for the dashboard, video stream, and metrics.
- `core/detector.py` - Video capture and YOLO inference logic.
- `core/analytics.py` - PPE compliance logic and analytics processing.
- `config.py` - Application configuration values.
- `ui/index.html` - Browser dashboard for live monitoring.
- `weights/best.pt` - Default YOLO checkpoint used for detection.
- `weights/` - Additional weight files and model artifacts.
- `training_archive/` - Dataset and training resources.
- `data/` - Data preparation and organization utilities.
- `logs/` - Runtime logs, violation artifacts, and CSV outputs.
- `Dockerfile` - Container definition for deployment.
- `requirements.txt` - Python package dependencies.

## Requirements

The project depends on the following packages (from `requirements.txt`):

- `fastapi`
- `uvicorn`
- `ultralytics`
- `opencv-python`
- `numpy`
- `pydantic`
- `python-multipart`
- additional package support required by the inference and web runtime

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

### Docker version

```powershell
docker build -t vision-ai-app .
docker run -p 8000:8000 vision-ai-app
```

Then open the app in the browser at `http://localhost:8000`.

## What You See in the UI

- Live annotated camera feed.
- Total workers detected.
- Compliant worker count.
- Violation count.
- Safety compliance rate.

The system is designed to highlight compliance gaps quickly so that PPE violations can be reviewed and traced in real time.

## Notes

- The detector uses the default webcam via `cv2.VideoCapture(0)`.
- The model path is defined in `config.py` and can be updated to a different compatible YOLO checkpoint.
- The project focuses on PPE detection and safety compliance, but the architecture is flexible enough to support broader industrial monitoring tasks.
- Docker support makes the system easy to run in a clean environment without local dependency conflicts.

## Future Improvements and features that can be added

- Add support for multiple camera sources.
- Improve class handling for vests, gloves, and safety glasses.
- Add historical charts for compliance trends over time.
- Expand the UI to support image upload and file-based inference.
- Add configuration controls for thresholds, model selection, and alerting behavior.

## Troubleshooting
- If Docker container immediately exits, run it interactively to see logs: `docker run --rm -it -p 8000:8000 vision-ai-app`.
- If the model file is missing, place the desired `.pt` under `weights/` and ensure `config.py` points to it.

## Tests and validation
- There are no automated tests included. To validate locally, run inference on a few `training_archive/.../test/images` samples and inspect responses from `/predict`.

